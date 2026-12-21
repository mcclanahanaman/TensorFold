// Thor (sm_110a) 64-lane mixed contiguous + paged NVFP4 attention & QSA kernels (1 launch per op across 1..64 lanes).
// Included by thor_lane.cu after thor_kv_nvfp4.cuh. All kernels maintain 0 register spills (STACK:0 LOCAL:0)
// and 100% bit-exactness against single-lane tf_thor_kv4_* / fn_qsa_* / fn_attn_merge across contiguous and paged lanes.
#pragma once

namespace thor_attn64 {

constexpr int MAX_LANES = 128;
constexpr int MAX_ROWS = 512;

using LaneMeta = thor_kv4::LaneMeta64;

static_assert(sizeof(LaneMeta) == 40, "LaneMeta size mismatch");

__device__ __forceinline__ thor_kv4::Pg pg_of(const LaneMeta& m) {
    return thor_kv4::Pg{m.pg_pt, m.pg_ps, m.pg_ptok};
}

__device__ __forceinline__ unsigned char* at_u8(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<unsigned char*>(__ldg(LP + 4 * l + k));
}

__device__ __forceinline__ __nv_bfloat16* at_bf16(const unsigned long long* LP, int l, int k) {
    return reinterpret_cast<__nv_bfloat16*>(__ldg(LP + 4 * l + k));
}

__device__ __forceinline__ uint32_t qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ void qsa_bin_cut(const int* hist, int need, uint32_t cut, int shift,
                                            uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
    const int top_d = __reduce_max_sync(0xffffffffu, best);
    if (top_d < 0) {
        const int s1 = __shfl_sync(0xffffffffu, s - c[0], 0);
        if (lane == 0) {
            *need_s = need - s1;
            *cut_s = cut;
        }
    } else if (best == top_d) {
        *need_s = rest;
        *cut_s = cut | (static_cast<uint32_t>(top_d) << shift);
    }
}

}  // namespace thor_attn64

// 1. 64-lane mixed contiguous + paged NVFP4 attn_prep (128 threads = 4 warps = 4 rows/CTA).
extern "C" __global__ void __launch_bounds__(128, 12)
    tf_thor_kv4_prep_lanes64(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP,
                             const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                             const float* __restrict__ QW, const float* __restrict__ KW, const float* __restrict__ IW,
                             const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
                             __nv_bfloat16* __restrict__ IQ, float eps, int R, int PW, int NQ, int NKV, int NI,
                             int IHD, int HALF) {
    using namespace thor_kv4;
    __shared__ float xs[4][256];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= R) return;
    const int head = blockIdx.y;
    const int l = __ldg(RLANE + r);
    if (l < 0) return;
    const thor_attn64::LaneMeta m = META[l];
    const Pg pg = thor_attn64::pg_of(m);
    const int pos = m.shift + r;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        __nv_bfloat16* const ikc_dst = thor_attn64::at_bf16(LP, l, 2);
        const long long at = pg.pt ? page_row_bf16(pg, pos, pg.ptok, IHD) : static_cast<long long>(pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) {
            const uint4 v = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0);
            st_cs_v4(ikc_dst + at + d0, v);
        }
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const int d0 = lane * 8;
    const bool live = d0 < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16);
            const float b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a;
            x[2 * j + 1] = b;
            ss[2 * j] = __fmul_rn(a, a);
            ss[2 * j + 1] = __fmul_rn(b, b);
            if (HALF != 32) {
                xs[warp][d0 + 2 * j] = a;
                xs[warp][d0 + 2 * j + 1] = b;
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    float out_f[8];
    if (HALF == 32) {
        float xn_arr[8];
        if (live) {
            const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
            const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
            const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                xn_arr[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) xn_arr[e] = 0.0f;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float xpn = __shfl_xor_sync(0xffffffffu, xn_arr[e], 4);
            if (live) {
                out_f[e] = (lane < 8) ? rope(xn_arr[e], xpn, d0 + e, 32, pos, INV) : xn_arr[e];
            }
        }
        if (!live) return;
    } else {
        __syncwarp();
        if (!live) return;

        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
        const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const int p = partner(d, HALF);
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
            out_f[e] = rope(xn, xpn, d, HALF, pos, INV);
        }
    }
    if (head < NQ) {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(Q + (static_cast<long long>(r) * NQ + head) * HD + d0, packed);
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = pg.pt ? page_byte_kv4(pg, pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(pos) * NKV + hk) * KV4_B;
        unsigned char* const kc_dst = thor_attn64::at_u8(LP, l, 0);
        unsigned char* const vc_dst = thor_attn64::at_u8(LP, l, 1);
        quant_store_warp(kc_dst + off, out_f, lane);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vf[2 * j] = __uint_as_float(vw[j] << 16);
            vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u);
        }
        quant_store_warp(vc_dst + off, vf, lane);
    } else {
        const uint4 packed = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                        pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d0, packed);
    }
}

// 2. 64-lane mixed contiguous + paged QSA pool (Grid: (max_rows / RATIO + 2, n_lanes), Block: 128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_pool_lanes64(const unsigned long long* __restrict__ LP,
                             const thor_attn64::LaneMeta* __restrict__ META, const float* __restrict__ W,
                             const float* __restrict__ INV, float eps, int DI, int HALF, int RATIO) {
    using namespace thor_kv4;
    __shared__ float scratch[32];
    __shared__ float xs[256];
    const int l = blockIdx.y;
    const thor_attn64::LaneMeta m = META[l];
    const int p0 = m.pos;
    const int b = p0 / RATIO + static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + m.rows) return;
    const Pg pg = thor_attn64::pg_of(m);
    const __nv_bfloat16* const IKC = thor_attn64::at_bf16(LP, l, 2);
    __nv_bfloat16* const POOLED = thor_attn64::at_bf16(LP, l, 3);
    const __nv_bfloat16* const keys = IKC + (pg.pt ? page_row_bf16(pg, RATIO * b, pg.ptok, DI) : 0);
    const long long first = pg.pt ? 0 : static_cast<long long>(RATIO) * b;
    float acc = tf_glue::bf(keys[first * DI + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, tf_glue::bf(keys[(first + k) * DI + d]));
    const float x = tf_glue::rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(tf_common::block_sum_serial(__fmul_rn(x, x), scratch), DI, eps);
    const int p = partner(d, HALF);
    const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    const long long at = pg.pt ? page_row_bf16(pg, b, pg.ptok / RATIO, DI) : static_cast<long long>(b) * DI;
    POOLED[at + d] = __float2bfloat16_rn(rope(xn, xpn, d, HALF, RATIO * b, INV));
}

// 3. 64-lane mixed contiguous + paged coalesced QSA decode scores (Grid: (cdiv(max_blocks, 64) * 2, 1, n_lanes), Block: 128).
// Each warp processes 8 aligned pooled blocks in 2x4 passes (1 page-table lookup, SMEM-cached IQ, float4 SC stores).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_scores_lanes64(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP,
                               const thor_attn64::LaneMeta* __restrict__ META, float* __restrict__ SC, int NB,
                               int RATIO, int TOP) {
    __shared__ uint2 iq_s[4][4][32];
    const int l = blockIdx.z;
    const thor_attn64::LaneMeta m = META[l];
    const int rows = m.rows;
    const int pos0 = m.pos;
    const int cmax = (pos0 + rows) / RATIO;
    if (cmax <= TOP) return;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int b_base = (static_cast<int>(blockIdx.x) * 4 + warp) * 8;
    const bool warp_active = b_base < cmax;

    const thor_kv4::Pg pg = thor_attn64::pg_of(m);
    const __nv_bfloat16* const POOLED = thor_attn64::at_bf16(LP, l, 3);
    const bool use_pg = pg.pt != nullptr;
    const int pg_bpb = use_pg ? (pg.ptok / RATIO) : 0;
    const bool aligned_pg = use_pg && ((pg_bpb & 7) == 0);

    uint2 kraw_all[8];
    if (warp_active) {
        if (aligned_pg) {
            const long long base_off = thor_kv4::page_row_bf16(pg, b_base, pg_bpb, thor_kv4::DI);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                kraw_all[j] = (b_base + j < cmax)
                    ? __ldg(reinterpret_cast<const uint2*>(
                        POOLED + base_off + static_cast<long long>(j) * thor_kv4::DI + 4 * lane))
                    : make_uint2(0u, 0u);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int b = b_base + j;
                const long long k_off = (b < cmax)
                    ? (use_pg ? thor_kv4::page_row_bf16(pg, b, pg_bpb, thor_kv4::DI)
                              : static_cast<long long>(b) * thor_kv4::DI)
                    : 0;
                kraw_all[j] = (b < cmax)
                    ? __ldg(reinterpret_cast<const uint2*>(POOLED + k_off + 4 * lane))
                    : make_uint2(0u, 0u);
            }
        }
    }

    const float scale = __fsqrt_rn(static_cast<float>(thor_kv4::DI));
    const __nv_bfloat16* const iq_base = IQ + static_cast<long long>(m.row0) * 4 * thor_kv4::DI;
    float* const sc_base = SC + static_cast<long long>(m.row0) * NB;

    for (int r0 = 0; r0 < rows; r0 += 4) {
        const int nr = min(4, rows - r0);
        const int total_u2 = nr * 4 * 32;
        for (int e = threadIdx.x; e < total_u2; e += 128) {
            const int rr = e >> 7;
            const int hh = (e >> 5) & 3;
            const int ll = e & 31;
            iq_s[rr][hh][ll] = __ldg(reinterpret_cast<const uint2*>(
                iq_base + (static_cast<long long>(r0 + rr) * 4 + hh) * thor_kv4::DI + 4 * ll));
        }
        __syncthreads();

        if (warp_active) {
#pragma unroll 1
            for (int rr = 0; rr < nr; ++rr) {
                const int r = r0 + rr;
                const int complete = (pos0 + r + 1) / RATIO;
                if (complete <= TOP || b_base >= complete) continue;
#pragma unroll
                for (int p4 = 0; p4 < 2; ++p4) {
                    const int b0 = b_base + p4 * 4;
                    if (b0 >= complete) break;
                    float tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint2 qraw = iq_s[rr][h][lane];
                        const float q0 = __uint_as_float(qraw.x << 16);
                        const float q1 = __uint_as_float(qraw.x & 0xFFFF0000u);
                        const float q2 = __uint_as_float(qraw.y << 16);
                        const float q3 = __uint_as_float(qraw.y & 0xFFFF0000u);
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint2 kr = kraw_all[p4 * 4 + j];
                            float part = 0.0f;
                            part = __fmaf_rn(__uint_as_float(kr.x << 16), q0, part);
                            part = __fmaf_rn(__uint_as_float(kr.x & 0xFFFF0000u), q1, part);
                            part = __fmaf_rn(__uint_as_float(kr.y << 16), q2, part);
                            part = __fmaf_rn(__uint_as_float(kr.y & 0xFFFF0000u), q3, part);
                            float s = part;
#pragma unroll
                            for (int o = 16; o > 0; o >>= 1) s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, o));
                            tot[j] = __fadd_rn(tot[j], fmaxf(s, 0.0f));
                        }
                    }
                    if (lane == 0) {
                        float* const dst = sc_base + static_cast<long long>(r) * NB + b0;
                        if (b0 + 3 < complete) {
                            *reinterpret_cast<float4*>(dst) = make_float4(
                                __fdiv_rn(tot[0], scale), __fdiv_rn(tot[1], scale),
                                __fdiv_rn(tot[2], scale), __fdiv_rn(tot[3], scale));
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (b0 + j < complete) dst[j] = __fdiv_rn(tot[j], scale);
                            }
                        }
                    }
                }
            }
        }
        if (r0 + 4 < rows) __syncthreads();
    }
}

// 4. 64-lane QSA radix select (Grid: (R), Block: 128, 3-pass 11/11/10-bit register-resident).
namespace thor_sel64 {
constexpr unsigned FULL = 0xffffffffu;
constexpr int B0 = 11;
template <int P> struct Digit {
    static constexpr int B1 = (33 - B0) / 2, B2 = 32 - B0 - B1;
    static constexpr int BITS = P == 0 ? B0 : P == 1 ? B1 : B2;
    static constexpr int SHIFT = P == 0 ? 32 - B0 : P == 1 ? B2 : 0;
};

template <int KPT>
__device__ __forceinline__ void load_tile(uint32_t (&key)[KPT], const float* __restrict__ row, int base, int complete,
                                          int lane) {
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        const int b = base + 32 * i + lane;
        key[i] = b < complete ? thor_attn64::qsa_key(__ldg(row + b)) : 0u;
    }
}

template <int P, int KPT>
__device__ __forceinline__ void count(int* hist, const uint32_t (&key)[KPT], uint32_t prefix, int base, int complete,
                                      int lane) {
    using D = Digit<P>;
    constexpr int SH = D::SHIFT, MASK = (1 << D::BITS) - 1, HI = SH + D::BITS;
#pragma unroll
    for (int i = 0; i < KPT; ++i) {
        bool in = base + 32 * i + lane < complete;
        if constexpr (P > 0) in = in && (key[i] >> HI) == (prefix >> HI);
        if (in) atomicAdd(&hist[(key[i] >> SH) & MASK], 1);
    }
}

template <int THREADS, int BINS>
__device__ __forceinline__ void find(const int* hist, int* wsum, int* found, int need, int w, int lane) {
    constexpr int NW = THREADS / 32, BPT = BINS >= THREADS ? BINS / THREADS : 1;
    const int t = threadIdx.x;
    const bool has = t * BPT < BINS;
    int s = 0;
    if (has) {
#pragma unroll
        for (int j = 0; j < BPT; ++j) s += hist[t * BPT + j];
    }
    int x = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(FULL, x, o);
        if (lane + o < 32) x += y;
    }
    if (lane == 0) wsum[w] = x;
    __syncthreads();
    int after = 0;
#pragma unroll
    for (int v = 0; v < NW; ++v) {
        if (v > w) after += wsum[v];
    }
    const int incl = x + after, excl = incl - s;
    if (has && excl < need && need <= incl) {
        int run = excl;
        for (int j = BPT - 1; j >= 0; --j) {
            const int c = hist[t * BPT + j];
            if (run + c >= need) {
                found[0] = t * BPT + j;
                found[1] = need - run;
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step(int* hist, int* wsum, int* found, uint32_t (&key)[KPT], const float* row,
                                     int complete, int tiles, uint32_t& prefix, int& need, int w, int lane) {
    constexpr int TILE = THREADS * KPT, BINS = 1 << Digit<P>::BITS;
    for (int i = threadIdx.x; i < BINS; i += THREADS) hist[i] = 0;
    __syncthreads();
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        count<P, KPT>(hist, key, prefix, base, complete, lane);
    }
    __syncthreads();
    find<THREADS, BINS>(hist, wsum, found, need, w, lane);
    prefix |= uint32_t(found[0]) << Digit<P>::SHIFT;
    need = found[1];
}
}  // namespace thor_sel64

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_qsa_select_lanes64(const float* __restrict__ sc, const thor_attn64::LaneMeta* __restrict__ META,
                               const int* __restrict__ RLANE, int* __restrict__ ids, int* __restrict__ nkr,
                               int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    using namespace thor_sel64;
    constexpr int THREADS = 128, KPT = 8, NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    __shared__ int hist[1 << B0];
    __shared__ int wsum[NW], wa[NW], we[NW];
    __shared__ int found[2];

    const int r = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const int l = __ldg(RLANE + r);
    if (l < 0) return;
    const int end = META[l].shift + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }
    const float* row = sc + static_cast<long long>(r) * nb;
    int* out = ids + static_cast<long long>(r) * idw;
    const int tiles = (complete + TILE - 1) / TILE;
    uint32_t key[KPT];
    if (tiles == 1) load_tile<KPT>(key, row, w * SEG, complete, lane);
    uint32_t prefix = 0;
    int need = top;
    step<0, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<1, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    step<2, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane);
    const uint32_t cut = prefix;
    const unsigned below = (1u << lane) - 1u;
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) load_tile<KPT>(key, row, base, complete, lane);
        int na = 0, ne = 0;
#pragma unroll
        for (int i = 0; i < KPT; ++i) {
            const bool ok = base + 32 * i + lane < complete;
            na += __popc(__ballot_sync(FULL, ok && key[i] > cut));
            ne += __popc(__ballot_sync(FULL, ok && key[i] == cut));
        }
        if (lane == 0) {
            wa[w] = na;
            we[w] = ne;
        }
        __syncthreads();
        int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
#pragma unroll
        for (int v = 0; v < NW; ++v) {
            const int e = we[v];
            const int c = wa[v] + min(max(need - (eq_carry + eq_tile), 0), e);
            if (v == w) {
                eq_before = eq_carry + eq_tile;
                at = placed + chosen_tile;
                mine = c;
            }
            eq_tile += e;
            chosen_tile += c;
        }
        __syncthreads();
        if (mine > 0) {
            int eq_seen = eq_before;
            const int eq_take = need;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const int b = base + 32 * i + lane;
                const bool ok = b < complete;
                const bool above = ok && key[i] > cut, equal = ok && key[i] == cut;
                const unsigned em = __ballot_sync(FULL, equal);
                const bool chosen = above || (equal && (eq_seen + __popc(em & below) < eq_take));
                const unsigned cm = __ballot_sync(FULL, chosen);
                if (chosen) {
                    const int p = at + __popc(cm & below);
                    for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
                }
                eq_seen += __popc(em);
                at += __popc(cm);
            }
        }
        eq_carry += eq_tile;
        placed += chosen_tile;
    }
    const int tail = end - ratio * complete;
    if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

// 4b. V21 Strike 4D (`TF_THOR_V21_QSA_TOP512=1`): Single-Kernel Register-Cached Warp-Aggregated Multi-Lane QSA Top-512.
// Eliminates 4x DRAM score re-reads on 12K-64K context + collapses 32-way SMEM atomics via `__match_any_sync`
// + vectorized float4 loads + coalesced int4 burst stores (credit: ALDRISE V8.2 @robertjala & @Blackwellboy, Apache-2.0).
namespace thor_sel64_v21 {

using thor_sel64::B0;
using thor_sel64::Digit;
using thor_sel64::FULL;
__device__ __forceinline__ uint32_t key_of(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
constexpr uint32_t ZERO_KEY = 0x80000000u;

__device__ __forceinline__ void warp_hist_add(int* hist, uint32_t bin, bool active, int lane) {
    const unsigned am = __ballot_sync(FULL, active);
    if (!am) return;
    if (active) {
        const unsigned peers = __match_any_sync(am, bin);
        if (lane == (__ffs(static_cast<int>(peers)) - 1)) {
            atomicAdd(&hist[bin], __popc(peers));
        }
    }
}

template <int THREADS, int BINS>
__device__ __forceinline__ void clear_hist(int* hist) {
    constexpr int N4 = BINS / 4;
    for (int i = threadIdx.x; i < N4; i += THREADS) {
        *reinterpret_cast<int4*>(hist + 4 * i) = make_int4(0, 0, 0, 0);
    }
}

template <int KPT>
__device__ __forceinline__ bool load_tile_f4(uint32_t (&key)[KPT], const float* __restrict__ row, int base,
                                             int complete, int lane, bool aligned16) {
    static_assert((KPT & 3) == 0, "KPT must be multiple of 4");
    uint32_t sign_and = 0x80000000u;
#pragma unroll
    for (int i4 = 0; i4 < KPT / 4; ++i4) {
        const int b0 = base + 128 * i4 + 4 * lane;
        if (aligned16 && b0 + 3 < complete) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(row + b0));
            const uint32_t k0 = key_of(v.x), k1 = key_of(v.y), k2 = key_of(v.z), k3 = key_of(v.w);
            key[4 * i4 + 0] = k0;
            key[4 * i4 + 1] = k1;
            key[4 * i4 + 2] = k2;
            key[4 * i4 + 3] = k3;
            sign_and &= (k0 & k1 & k2 & k3);
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = b0 + j;
                if (b < complete) {
                    const uint32_t k = key_of(__ldg(row + b));
                    key[4 * i4 + j] = k;
                    sign_and &= k;
                } else {
                    key[4 * i4 + j] = 0u;
                }
            }
        }
    }
    return (sign_and & 0x80000000u) == 0u;
}

template <int THREADS, int BINS>
__device__ __forceinline__ void find(const int* hist, int* wsum, int* found, int need, int w, int lane) {
    constexpr int NW = THREADS / 32, BPT = BINS >= THREADS ? BINS / THREADS : 1;
    const int t = static_cast<int>(threadIdx.x);
    const bool has = t * BPT < BINS;
    int s = 0;
    if (has) {
#pragma unroll
        for (int j = 0; j < BPT; ++j) s += hist[t * BPT + j];
    }
    int x = s;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_down_sync(FULL, x, o);
        if (lane + o < 32) x += y;
    }
    if (lane == 0) wsum[w] = x;
    __syncthreads();
    int after = 0;
#pragma unroll 1
    for (int v = w + 1; v < NW; ++v) after += wsum[v];
    const int incl = x + after, excl = incl - s;
    if (has && excl < need && need <= incl) {
        int run = excl;
        for (int j = BPT - 1; j >= 0; --j) {
            const int c = hist[t * BPT + j];
            if (run + c >= need) {
                found[0] = t * BPT + j;
                found[1] = need - run;
                found[3] = c;
                break;
            }
            run += c;
        }
    }
    __syncthreads();
}

template <int P, int THREADS, int KPT>
__device__ __forceinline__ void step_generic(int* hist, int* wsum, int* found, uint32_t (&key)[KPT],
                                             const float* row, int complete, int tiles, uint32_t& prefix, int& need,
                                             int w, int lane, bool aligned16) {
    using D = Digit<P>;
    constexpr int TILE = THREADS * KPT, BINS = 1 << D::BITS, SH = D::SHIFT, MASK = BINS - 1, HI = SH + D::BITS;
    constexpr int ZERO_BIN = (ZERO_KEY >> SH) & MASK;
    clear_hist<THREADS, BINS>(hist);
    __syncthreads();
    int zc = 0;
    for (int t = 0; t < tiles; ++t) {
        const int base = t * TILE + w * 32 * KPT;
        if (tiles > 1) (void)load_tile_f4<KPT>(key, row, base, complete, lane, aligned16);
#pragma unroll
        for (int i4 = 0; i4 < KPT / 4; ++i4) {
            const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bool ok = (b0 + j) < complete;
                const uint32_t k = key[4 * i4 + j];
                bool emit = false;
                uint32_t bin = 0u;
                if (ok) {
                    if constexpr (P == 0) {
                        if (k == ZERO_KEY) ++zc;
                        else { emit = true; bin = (k >> SH) & MASK; }
                    } else if ((k >> HI) == (prefix >> HI)) {
                        if (k == ZERO_KEY) ++zc;
                        else { emit = true; bin = (k >> SH) & MASK; }
                    }
                }
                warp_hist_add(hist, bin, emit, lane);
            }
        }
    }
    if (__any_sync(FULL, zc != 0)) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
        if (lane == 0) atomicAdd(&hist[ZERO_BIN], zc);
    }
    __syncthreads();
    find<THREADS, BINS>(hist, wsum, found, need, w, lane);
    prefix |= static_cast<uint32_t>(found[0]) << SH;
    need = found[1];
}

template <int THREADS, int KPT>
__device__ __forceinline__ void select_lanes64_v21_impl(const float* __restrict__ sc,
                                                        const thor_attn64::LaneMeta* __restrict__ META,
                                                        const int* __restrict__ RLANE, int* __restrict__ ids,
                                                        int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                        int top, int ratio) {
    constexpr int NW = THREADS / 32, SEG = 32 * KPT, TILE = THREADS * KPT;
    __shared__ int hist[1 << B0];
    __shared__ int wsum[NW], wa[NW], we[NW];
    __shared__ int found[6];

    const int r = static_cast<int>(blockIdx.x), lane = static_cast<int>(threadIdx.x) & 31,
              w = static_cast<int>(threadIdx.x) >> 5;
    const int l = __ldg(RLANE + r);
    if (l < 0) return;
    const int end = META[l].shift + r + 1;
    const int complete = end / ratio;
    if (complete <= top) {
        if (threadIdx.x == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }

    const float* const row = sc + static_cast<long long>(r) * nb;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int tiles = (complete + TILE - 1) / TILE;
    if (threadIdx.x == 0) found[4] = 0;

    uint32_t key[KPT];
    if (tiles == 1) {
        const bool any_neg = load_tile_f4<KPT>(key, row, w * SEG, complete, lane, aligned16);
        clear_hist<THREADS, (1 << B0)>(hist);
        if (__any_sync(FULL, any_neg)) {
            if (lane == 0) atomicOr(&found[4], 1);
        }
    }
    __syncthreads();

    uint32_t cut = 0u;
    int need = top;
    const bool all_nonneg = (tiles == 1) && (found[4] == 0);

    if (all_nonneg) {
        int zc = 0;
#pragma unroll
        for (int i = 0; i < KPT; ++i) {
            const uint32_t k = key[i];
            if (k == ZERO_KEY) ++zc;
            warp_hist_add(hist, (k >> 20) & 0x7FFu, k > ZERO_KEY, lane);
        }
        if (__any_sync(FULL, zc != 0)) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
            if (lane == 0) atomicAdd(&hist[0], zc);
        }
        __syncthreads();
        find<THREADS, (1 << B0)>(hist, wsum, found, need, w, lane);
        cut = ZERO_KEY | (static_cast<uint32_t>(found[0]) << 20);
        need = found[1];
        const int cand0 = found[3];

        if (cut == ZERO_KEY) {
            // exact +0.0f tie boundary
        } else if (cand0 == 1) {
            uint32_t hit = 0u;
            const uint32_t p0 = cut >> 20;
#pragma unroll
            for (int i = 0; i < KPT; ++i) if ((key[i] >> 20) == p0) hit = key[i];
            if (__any_sync(FULL, hit != 0u)) {
                const uint32_t wh = __reduce_max_sync(FULL, hit);
                if (lane == 0) found[5] = static_cast<int>(wh);
            }
            __syncthreads();
            cut = static_cast<uint32_t>(found[5]);
            need = 1;
        } else if (cand0 == need) {
            if (threadIdx.x == 0) found[5] = static_cast<int>(0xFFFFFFFFu);
            __syncthreads();
            uint32_t mn = 0xFFFFFFFFu;
            const uint32_t p0 = cut >> 20;
#pragma unroll
            for (int i = 0; i < KPT; ++i) if ((key[i] >> 20) == p0 && key[i] < mn) mn = key[i];
            if (__any_sync(FULL, mn != 0xFFFFFFFFu)) {
                const uint32_t wm = __reduce_min_sync(FULL, mn);
                if (lane == 0) atomicMin(reinterpret_cast<unsigned*>(&found[5]), wm);
            }
            __syncthreads();
            cut = static_cast<uint32_t>(found[5]);
            need = cand0;
        } else {
            clear_hist<THREADS, 1024>(hist);
            __syncthreads();
            const uint32_t p0 = cut >> 20;
            bool has_cand = false;
#pragma unroll
            for (int i = 0; i < KPT; ++i) {
                const uint32_t k = key[i];
                const bool m = ((k >> 20) == p0);
                if (m) has_cand = true;
                warp_hist_add(hist, (k >> 10) & 0x3FFu, m, lane);
            }
            __syncthreads();
            find<THREADS, 1024>(hist, wsum, found, need, w, lane);
            cut |= static_cast<uint32_t>(found[0]) << 10;
            need = found[1];
            const int cand1 = found[3];

            if (cand1 == 1) {
                uint32_t hit = 0u;
                const uint32_t p1 = cut >> 10;
                if (has_cand) {
#pragma unroll
                    for (int i = 0; i < KPT; ++i) if ((key[i] >> 10) == p1) hit = key[i];
                }
                if (__any_sync(FULL, hit != 0u)) {
                    const uint32_t wh = __reduce_max_sync(FULL, hit);
                    if (lane == 0) found[5] = static_cast<int>(wh);
                }
                __syncthreads();
                cut = static_cast<uint32_t>(found[5]);
                need = 1;
            } else if (cand1 == need) {
                if (threadIdx.x == 0) found[5] = static_cast<int>(0xFFFFFFFFu);
                __syncthreads();
                uint32_t mn = 0xFFFFFFFFu;
                const uint32_t p1 = cut >> 10;
                if (has_cand) {
#pragma unroll
                    for (int i = 0; i < KPT; ++i) if ((key[i] >> 10) == p1 && key[i] < mn) mn = key[i];
                }
                if (__any_sync(FULL, mn != 0xFFFFFFFFu)) {
                    const uint32_t wm = __reduce_min_sync(FULL, mn);
                    if (lane == 0) atomicMin(reinterpret_cast<unsigned*>(&found[5]), wm);
                }
                __syncthreads();
                cut = static_cast<uint32_t>(found[5]);
                need = cand1;
            } else {
                clear_hist<THREADS, 1024>(hist);
                __syncthreads();
                const uint32_t p1 = cut >> 10;
                if (__any_sync(FULL, has_cand)) {
#pragma unroll
                    for (int i = 0; i < KPT; ++i) {
                        const uint32_t k = key[i];
                        warp_hist_add(hist, k & 0x3FFu, (k >> 10) == p1, lane);
                    }
                }
                __syncthreads();
                find<THREADS, 1024>(hist, wsum, found, need, w, lane);
                cut |= static_cast<uint32_t>(found[0]);
                need = found[1];
            }
        }
    } else {
        uint32_t prefix = 0u;
        step_generic<0, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane, aligned16);
        step_generic<1, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane, aligned16);
        step_generic<2, THREADS, KPT>(hist, wsum, found, key, row, complete, tiles, prefix, need, w, lane, aligned16);
        cut = prefix;
    }

    const bool stage_smem = (top <= (1 << B0));
    int* const out = ids + static_cast<long long>(r) * idw;
    int eq_carry = 0, placed = 0;
    for (int t = 0; t < tiles && placed < top; ++t) {
        const int base = t * TILE + w * SEG;
        if (tiles > 1) (void)load_tile_f4<KPT>(key, row, base, complete, lane, aligned16);
        int na = 0, ne = 0;
        uint32_t ab_bits = 0u, eq_bits = 0u;
#pragma unroll
        for (int i4 = 0; i4 < KPT / 4; ++i4) {
            const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = 4 * i4 + j;
                const uint32_t k = key[idx];
                const bool ok = all_nonneg ? true : ((b0 + j) < complete);
                if (ok && k > cut) { ab_bits |= (1u << idx); ++na; }
                else if (ok && k == cut) { eq_bits |= (1u << idx); ++ne; }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            na += __shfl_xor_sync(FULL, na, o);
            ne += __shfl_xor_sync(FULL, ne, o);
        }
        if (lane == 0) { wa[w] = na; we[w] = ne; }
        __syncthreads();
        int eq_tile = 0, chosen_tile = 0, eq_before = 0, at = 0, mine = 0;
#pragma unroll 1
        for (int v = 0; v < NW; ++v) {
            const int e = we[v];
            const int c = wa[v] + min(max(need - (eq_carry + eq_tile), 0), e);
            if (v == w) { eq_before = eq_carry + eq_tile; at = placed + chosen_tile; mine = c; }
            eq_tile += e;
            chosen_tile += c;
        }
        __syncthreads();
        eq_carry += eq_tile;
        placed += chosen_tile;
        if (mine > 0) {
            int eq_seen = eq_before, pos = at;
            for (int i4 = 0; i4 < KPT / 4; ++i4) {
                const uint32_t ab4 = (ab_bits >> (4 * i4)) & 0xFu;
                const uint32_t eq4 = (eq_bits >> (4 * i4)) & 0xFu;
                if (__any_sync(FULL, ab4 | eq4)) {
                    int eq_excl = eq_seen;
                    if (__any_sync(FULL, eq4)) {
                        int e_inc = __popc(eq4), e_mine = e_inc;
#pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int y = __shfl_up_sync(FULL, e_inc, o);
                            if (lane >= o) e_inc += y;
                        }
                        eq_excl = eq_seen + e_inc - e_mine;
                        eq_seen += __shfl_sync(FULL, e_inc, 31);
                    }
                    uint32_t ch4 = 0u;
                    int eq_r = eq_excl;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const bool ab = (ab4 >> j) & 1u;
                        const bool eq = (eq4 >> j) & 1u;
                        if (eq) ++eq_r;
                        if (ab || (eq && eq_r <= need)) ch4 |= (1u << j);
                    }
                    int c_inc = __popc(ch4), c_mine = c_inc;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(FULL, c_inc, o);
                        if (lane >= o) c_inc += y;
                    }
                    int p = pos + c_inc - c_mine;
                    pos += __shfl_sync(FULL, c_inc, 31);
                    if (ch4 != 0u) {
                        const int b0 = base + 128 * i4 + 4 * lane;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if ((ch4 >> j) & 1u) {
                                if (stage_smem) hist[p] = b0 + j;
                                else for (int k = 0; k < ratio; ++k) out[p * ratio + k] = (b0 + j) * ratio + k;
                                ++p;
                            }
                        }
                    }
                }
            }
        }
    }

    if (stage_smem) {
        __syncthreads();
        if (ratio == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b4 = hist[p] * 4;
                *reinterpret_cast<int4*>(out + 4 * p) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
            }
        } else {
            for (int p = threadIdx.x; p < top; p += THREADS) {
                const int b = hist[p];
                for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
            }
        }
    }

    const int tail = end - ratio * complete;
    if (threadIdx.x < tail) out[top * ratio + threadIdx.x] = ratio * complete + threadIdx.x;
    if (threadIdx.x == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

}  // namespace thor_sel64_v21

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_qsa_select_lanes64_v21(const float* __restrict__ sc, const thor_attn64::LaneMeta* __restrict__ META,
                                   const int* __restrict__ RLANE, int* __restrict__ ids, int* __restrict__ nkr,
                                   int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    thor_sel64_v21::select_lanes64_v21_impl<256, 16>(sc, META, RLANE, ids, nkr, spr, nb, idw, top, ratio);
}

extern "C" __global__ void __launch_bounds__(512, 1)
    tf_thor_qsa_select_lanes64_v21_64k(const float* __restrict__ sc, const thor_attn64::LaneMeta* __restrict__ META,
                                       const int* __restrict__ RLANE, int* __restrict__ ids, int* __restrict__ nkr,
                                       int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    thor_sel64_v21::select_lanes64_v21_impl<512, 32>(sc, META, RLANE, ids, nkr, spr, nb, idw, top, ratio);
}

// 5. 64-lane mixed contiguous + paged NVFP4 split-KV attention chunks (Grid: (R, HK, chunks), Block: 128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_lanes64(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                               const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                               float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                               const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                               int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    const int l = __ldg(RLANE + blockIdx.x);
    if (l < 0) return;
    thor_kv4::kv4_chunks_body<false, true, true, false>(
        Q, thor_attn64::at_u8(LP, l, 0), thor_attn64::at_u8(LP, l, 1), nullptr, PO, PM, PL, IDS, NKR, SPR, H, HK, G,
        CH, NCH, SCALE, IDW, QSA, thor_kv4::Pg{}, META + l);
}

// 5b. G <= 8 specialized 64-lane NVFP4 split-KV chunks (Grid: (chunks, HK, R), halves SMEM and accumulators).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_kv4_chunks_lanes64_g8(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP,
                                  const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                                  float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                  const int* __restrict__ IDS, const int* __restrict__ NKR,
                                  const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE,
                                  int IDW, int QSA) {
    const int l = __ldg(RLANE + blockIdx.z);
    if (l < 0) return;
    thor_kv4::kv4_chunks_body<false, true, true, true, 1>(
        Q, thor_attn64::at_u8(LP, l, 0), thor_attn64::at_u8(LP, l, 1), nullptr, PO, PM, PL, IDS, NKR, SPR, H, HK, G,
        CH, NCH, SCALE, IDW, QSA, thor_kv4::Pg{}, META + l);
}

// 6. 64-lane attention merge (Grid: (R, H), Block: 64, float4 vectorized + parallel chunk prefetch).
extern "C" __global__ void __launch_bounds__(64)
    tf_thor_attn_merge_lanes64(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                               const thor_attn64::LaneMeta* __restrict__ META, const int* __restrict__ RLANE,
                               __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                               const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, int QSA) {
    const int r = blockIdx.x, head = blockIdx.y, d0 = threadIdx.x * 4;
    const int l = __ldg(RLANE + r);
    if (l < 0) {
        *reinterpret_cast<uint2*>(OUT + (static_cast<long long>(r) * H + head) * thor_kv4::HD + d0) = make_uint2(0u, 0u);
        return;
    }
    int n = META[l].shift + r + 1;
    if (QSA && SPR[r] != 0) n = NKR[r];
    const int chunks = (n + CH - 1) / CH;
    float m = -INFINITY, ll = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    auto merge_step = [&](float cm, float cl, float4 co) {
        const bool active = cl > 0.0f;
        const float next = active ? fmaxf(m, cm) : m;
        const float a = active ? (m == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m, next))) : 1.0f;
        const float b = active ? tf_glue::tf_exp(__fsub_rn(cm, next)) : 0.0f;
        o0 = __fmaf_rn(co.x, b, __fmul_rn(o0, a));
        o1 = __fmaf_rn(co.y, b, __fmul_rn(o1, a));
        o2 = __fmaf_rn(co.z, b, __fmul_rn(o2, a));
        o3 = __fmaf_rn(co.w, b, __fmul_rn(o3, a));
        ll = __fmaf_rn(cl, b, __fmul_rn(ll, a));
        m = next;
    };
    if (chunks <= 5) {
        const long long b0 = (static_cast<long long>(r) * NCH) * H + head;
        const long long step = static_cast<long long>(H);
        const float cm0 = chunks > 0 ? __ldg(PM + b0) : 0.0f;
        const float cl0 = chunks > 0 ? __ldg(PL + b0) : 0.0f;
        const float4 co0 = chunks > 0 ? __ldg(reinterpret_cast<const float4*>(PO + b0 * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm1 = chunks > 1 ? __ldg(PM + b0 + step) : 0.0f;
        const float cl1 = chunks > 1 ? __ldg(PL + b0 + step) : 0.0f;
        const float4 co1 = chunks > 1 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm2 = chunks > 2 ? __ldg(PM + b0 + 2 * step) : 0.0f;
        const float cl2 = chunks > 2 ? __ldg(PL + b0 + 2 * step) : 0.0f;
        const float4 co2 = chunks > 2 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 2 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm3 = chunks > 3 ? __ldg(PM + b0 + 3 * step) : 0.0f;
        const float cl3 = chunks > 3 ? __ldg(PL + b0 + 3 * step) : 0.0f;
        const float4 co3 = chunks > 3 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 3 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        const float cm4 = chunks > 4 ? __ldg(PM + b0 + 4 * step) : 0.0f;
        const float cl4 = chunks > 4 ? __ldg(PL + b0 + 4 * step) : 0.0f;
        const float4 co4 = chunks > 4 ? __ldg(reinterpret_cast<const float4*>(PO + (b0 + 4 * step) * thor_kv4::HD + d0)) : make_float4(0, 0, 0, 0);
        if (chunks > 0) merge_step(cm0, cl0, co0);
        if (chunks > 1) merge_step(cm1, cl1, co1);
        if (chunks > 2) merge_step(cm2, cl2, co2);
        if (chunks > 3) merge_step(cm3, cl3, co3);
        if (chunks > 4) merge_step(cm4, cl4, co4);
    } else {
        for (int c = 0; c < chunks; ++c) {
            const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
            merge_step(__ldg(PM + base), __ldg(PL + base),
                       __ldg(reinterpret_cast<const float4*>(PO + base * thor_kv4::HD + d0)));
        }
    }
    const uint32_t p01 = thor_kv4::pack_bf2(__fdiv_rn(o0, ll), __fdiv_rn(o1, ll));
    const uint32_t p23 = thor_kv4::pack_bf2(__fdiv_rn(o2, ll), __fdiv_rn(o3, ll));
    *reinterpret_cast<uint2*>(OUT + (static_cast<long long>(r) * H + head) * thor_kv4::HD + d0) = make_uint2(p01, p23);
}

// ---- V24 SG-6 Kernel A: 20-SM Split-KV G8 + Union-KV Batched M=2..16 NVFP4 Decode Attention ----
namespace thor_kv4_v24 {

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void cp16z_evict_first(void* dst, const void* src, bool live, uint64_t policy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s), "l"(src), "r"(live ? 16 : 0), "l"(policy) : "memory");
#else
    qmm_frag::cp16z(dst, src, live);
#endif
}

// Kernel A1: 20-SM Split-KV G8 (G <= 8, 128 threads, ~24 KiB SMEM, 4+ CTAs/SM, evict_first KV loads).
// Grid: (NCH, HK, R), Block: 128. Last chunk (c == NCH - 1) absorbs any trailing 0..3 unpooled tokens seamlessly.
template <bool PAGED>
__device__ __forceinline__ void kv4_chunks_g8_body(const __nv_bfloat16* __restrict__ Q,
                                                   const unsigned char* __restrict__ KC,
                                                   const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                                   float* __restrict__ PO, float* __restrict__ PM,
                                                   float* __restrict__ PL, const int* __restrict__ IDS,
                                                   const int* __restrict__ NKR, const int* __restrict__ SPR,
                                                   int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                                                   int QSA, thor_kv4::Pg pg = {}) {
    constexpr int QR_ACT = 8;
    constexpr int TK = thor_kv4::TK;
    constexpr int HD = thor_kv4::HD;
    constexpr int KV4_B = thor_kv4::KV4_B;
    constexpr int KV4_CHUNKS16 = thor_kv4::KV4_CHUNKS16;

    __shared__ __align__(16) __nv_bfloat16 qs[QR_ACT][HD + 8];
    __shared__ __align__(16) unsigned char ks[2][TK][KV4_B];
    __shared__ __align__(16) unsigned char vs[2][TK][KV4_B];
    __shared__ __align__(16) __nv_bfloat16 ps[QR_ACT][TK + 8];
    __shared__ float red_m[4][QR_ACT], red_l[4][QR_ACT];
    __shared__ int key_ids[2][TK];
    __shared__ long long key_at[PAGED ? 2 : 1][PAGED ? TK : 1];

    const int c = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int r = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    int n = __ldg(POS0) + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = (__ldg(SPR + r) != 0);
        if (sparse) n = __ldg(NKR + r);
    }
    const int start = c * CH;
    if (start >= n) return;
    const int end_k = (c + 1 == NCH) ? n : min(n, start + CH);
    const int tiles = end_k - start;

    for (int e = tid; e < QR_ACT * (HD / 8); e += 128) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v], Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v,
                        i < G);
    }

    const uint64_t ev_pol = l2_evict_first_policy();
    auto load_tile = [&](int t0, int buf) {
        if (tid < TK) {
            const int ki = start + t0 + tid;
            const int key = (ki < end_k) ? (sparse ? __ldg(IDS + static_cast<long long>(r) * IDW + ki) : ki) : -1;
            key_ids[buf][tid] = key;
            if constexpr (PAGED) {
                key_at[buf][tid] = thor_kv4::page_byte_kv4(pg, max(key, 0), HK) + static_cast<long long>(hk) * KV4_B;
            }
        }
        __syncthreads();
        for (int e = tid; e < TK * KV4_CHUNKS16; e += 128) {
            const int k = e / KV4_CHUNKS16, ch16 = (e - k * KV4_CHUNKS16) * 16;
            const int key = key_ids[buf][k];
            const long long off = PAGED ? key_at[buf][k]
                                        : (static_cast<long long>(max(key, 0)) * HK + hk) * KV4_B;
            cp16z_evict_first(&ks[buf][k][ch16], KC + off + ch16, key >= 0, ev_pol);
            cp16z_evict_first(&vs[buf][k][ch16], VC + off + ch16, key >= 0, ev_pol);
        }
        qmm_frag::commit();
    };

    float m = -INFINITY, l = 0.0f;
    float o_ev[4][2] = {};
    float o_od[4][2] = {};
    load_tile(0, 0);
    for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
        const int buf = it & 1;
        const bool ahead = t0 + TK < tiles;
        if (ahead) load_tile(t0 + TK, buf ^ 1);
        if (ahead) qmm_frag::wait<1>();
        else qmm_frag::wait<0>();
        __syncthreads();

        float s[2] = {0.0f, 0.0f};
        const unsigned char* kr = ks[buf][warp * 8 + g];
#pragma unroll 1
        for (int q4 = 0; q4 < 4; ++q4) {
            uint32_t sdup[4];
            thor_kv4::e4m3_quad_dup_bf16x2(*reinterpret_cast<const uint32_t*>(kr + 128 + q4 * 4), sdup);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kstep = q4 * 4 + j;
                const uint32_t c0 = kr[8 * kstep + t];
                const uint32_t c1 = kr[8 * kstep + 4 + t];
                const uint32_t b0 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(c0), sdup[j]);
                const uint32_t b1 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(c1), sdup[j]);
                uint32_t a02[2];
                qmm_frag::ldmatrix2(a02, &qs[lane & 7][kstep * 16 + ((lane >> 3) & 1) * 8]);
                thor_kv4::mma_top8(s, a02, b0, b1);
            }
        }

        float tile_m = -INFINITY;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const bool valid = key_ids[buf][warp * 8 + 2 * t + e] >= 0;
            s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
            tile_m = fmaxf(tile_m, s[e]);
        }
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 1));
        tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 2));
        if (t == 0) red_m[warp][g] = tile_m;
        __syncthreads();

        const float tm = fmaxf(fmaxf(red_m[0][g], red_m[1][g]), fmaxf(red_m[2][g], red_m[3][g]));
        const bool active = tm != -INFINITY;
        const float next_m = active ? fmaxf(m, tm) : m;
        const float alpha = active ? (m == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m, next_m))) : 1.0f;
        float rows_l = 0.0f;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float p = (s[e] == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[e], next_m));
            rows_l = __fadd_rn(rows_l, p);
            ps[g][warp * 8 + 2 * t + e] = __float2bfloat16_rn(p);
        }
        rows_l = __fadd_rn(rows_l, __shfl_xor_sync(0xffffffffu, rows_l, 1));
        rows_l = __fadd_rn(rows_l, __shfl_xor_sync(0xffffffffu, rows_l, 2));
        if (t == 0) red_l[warp][g] = rows_l;
        __syncthreads();

        const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][g], red_l[1][g]), red_l[2][g]), red_l[3][g]);
        l = __fmaf_rn(l, alpha, sum);
        m = next_m;

#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            o_ev[g4][0] = __fmul_rn(o_ev[g4][0], alpha);
            o_ev[g4][1] = __fmul_rn(o_ev[g4][1], alpha);
            o_od[g4][0] = __fmul_rn(o_od[g4][0], alpha);
            o_od[g4][1] = __fmul_rn(o_od[g4][1], alpha);
        }

#pragma unroll
        for (int kk = 0; kk < TK / 16; ++kk) {
            uint32_t a_top8[2];
            qmm_frag::ldmatrix2(a_top8, &ps[lane & 7][kk * 16 + ((lane >> 3) & 1) * 8]);
            const int k0_v = kk * 16 + 2 * t;
            const int k1_v = k0_v + 1;
            const int k2_v = k0_v + 8;
            const int k3_v = k0_v + 9;
            const uint32_t sw0 = *reinterpret_cast<const uint32_t*>(&vs[buf][k0_v][128 + warp * 4]);
            const uint32_t sw1 = *reinterpret_cast<const uint32_t*>(&vs[buf][k1_v][128 + warp * 4]);
            const uint32_t sw2 = *reinterpret_cast<const uint32_t*>(&vs[buf][k2_v][128 + warp * 4]);
            const uint32_t sw3 = *reinterpret_cast<const uint32_t*>(&vs[buf][k3_v][128 + warp * 4]);
#pragma unroll
            for (int h2 = 0; h2 < 2; ++h2) {
                uint32_t s0[2], s1[2], s2[2], s3[2];
                thor_kv4::e4m3_pair_dup_bf16x2(sw0 >> (16 * h2), s0[0], s0[1]);
                thor_kv4::e4m3_pair_dup_bf16x2(sw1 >> (16 * h2), s1[0], s1[1]);
                thor_kv4::e4m3_pair_dup_bf16x2(sw2 >> (16 * h2), s2[0], s2[1]);
                thor_kv4::e4m3_pair_dup_bf16x2(sw3 >> (16 * h2), s3[0], s3[1]);
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
                    const int g4 = h2 * 2 + g2;
                    const int col_b = (warp * 4 + g4) * 8 + g;
                    const uint32_t p0 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(vs[buf][k0_v][col_b]), s0[g2]);
                    const uint32_t p1 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(vs[buf][k1_v][col_b]), s1[g2]);
                    const uint32_t p2 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(vs[buf][k2_v][col_b]), s2[g2]);
                    const uint32_t p3 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(vs[buf][k3_v][col_b]), s3[g2]);
                    const uint32_t ev0 = __byte_perm(p0, p1, 0x5410), ev1 = __byte_perm(p2, p3, 0x5410);
                    const uint32_t od0 = __byte_perm(p0, p1, 0x7632), od1 = __byte_perm(p2, p3, 0x7632);
                    thor_kv4::mma_top8(o_ev[g4], a_top8, ev0, ev1);
                    thor_kv4::mma_top8(o_od[g4], a_top8, od0, od1);
                }
            }
        }
        __syncthreads();
    }

    if (g < G) {
        const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + g;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const float4 v = make_float4(o_ev[g4][0], o_od[g4][0], o_ev[g4][1], o_od[g4][1]);
            *reinterpret_cast<float4*>(PO + base * HD + warp * 64 + g4 * 16 + 4 * t) = v;
        }
        if (warp == 0 && t == 0) {
            PM[base] = m;
            PL[base] = l;
        }
    }
}

// Dynamic SMEM layout for Union-KV Batched M=2..16 (R_GRP = 4 rows/CTA -> 73,088 B = 71.4 KiB -> 3 CTAs/SM on Thor).
struct UnionSmem {
    __nv_bfloat16 qs[4][8][thor_kv4::HD + 8];            // 16,896 B
    float os[4][8][thor_kv4::HD + 4];                    // 33,280 B
    unsigned char ks[2][thor_kv4::TK][thor_kv4::KV4_B];  //  9,216 B
    unsigned char vs[2][thor_kv4::TK][thor_kv4::KV4_B];  //  9,216 B
    __nv_bfloat16 ps[4][8][thor_kv4::TK + 8];            //  2,560 B
    float red_m[4][4][8];                                //    512 B
    float red_l[4][4][8];                                //    512 B
    long long key_at[2][thor_kv4::TK];                   //    512 B
    int tok_ids[2][thor_kv4::TK];                        //    256 B
    uint16_t tok_mask[2][thor_kv4::TK];                  //    128 B
};
static_assert(sizeof(UnionSmem) == 73088, "UnionSmem layout must stay 16B-aligned and <= 73088 B (3 CTAs/SM)");

// Kernel A2b: Union-KV Batched M=2..16 NVFP4 Attention (reads each unioned KV token ONCE per row-group, L2-shared across row-groups).
// Grid: (cdiv(M, 4), HK, NCH), Block: 128, Dynamic SMEM: sizeof(UnionSmem) = 73,088 B.
template <bool PAGED>
__device__ __forceinline__ void kv4_union_chunks_body(
    const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
    const int* __restrict__ U_BLKS, const uint16_t* __restrict__ U_BMASK, const int* __restrict__ U_TAIL_TOK,
    const uint16_t* __restrict__ U_TAIL_MASK, const int* __restrict__ U_META, float* __restrict__ PO,
    float* __restrict__ PM, float* __restrict__ PL, int M, int H, int HK, int G, int NCH, float SCALE,
    thor_kv4::Pg pg = {}) {
    constexpr int TK = thor_kv4::TK;
    constexpr int HD = thor_kv4::HD;
    constexpr int KV4_B = thor_kv4::KV4_B;
    constexpr int KV4_CHUNKS16 = thor_kv4::KV4_CHUNKS16;

    extern __shared__ uint4 smem_raw[];
    UnionSmem& sm = *reinterpret_cast<UnionSmem*>(smem_raw);

    const int rg = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int c = static_cast<int>(blockIdx.z);
    const int r0_grp = rg * 4;
    if (r0_grp >= M) return;
    const int r_cnt = min(4, M - r0_grp);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;

    const int n_ublks = __ldg(U_META + 0);
    const int n_utail = __ldg(U_META + 1);
    const int n_blk_tok = n_ublks * 4;
    const int n_utok = n_blk_tok + n_utail;
    const int ch_tok = (n_utok + NCH - 1) / NCH;
    const int start = c * ch_tok;
    const int end_k = (c + 1 == NCH) ? n_utok : min(n_utok, start + ch_tok);

    if (start >= end_k) {
        if (warp == 0 && t == 0 && g < G) {
            for (int rl = 0; rl < r_cnt; ++rl) {
                const long long base = (static_cast<long long>(r0_grp + rl) * NCH + c) * H + hk * G + g;
                PM[base] = -INFINITY;
                PL[base] = 0.0f;
            }
        }
        return;
    }

    for (int e = tid; e < r_cnt * 8 * ((HD + 4) / 4); e += 128) {
        reinterpret_cast<float4*>(sm.os)[e] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    for (int e = tid; e < r_cnt * 8 * (HD / 8); e += 128) {
        const int v = e & 31;
        const int tmp = e >> 5;
        const int i = tmp & 7;
        const int rl = tmp >> 3;
        qmm_frag::cp16z(&sm.qs[rl][i][8 * v],
                        Q + (static_cast<long long>(r0_grp + rl) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }

    const uint16_t grp_mask = static_cast<uint16_t>(((1u << r_cnt) - 1u) << r0_grp);
    const bool use_evict = (gridDim.x == 1);
    const uint64_t ev_pol = use_evict ? l2_evict_first_policy() : 0ULL;

    auto load_tile = [&](int t0, int buf) {
        if (tid < TK) {
            const int ui = start + t0 + tid;
            int key = -1;
            uint16_t rmask = 0;
            if (ui < end_k) {
                if (ui < n_blk_tok) {
                    const int bi = ui >> 2;
                    rmask = __ldg(U_BMASK + bi);
                    if (rmask & grp_mask) key = (__ldg(U_BLKS + bi) << 2) | (ui & 3);
                } else {
                    const int ti = ui - n_blk_tok;
                    rmask = __ldg(U_TAIL_MASK + ti);
                    if (rmask & grp_mask) key = __ldg(U_TAIL_TOK + ti);
                }
            }
            sm.tok_ids[buf][tid] = key;
            sm.tok_mask[buf][tid] = (key >= 0) ? rmask : 0;
            if constexpr (PAGED) {
                sm.key_at[buf][tid] = thor_kv4::page_byte_kv4(pg, max(key, 0), HK) + static_cast<long long>(hk) * KV4_B;
            }
        }
        __syncthreads();
        for (int e = tid; e < TK * KV4_CHUNKS16; e += 128) {
            const int k = e / KV4_CHUNKS16, ch16 = (e - k * KV4_CHUNKS16) * 16;
            const int key = sm.tok_ids[buf][k];
            const long long off = PAGED ? sm.key_at[buf][k]
                                        : (static_cast<long long>(max(key, 0)) * HK + hk) * KV4_B;
            if (use_evict) {
                cp16z_evict_first(&sm.ks[buf][k][ch16], KC + off + ch16, key >= 0, ev_pol);
                cp16z_evict_first(&sm.vs[buf][k][ch16], VC + off + ch16, key >= 0, ev_pol);
            } else {
                qmm_frag::cp16z(&sm.ks[buf][k][ch16], KC + off + ch16, key >= 0);
                qmm_frag::cp16z(&sm.vs[buf][k][ch16], VC + off + ch16, key >= 0);
            }
        }
        qmm_frag::commit();
    };

    float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int tiles = end_k - start;
    load_tile(0, 0);

    for (int t0 = 0, it = 0; t0 < tiles; t0 += TK, ++it) {
        const int buf = it & 1;
        const bool ahead = t0 + TK < tiles;
        if (ahead) load_tile(t0 + TK, buf ^ 1);
        if (ahead) qmm_frag::wait<1>();
        else qmm_frag::wait<0>();
        __syncthreads();

        float s[4][2] = {};
        const unsigned char* kr = sm.ks[buf][warp * 8 + g];
#pragma unroll 1
        for (int q4 = 0; q4 < 4; ++q4) {
            uint32_t sdup[4];
            thor_kv4::e4m3_quad_dup_bf16x2(*reinterpret_cast<const uint32_t*>(kr + 128 + q4 * 4), sdup);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int kstep = q4 * 4 + j;
                const uint32_t c0 = kr[8 * kstep + t];
                const uint32_t c1 = kr[8 * kstep + 4 + t];
                const uint32_t b0 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(c0), sdup[j]);
                const uint32_t b1 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(c1), sdup[j]);
                const int q_col = kstep * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    if (rl < r_cnt) {
                        uint32_t a02[2];
                        qmm_frag::ldmatrix2(a02, &sm.qs[rl][lane & 7][q_col]);
                        thor_kv4::mma_top8(s[rl], a02, b0, b1);
                    }
                }
            }
        }

        const uint16_t km0 = sm.tok_mask[buf][warp * 8 + 2 * t];
        const uint16_t km1 = sm.tok_mask[buf][warp * 8 + 2 * t + 1];
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            if (rl < r_cnt) {
                const uint16_t rbit = static_cast<uint16_t>(1u << (r0_grp + rl));
                s[rl][0] = (km0 & rbit) ? __fmul_rn(s[rl][0], SCALE) : -INFINITY;
                s[rl][1] = (km1 & rbit) ? __fmul_rn(s[rl][1], SCALE) : -INFINITY;
                float tm_w = fmaxf(s[rl][0], s[rl][1]);
                tm_w = fmaxf(tm_w, __shfl_xor_sync(0xffffffffu, tm_w, 1));
                tm_w = fmaxf(tm_w, __shfl_xor_sync(0xffffffffu, tm_w, 2));
                if (t == 0) sm.red_m[rl][warp][g] = tm_w;
            }
        }
        __syncthreads();

        float alpha[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t active_mask = 0u;
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            if (rl < r_cnt) {
                const float tm = fmaxf(fmaxf(sm.red_m[rl][0][g], sm.red_m[rl][1][g]),
                                       fmaxf(sm.red_m[rl][2][g], sm.red_m[rl][3][g]));
                const bool act = (tm != -INFINITY);
                if (act) active_mask |= (1u << rl);
                const float next_m = act ? fmaxf(m[rl], tm) : m[rl];
                alpha[rl] = act ? (m[rl] == -INFINITY ? 0.0f : tf_glue::tf_exp(__fsub_rn(m[rl], next_m))) : 1.0f;
                const float p0 = (s[rl][0] == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[rl][0], next_m));
                const float p1 = (s[rl][1] == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(s[rl][1], next_m));
                float rl_sum = __fadd_rn(p0, p1);
                sm.ps[rl][g][warp * 8 + 2 * t] = __float2bfloat16_rn(p0);
                sm.ps[rl][g][warp * 8 + 2 * t + 1] = __float2bfloat16_rn(p1);
                rl_sum = __fadd_rn(rl_sum, __shfl_xor_sync(0xffffffffu, rl_sum, 1));
                rl_sum = __fadd_rn(rl_sum, __shfl_xor_sync(0xffffffffu, rl_sum, 2));
                if (t == 0) sm.red_l[rl][warp][g] = rl_sum;
                m[rl] = next_m;
            }
        }
        __syncthreads();

        const uint32_t warp_active = __reduce_or_sync(0xffffffffu, active_mask);
#pragma unroll
        for (int rl = 0; rl < 4; ++rl) {
            if (rl < r_cnt && ((active_mask >> rl) & 1u)) {
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(sm.red_l[rl][0][g], sm.red_l[rl][1][g]),
                                                      sm.red_l[rl][2][g]),
                                            sm.red_l[rl][3][g]);
                l[rl] = __fmaf_rn(l[rl], alpha[rl], sum);
            }
        }

        if (warp_active != 0u) {
#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                float o_ev[4][2];
                float o_od[4][2];
                const int d_off = warp * 64 + g4 * 16 + 4 * t;
#pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    if ((warp_active >> rl) & 1u) {
                        const float4 cur = *reinterpret_cast<const float4*>(&sm.os[rl][g][d_off]);
                        const float a = alpha[rl];
                        o_ev[rl][0] = __fmul_rn(cur.x, a);
                        o_od[rl][0] = __fmul_rn(cur.y, a);
                        o_ev[rl][1] = __fmul_rn(cur.z, a);
                        o_od[rl][1] = __fmul_rn(cur.w, a);
                    }
                }
#pragma unroll
                for (int kk = 0; kk < TK / 16; ++kk) {
                    const int k0_v = kk * 16 + 2 * t;
                    const int k1_v = k0_v + 1;
                    const int k2_v = k0_v + 8;
                    const int k3_v = k0_v + 9;
                    const int sc_idx = 128 + warp * 4 + g4;
                    const uint32_t s0 = thor_kv4::e4m3_dup_bf16x2(sm.vs[buf][k0_v][sc_idx]);
                    const uint32_t s1 = thor_kv4::e4m3_dup_bf16x2(sm.vs[buf][k1_v][sc_idx]);
                    const uint32_t s2 = thor_kv4::e4m3_dup_bf16x2(sm.vs[buf][k2_v][sc_idx]);
                    const uint32_t s3 = thor_kv4::e4m3_dup_bf16x2(sm.vs[buf][k3_v][sc_idx]);
                    const int col_b = (warp * 4 + g4) * 8 + g;
                    const uint32_t p0 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(sm.vs[buf][k0_v][col_b]), s0);
                    const uint32_t p1 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(sm.vs[buf][k1_v][col_b]), s1);
                    const uint32_t p2 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(sm.vs[buf][k2_v][col_b]), s2);
                    const uint32_t p3 = thor_kv4::mul_bf16x2(thor_kv4::unpack_e2m1x2_bf16x2(sm.vs[buf][k3_v][col_b]), s3);
                    const uint32_t ev0 = __byte_perm(p0, p1, 0x5410), ev1 = __byte_perm(p2, p3, 0x5410);
                    const uint32_t od0 = __byte_perm(p0, p1, 0x7632), od1 = __byte_perm(p2, p3, 0x7632);
                    const int p_col = kk * 16 + ((lane >> 3) & 1) * 8;
#pragma unroll
                    for (int rl = 0; rl < 4; ++rl) {
                        if ((warp_active >> rl) & 1u) {
                            uint32_t a_top8[2];
                            qmm_frag::ldmatrix2(a_top8, &sm.ps[rl][lane & 7][p_col]);
                            thor_kv4::mma_top8(o_ev[rl], a_top8, ev0, ev1);
                            thor_kv4::mma_top8(o_od[rl], a_top8, od0, od1);
                        }
                    }
                }
#pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    if ((warp_active >> rl) & 1u) {
                        *reinterpret_cast<float4*>(&sm.os[rl][g][d_off]) =
                            make_float4(o_ev[rl][0], o_od[rl][0], o_ev[rl][1], o_od[rl][1]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (g < G) {
        for (int rl = 0; rl < r_cnt; ++rl) {
            const long long base = (static_cast<long long>(r0_grp + rl) * NCH + c) * H + hk * G + g;
#pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const int d_off = warp * 64 + g4 * 16 + 4 * t;
                *reinterpret_cast<float4*>(PO + base * HD + d_off) =
                    *reinterpret_cast<const float4*>(&sm.os[rl][g][d_off]);
            }
            if (warp == 0 && t == 0) {
                PM[base] = m[rl];
                PL[base] = l[rl];
            }
        }
    }
}

}  // namespace thor_kv4_v24

extern "C" __global__ void __launch_bounds__(128, 4)
    tf_thor_v24_kv4_chunks_g8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                              const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                              float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                              const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                              int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    thor_kv4_v24::kv4_chunks_g8_body<false>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,
                                            QSA);
}

extern "C" __global__ void __launch_bounds__(128, 4)
    tf_thor_v24_kv4_chunks_g8_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                    const unsigned char* __restrict__ VC, const int* __restrict__ POS0,
                                    float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                    const int* __restrict__ IDS, const int* __restrict__ NKR,
                                    const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE,
                                    int IDW, int QSA, thor_kv4::Pg pg) {
    thor_kv4_v24::kv4_chunks_g8_body<true>(Q, KC, VC, POS0, PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW,
                                           QSA, pg);
}

extern "C" __global__ void __launch_bounds__(512, 1)
    tf_thor_v24_qsa_union_build(const int* __restrict__ IDS, const int* __restrict__ POS0, int* __restrict__ U_BLKS,
                                uint16_t* __restrict__ U_BMASK, int* __restrict__ U_TAIL_TOK,
                                uint16_t* __restrict__ U_TAIL_MASK, int* __restrict__ U_META, int M, int IDW, int TOP,
                                int RATIO) {
    extern __shared__ uint32_t bmask_w[];
    __shared__ int s_cnt;
    __shared__ uint16_t s_tmask[32];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int p0 = __ldg(POS0);
    const int max_blk = min((p0 + M) / RATIO, 32768);
    const int n_words = (max_blk + 1) >> 1;

    for (int i = tid; i < n_words; i += 512) bmask_w[i] = 0u;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    const int total = M * TOP;
    for (int idx = tid; idx < total; idx += 512) {
        const int r = idx / TOP;
        const int p = idx - r * TOP;
        const int b = __ldg(IDS + static_cast<long long>(r) * IDW + p * RATIO) / RATIO;
        if (b >= 0 && b < max_blk) {
            const uint32_t bit = 1u << (r + ((b & 1) << 4));
            atomicOr(&bmask_w[b >> 1], bit);
        }
    }
    __syncthreads();

    for (int wbase = warp * 32; wbase < n_words; wbase += 16 * 32) {
        const int wi = wbase + lane;
        const uint32_t v = (wi < n_words) ? bmask_w[wi] : 0u;
        const uint16_t m0 = static_cast<uint16_t>(v & 0xFFFFu);
        const uint16_t m1 = static_cast<uint16_t>(v >> 16);
        const unsigned bm0 = __ballot_sync(0xffffffffu, m0 != 0);
        const unsigned bm1 = __ballot_sync(0xffffffffu, m1 != 0);
        const int c0 = __popc(bm0);
        const int c1 = __popc(bm1);
        int base = 0;
        if (lane == 0 && (c0 + c1) > 0) base = atomicAdd(&s_cnt, c0 + c1);
        base = __shfl_sync(0xffffffffu, base, 0);
        if (m0 != 0) {
            const int off = base + __popc(bm0 & ((1u << lane) - 1u));
            U_BLKS[off] = wi * 2;
            U_BMASK[off] = m0;
        }
        if (m1 != 0) {
            const int off = base + c0 + __popc(bm1 & ((1u << lane) - 1u));
            U_BLKS[off] = wi * 2 + 1;
            U_BMASK[off] = m1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int t_min = ((p0 + 1) / RATIO) * RATIO;
        const int t_max = p0 + M;
        const int t_span = min(t_max - t_min, 32);
        for (int j = 0; j < t_span; ++j) s_tmask[j] = 0;
        for (int r = 0; r < M; ++r) {
            const int n_tok = p0 + r + 1;
            const int t0 = (n_tok / RATIO) * RATIO;
            for (int tk = t0; tk < n_tok; ++tk) {
                const int j = tk - t_min;
                if (j >= 0 && j < t_span) s_tmask[j] |= static_cast<uint16_t>(1u << r);
            }
        }
        int nt = 0;
        for (int j = 0; j < t_span; ++j) {
            if (s_tmask[j] != 0) {
                U_TAIL_TOK[nt] = t_min + j;
                U_TAIL_MASK[nt] = s_tmask[j];
                ++nt;
            }
        }
        U_META[0] = s_cnt;
        U_META[1] = nt;
    }
}

extern "C" __global__ void __launch_bounds__(128, 3)
    tf_thor_v24_kv4_union_chunks(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                 const unsigned char* __restrict__ VC, const int* __restrict__ U_BLKS,
                                 const uint16_t* __restrict__ U_BMASK, const int* __restrict__ U_TAIL_TOK,
                                 const uint16_t* __restrict__ U_TAIL_MASK, const int* __restrict__ U_META,
                                 float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                 int M, int H, int HK, int G, int NCH, float SCALE) {
    thor_kv4_v24::kv4_union_chunks_body<false>(Q, KC, VC, U_BLKS, U_BMASK, U_TAIL_TOK, U_TAIL_MASK, U_META, PO, PM, PL,
                                               M, H, HK, G, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(128, 3)
    tf_thor_v24_kv4_union_chunks_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                       const unsigned char* __restrict__ VC, const int* __restrict__ U_BLKS,
                                       const uint16_t* __restrict__ U_BMASK, const int* __restrict__ U_TAIL_TOK,
                                       const uint16_t* __restrict__ U_TAIL_MASK, const int* __restrict__ U_META,
                                       float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
                                       int M, int H, int HK, int G, int NCH, float SCALE, thor_kv4::Pg pg) {
    thor_kv4_v24::kv4_union_chunks_body<true>(Q, KC, VC, U_BLKS, U_BMASK, U_TAIL_TOK, U_TAIL_MASK, U_META, PO, PM, PL,
                                              M, H, HK, G, NCH, SCALE, pg);
}

extern "C" __global__ void __launch_bounds__(64, 4)
    tf_thor_v24_attn_merge(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                           const int* __restrict__ POS0, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                           const int* __restrict__ SPR, int H, int CH, int NCH, int QSA, int FIXED_CHUNKS) {
    const int r = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int d0 = static_cast<int>(threadIdx.x) * 4;
    int chunks = NCH;
    if (FIXED_CHUNKS == 0) {
        int n = __ldg(POS0) + r + 1;
        if (QSA && __ldg(SPR + r) != 0) n = __ldg(NKR + r);
        chunks = min(NCH, (n + CH - 1) / CH);
    }
    float m = -INFINITY, ll = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
        const float cl = __ldg(PL + base);
        if (cl > 0.0f) {
            const float cm = __ldg(PM + base);
            const float4 co = __ldg(reinterpret_cast<const float4*>(PO + base * thor_kv4::HD + d0));
            const float next = fmaxf(m, cm);
            const float a = (m == -INFINITY) ? 0.0f : tf_glue::tf_exp(__fsub_rn(m, next));
            const float b = tf_glue::tf_exp(__fsub_rn(cm, next));
            o0 = __fmaf_rn(co.x, b, __fmul_rn(o0, a));
            o1 = __fmaf_rn(co.y, b, __fmul_rn(o1, a));
            o2 = __fmaf_rn(co.z, b, __fmul_rn(o2, a));
            o3 = __fmaf_rn(co.w, b, __fmul_rn(o3, a));
            ll = __fmaf_rn(cl, b, __fmul_rn(ll, a));
            m = next;
        }
    }
    const uint32_t p01 = thor_kv4::pack_bf2(__fdiv_rn(o0, ll), __fdiv_rn(o1, ll));
    const uint32_t p23 = thor_kv4::pack_bf2(__fdiv_rn(o2, ll), __fdiv_rn(o3, ll));
    *reinterpret_cast<uint2*>(OUT + (static_cast<long long>(r) * H + head) * thor_kv4::HD + d0) = make_uint2(p01, p23);
}
