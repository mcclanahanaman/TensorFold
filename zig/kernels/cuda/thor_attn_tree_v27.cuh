// SPDX-License-Identifier: Apache-2.0
// V27 Track B2: Bit-Exact M <= 24 10L DSA Attention Tree Prep, QSA Build, and KV Compaction.
#pragma once
#include "thor_gdn_tree_v27.cuh"

namespace thor_gdn_tree24 {

template <bool PAGED>
__device__ __forceinline__ void attn_tree24_prep_kv4_body(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const TreeAttnPlan24& plan, const thor_kv4::Pg& pg
) {
    using namespace thor_kv4;
    __shared__ float xs[4][256], rc[4][32], rs[4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= plan.rows) return;
    const int head = blockIdx.y;
    const int rope_pos = plan.base_pos + static_cast<int>(plan.depths[r]);
    const int store_pos = plan.base_pos + r;
    const long long row = static_cast<long long>(r) * PW;

    if (head >= NQ + NKV + NI) {
        const long long at = PAGED ? page_row_bf16(pg, store_pos, pg.ptok, IHD) : static_cast<long long>(store_pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) st_cs_v4(IKC + at + d0, *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0));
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
    const bool fast_rope = (HALF == 32 && width >= 64);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16), b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a; x[2 * j + 1] = b; ss[2 * j] = __fmul_rn(a, a); ss[2 * j + 1] = __fmul_rn(b, b);
            if (!fast_rope) { xs[warp][d0 + 2 * j] = a; xs[warp][d0 + 2 * j + 1] = b; }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    if (HALF <= 32 && lane < HALF) {
        const double ang = static_cast<double>(__fmul_rn(static_cast<float>(rope_pos), __ldg(INV + lane)));
        const double q = rint(ang * 0.15915494309189533577);
        const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
        float sv, cv;
        __sincosf(rem, &sv, &cv);
        rc[warp][lane] = cv; rs[warp][lane] = sv;
    }
    __syncwarp();
    if (!live) return;

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
    const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float out_f[8];
    if (fast_rope) {
        float xn_v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn_v[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
        if (lane < 8) {
            const int base_i = (lane & 3) * 8;
            const bool lo_half = lane < 4;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xpn = __shfl_xor_sync(0x000000ffu, xn_v[e], 4);
                const float cv = rc[warp][base_i + e], sv = rs[warp][base_i + e];
                out_f[e] = lo_half ? __fsub_rn(__fmul_rn(xn_v[e], cv), __fmul_rn(xpn, sv))
                                   : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn_v[e], cv));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) out_f[e] = xn_v[e];
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            if (d < 2 * HALF) {
                const int p = partner(d, HALF);
                const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
                const int idx = d < HALF ? d : d - HALF;
                out_f[e] = HALF <= 32
                               ? (d < HALF ? __fsub_rn(__fmul_rn(xn, rc[warp][idx]), __fmul_rn(xpn, rs[warp][idx]))
                                           : __fadd_rn(__fmul_rn(xpn, rs[warp][idx]), __fmul_rn(xn, rc[warp][idx])))
                               : rope(xn, xpn, d, HALF, rope_pos, INV);
            } else out_f[e] = xn;
        }
    }
    if (head < NQ) {
        st_cs_v4(Q + (static_cast<long long>(r) * NQ + head) * HD + d0,
                 make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                            pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7])));
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = PAGED ? page_byte_kv4(pg, store_pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(store_pos) * NKV + hk) * KV4_B;
        uint32_t qw_k, qw_v; uint8_t sf8_k, sf8_v;
        quant_store_warp_ret(KC + off, out_f, lane, qw_k, sf8_k);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) { vf[2 * j] = __uint_as_float(vw[j] << 16); vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u); }
        quant_store_warp_ret(VC + off, vf, lane, qw_v, sf8_v);
    } else {
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + (head - NQ - NKV)) * IHD + d0,
                 make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                            pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7])));
    }
}

template <bool PAGED>
__device__ __forceinline__ void attn_tree24_qsa_build_body(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W, const float* __restrict__ INV,
    float* __restrict__ SC, int* __restrict__ IDS, int* __restrict__ NKR, int* __restrict__ SPR,
    float eps, int nb, int idw, int top, int ratio, int hi, int di, int half,
    const TreeAttnPlan24& plan, const thor_kv4::Pg& pg
) {
    using namespace thor_gdn_tree;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= plan.rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int base_pos = plan.base_pos, depth = static_cast<int>(plan.depths[r]);
    const int end = base_pos + depth + 1, complete = end / ratio;
    int* const out = IDS + static_cast<long long>(r) * idw;
    auto phys = [&](int logical_k) -> int {
        return (logical_k < base_pos) ? logical_k : (base_pos + static_cast<int>(plan.anc_path[r][logical_k - base_pos]));
    };
    if (complete <= top) {
        for (int k = tid; k < end; k += static_cast<int>(blockDim.x)) out[k] = phys(k);
        if (tid == 0) { NKR[r] = end; SPR[r] = 1; }
        return;
    }
    __shared__ float pool_xs[128], pool_scratch[32];
    __shared__ __nv_bfloat16 bpool[128];
    __shared__ int hist[256], warp_sums[32], need_s;
    __shared__ uint32_t cut_s;

    const int b_start = base_pos / ratio;
    const float scale = __fsqrt_rn(static_cast<float>(di));
    for (int b = b_start; b < complete; ++b) {
        float x = 0.0f;
        if (tid < di) {
            const int pk0 = phys(ratio * b);
            const long long at0 = PAGED ? thor_kv4::page_row_bf16(pg, pk0, pg.ptok, di) : static_cast<long long>(pk0) * di;
            float acc = tf_glue::bf(IKC[at0 + tid]);
            for (int k = 1; k < ratio; ++k) {
                const int pk = phys(ratio * b + k);
                const long long atk = PAGED ? thor_kv4::page_row_bf16(pg, pk, pg.ptok, di) : static_cast<long long>(pk) * di;
                acc = __fadd_rn(acc, tf_glue::bf(IKC[atk + tid]));
            }
            x = tf_glue::rbf(__fdiv_rn(acc, static_cast<float>(ratio)));
            pool_xs[tid] = x;
        }
        if (tid < 128) {
            const float sq = tf_common::warp_sum(__fmul_rn(x, x));
            if ((tid & 31) == 0) pool_scratch[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < di) {
            const float tot = __fadd_rn(__fadd_rn(__fadd_rn(pool_scratch[0], pool_scratch[1]), pool_scratch[2]), pool_scratch[3]);
            const float rinv = thor_kv4::inv_rms(tot, di, eps);
            const int p = thor_kv4::partner(tid, half);
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), IK_W[tid]));
            const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(pool_xs[p], rinv), IK_W[p]));
            float rv = xn;
            if (tid < 2 * half) {
                const int i = tid < half ? tid : tid - half;
                float sv, cv;
                sincosf(__fmul_rn(static_cast<float>(ratio * b), INV[i]), &sv, &cv);
                rv = tid < half ? __fsub_rn(__fmul_rn(xn, cv), __fmul_rn(xpn, sv))
                                : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn, cv));
            }
            bpool[tid] = __float2bfloat16_rn(rv);
        }
        __syncthreads();
        if (tid < 32) {
            float total = 0.0f;
            for (int h = 0; h < hi; ++h) {
                const __nv_bfloat16* qrow = IQ + (static_cast<long long>(r) * hi + h) * di;
                float part = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) part = __fmaf_rn(tf_glue::bf(bpool[4 * tid + e]), tf_glue::bf(qrow[4 * tid + e]), part);
                total = __fadd_rn(total, fmaxf(tf_common::warp_sum(part), 0.0f));
            }
            if (tid == 0) SC[static_cast<long long>(r) * nb + b] = __fdiv_rn(total, scale);
        }
        __syncthreads();
    }
    const float* const row_sc = SC + static_cast<long long>(r) * nb;
    uint32_t cut = 0; int need = top;
    const int lane = tid & 31;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = tid; i < 256; i += static_cast<int>(blockDim.x)) hist[i] = 0;
        __syncthreads();
        for (int b0 = 0; b0 < complete; b0 += 4 * static_cast<int>(blockDim.x)) {
            float v[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) { const int b = b0 + u * static_cast<int>(blockDim.x) + tid; v[u] = b < complete ? row_sc[b] : 0.0f; }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int b = b0 + u * static_cast<int>(blockDim.x) + tid;
                const uint32_t k = tree_qsa_key(v[u]);
                if (b < complete && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)))) atomicAdd(&hist[(k >> shift) & 0xFF], 1);
            }
        }
        __syncthreads();
        if (tid < 32) tree_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s; need = need_s;
        __syncthreads();
    }
    const int warps = static_cast<int>(blockDim.x) >> 5, warp = tid >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps), w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? tree_qsa_key(row_sc[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, tree_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before)), mine = na + take;
    int place = __shfl_sync(0xffffffffu, tree_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? tree_qsa_key(row_sc[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            for (int j = 0; j < ratio; ++j) out[at * ratio + j] = phys(b * ratio + j);
        }
        place += __popc(ch); eq_seen += __popc(eq);
    }
    if (tid < ratio) { const int tail = ratio * complete + tid; if (tail < end) out[top * ratio + tid] = phys(tail); }
    if (tid == 0) { NKR[r] = top * ratio + end - ratio * complete; SPR[r] = 1; }
}

} // namespace thor_gdn_tree24

extern "C" {

__global__ void __launch_bounds__(128)
tf_thor_attn_tree24_prep_kv4(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree24::TreeAttnPlan24 plan
) { thor_gdn_tree24::attn_tree24_prep_kv4_body<false>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, plan, thor_kv4::Pg{}); }

__global__ void __launch_bounds__(128)
tf_thor_attn_tree24_prep_kv4_paged(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree24::TreeAttnPlan24 plan, thor_kv4::Pg pg
) { thor_gdn_tree24::attn_tree24_prep_kv4_body<true>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, plan, pg); }

__global__ void __launch_bounds__(1024)
tf_thor_attn_tree24_qsa_build(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W, const float* __restrict__ INV, float* __restrict__ SC,
    int* __restrict__ IDS, int* __restrict__ NKR, int* __restrict__ SPR,
    float eps, int nb, int idw, int top, int ratio, int hi, int di, int half, const thor_gdn_tree24::TreeAttnPlan24 plan
) { thor_gdn_tree24::attn_tree24_qsa_build_body<false>(IQ, IKC, IK_W, INV, SC, IDS, NKR, SPR, eps, nb, idw, top, ratio, hi, di, half, plan, thor_kv4::Pg{}); }

__global__ void __launch_bounds__(1024)
tf_thor_attn_tree24_qsa_build_paged(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W, const float* __restrict__ INV, float* __restrict__ SC,
    int* __restrict__ IDS, int* __restrict__ NKR, int* __restrict__ SPR,
    float eps, int nb, int idw, int top, int ratio, int hi, int di, int half, const thor_gdn_tree24::TreeAttnPlan24 plan, thor_kv4::Pg pg
) { thor_gdn_tree24::attn_tree24_qsa_build_body<true>(IQ, IKC, IK_W, INV, SC, IDS, NKR, SPR, eps, nb, idw, top, ratio, hi, di, half, plan, pg); }

__global__ void __launch_bounds__(128)
tf_thor_attn_tree24_compact_kv_10l(const thor_gdn_tree::TreeKvCompactBatch batch, const thor_gdn_tree24::TreePathPlan24 path) {
    using namespace thor_kv4;
    const int ai = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    if (ai >= batch.n_layers || path.kept <= 0) return;
    unsigned char* const kc = batch.l[ai].kc; unsigned char* const vc = batch.l[ai].vc; __nv_bfloat16* const ikc = batch.l[ai].ikc;
    const int* const pg_pt = batch.pg.pt; const long long pg_ps = batch.pg.ps; const unsigned pg_ptok = static_cast<unsigned>(batch.pg.ptok);
    const bool paged = (pg_pt != nullptr), p2 = paged && ((pg_ptok & (pg_ptok - 1u)) == 0u);
    const int pshift = p2 ? (__ffs(static_cast<int>(pg_ptok)) - 1) : 0; const unsigned pmask = pg_ptok - 1u;
    const int nkv = batch.nkv, kv_row_u4 = batch.kv_nvfp4 ? (nkv * KV4_CHUNKS16) : (nkv * (HD / 8));
    const long long kv_stride_b = batch.kv_nvfp4 ? static_cast<long long>(nkv) * KV4_B : static_cast<long long>(nkv) * HD * 2;
    constexpr int IKC_U4 = DI / 8;
    for (int i = 0; i < path.kept; ++i) {
        const int src_rel = thor_gdn_tree24::path_at24(path, i);
        if (src_rel == i) continue;
        const unsigned dst_pos = static_cast<unsigned>(batch.base_pos + i), src_pos = static_cast<unsigned>(batch.base_pos + src_rel);
        long long dst_kv_b, src_kv_b, d_i, s_i;
        if (paged) {
            const unsigned dp = p2 ? (dst_pos >> pshift) : (dst_pos / pg_ptok), doff = p2 ? (dst_pos & pmask) : (dst_pos - dp * pg_ptok);
            const unsigned sp = p2 ? (src_pos >> pshift) : (src_pos / pg_ptok), soff = p2 ? (src_pos & pmask) : (src_pos - sp * pg_ptok);
            const long long dpe = static_cast<long long>(__ldg(pg_pt + dp)) * pg_ps, spe = static_cast<long long>(__ldg(pg_pt + sp)) * pg_ps;
            dst_kv_b = dpe * 2 + static_cast<long long>(doff) * kv_stride_b; src_kv_b = spe * 2 + static_cast<long long>(soff) * kv_stride_b;
            d_i = dpe + static_cast<long long>(doff) * DI; s_i = spe + static_cast<long long>(soff) * DI;
        } else {
            dst_kv_b = static_cast<long long>(dst_pos) * kv_stride_b; src_kv_b = static_cast<long long>(src_pos) * kv_stride_b;
            d_i = static_cast<long long>(dst_pos) * DI; s_i = static_cast<long long>(src_pos) * DI;
        }
        for (int u = tid; u < kv_row_u4; u += 128) {
            reinterpret_cast<uint4*>(kc + dst_kv_b)[u] = reinterpret_cast<const uint4*>(kc + src_kv_b)[u];
            reinterpret_cast<uint4*>(vc + dst_kv_b)[u] = reinterpret_cast<const uint4*>(vc + src_kv_b)[u];
        }
        if (tid < IKC_U4) reinterpret_cast<uint4*>(ikc + d_i)[tid] = reinterpret_cast<const uint4*>(ikc + s_i)[tid];
        __syncthreads();
    }
}

} // extern "C"
