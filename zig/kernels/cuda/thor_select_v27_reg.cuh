// Thor Forge V27 Track A1 (`TF_THOR_V27_QSA_TOP512=1`, default OFF):
// Single-Kernel Register-Cached 256-Thread QSA Top-512 Selector for Jetson AGX Thor (sm_110a).
//
// Attribution: Adapted in part from ALDRISE V8.2 (@robertjala, Apache-2.0:
//   q4_arch_kernels.cuh `idea2_qsa_decode_select512_k` & w12_dec_select.cuh `w12_select_2k`).
//
// First-principles improvements over V21 (`tf_thor_select_v21_top512_*`) & ALDRISE `idea2`:
//   - ZERO `MATCH.ANY` instructions (V21 emitted 384-768 MATCH.ANY & 13K-24K SASS insns).
//   - Compact 256-bin 8-bit SMEM histogram (`1 KiB`) + warp `+0.0f` zero-skip (`zc`).
//   - 3 exact early exits (subnormal-safe `+0.0f` boundary via `z_tot`, `cnt == 1`, `cnt == need`).
//   - Signed FP32 key transform (`key_of_v27`, bit-identical to `fn_qsa_select` / `thor_select`).
//   - 100% CUDA-graph safe across dynamic `pos0` replays (graceful tail stream if `complete > TILE`).
//   - Strict `sm_110a` hygiene: `STACK:0 LOCAL:0`, `0` `LDGSTS`, supports compact (`idw < 0`) & full (`idw > 0`).
#pragma once

#include <stdint.h>

namespace thor_sel_v27 {

constexpr unsigned FULL = 0xffffffffu;
constexpr uint32_t ZERO_KEY = 0x80000000u;

__device__ __forceinline__ uint32_t key_of_v27(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ unsigned excl_scan_256(unsigned x, int lane, int wid, unsigned* s_w) {
    unsigned y = x;
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const unsigned v = __shfl_up_sync(FULL, y, s);
        if (lane >= s) y += v;
    }
    if (lane == 31) s_w[wid] = y;
    __syncthreads();
    unsigned out = y - x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (i < wid) out += s_w[i];
    }
    __syncthreads();
    return out;
}

template <int THREADS>
__device__ __forceinline__ void emit_staged_out(const int32_t* __restrict__ s_out, int* __restrict__ out,
                                                int* __restrict__ nkr, int* __restrict__ spr, int r, int end,
                                                int complete, int top, int ratio, bool compact, int tid) {
    if (compact) {
        if (((reinterpret_cast<uintptr_t>(out) & 15u) == 0u) && ((top & 3) == 0)) {
            const int n4 = top >> 2;
            for (int i = tid; i < n4; i += THREADS) {
                *reinterpret_cast<int4*>(out + 4 * i) = *reinterpret_cast<const int4*>(s_out + 4 * i);
            }
        } else {
            for (int i = tid; i < top; i += THREADS) out[i] = s_out[i];
        }
    } else if (ratio == 4 && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u)) {
        for (int p = tid; p < top; p += THREADS) {
            const int b4 = s_out[p] * 4;
            *reinterpret_cast<int4*>(out + 4 * p) = make_int4(b4, b4 + 1, b4 + 2, b4 + 3);
        }
    } else {
        for (int p = tid; p < top; p += THREADS) {
            const int b = s_out[p];
            for (int k = 0; k < ratio; ++k) out[p * ratio + k] = b * ratio + k;
        }
    }
    const int tail = end - ratio * complete;
    if (compact) {
        if (tail > 0 && tid == 0) out[top] = complete;
    } else {
        if (tid < tail) out[top * ratio + tid] = ratio * complete + tid;
    }
    if (tid == 0) {
        nkr[r] = top * ratio + tail;
        spr[r] = 1;
    }
}

struct LaneMeta64V27 {
    const int* pg_pt;
    long long pg_ps;
    int pg_ptok;
    int shift;
    int pos;
    int rows;
    int row0;
    int _pad;
};
static_assert(sizeof(LaneMeta64V27) == 40, "LaneMeta64V27 must match thor_kv4::LaneMeta64");

template <int KPT>
__device__ __forceinline__ void select_row_v27_reg_end(const float* __restrict__ sc, int end, int* __restrict__ ids,
                                                       int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                       int top, int ratio) {
    constexpr int THREADS = 256;
    constexpr int TILE = THREADS * KPT;
    constexpr int NW_CHUNK = 8 * KPT;
    static_assert(NW_CHUNK <= 256, "KPT must be <= 32");

    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int complete = end / ratio;
    if (complete <= top) {
        if (tid == 0) {
            nkr[r] = end;
            spr[r] = 0;
        }
        return;
    }

    __shared__ unsigned s_hist[256];
    __shared__ unsigned s_gt[256];
    __shared__ unsigned s_eq[256];
    __shared__ unsigned s_w[8];
    __shared__ __align__(16) int32_t s_out[512];
    __shared__ unsigned s_pref, s_need, s_cnt, s_ztot, s_cut_found, s_base, s_skip;

    const float* const row = sc + static_cast<long long>(r) * nb;
    uint32_t small[KPT];
#pragma unroll
    for (int j = 0; j < KPT; ++j) {
        const int g = j * THREADS + tid;
        small[j] = (g < complete) ? key_of_v27(__ldg(row + g)) : 0u;
    }
    if (tid == 0) {
        s_pref = 0u;
        s_need = static_cast<unsigned>(top);
        s_cnt = 0u;
        s_ztot = 0u;
        s_cut_found = 0u;
        s_base = 0u;
        s_skip = 0u;
    }
    __syncthreads();

    uint32_t cut = 0u;
    int need = top;
    bool done_radix = false;
#pragma unroll 1
    for (int pass = 0; pass < 4 && !done_radix; ++pass) {
        const int sh = 24 - pass * 8;
        const uint32_t pref = s_pref;
        const unsigned cur_need = s_need;
        const uint32_t mask = (pass == 0) ? 0u : (0xFFFFFFFFu << (32 - 8 * pass));
        s_hist[tid] = 0u;
        if (pass == 0 && tid == 0) s_ztot = 0u;
        __syncthreads();

        unsigned zc = 0u;
        auto vote = [&](uint32_t x) {
            if (pass == 0) {
                if (x == ZERO_KEY) {
                    ++zc;
                } else {
                    atomicAdd(&s_hist[x >> 24], 1u);
                }
            } else if ((x & mask) == pref) {
                if (x == ZERO_KEY) {
                    ++zc;
                } else {
                    atomicAdd(&s_hist[(x >> sh) & 0xFFu], 1u);
                }
            }
        };
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            if (j * THREADS + tid < complete) vote(small[j]);
        }
        if (complete > TILE) {
            for (int g = TILE + tid; g < complete; g += THREADS) {
                vote(key_of_v27(__ldg(row + g)));
            }
        }
        if (__any_sync(FULL, zc != 0u)) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
            if (lane == 0) {
                const uint32_t zbin = (ZERO_KEY >> sh) & 0xFFu;
                atomicAdd(&s_hist[zbin], zc);
                if (pass == 0) atomicAdd(&s_ztot, zc);
            }
        }
        __syncthreads();

        const unsigned count = s_hist[255 - tid];
        const unsigned prior = excl_scan_256(count, lane, wid, s_w);
        if (prior < cur_need && prior + count >= cur_need) {
            s_pref = pref | (static_cast<uint32_t>(255 - tid) << sh);
            s_need = cur_need - prior;
            s_cnt = count;
        }
        __syncthreads();

        const uint32_t next_pref = s_pref;
        const unsigned next_need = s_need;
        const unsigned next_cnt = s_cnt;
        const uint32_t next_mask = (pass == 3) ? 0xFFFFFFFFu : (0xFFFFFFFFu << sh);

        if (pass == 0 && ((next_pref >> 24) == 0x80u) && (next_cnt == s_ztot)) {
            cut = ZERO_KEY;
            need = static_cast<int>(next_need);
            done_radix = true;
        } else if (pass < 3 && next_cnt == 1u) {
            if (tid == 0) s_cut_found = 0u;
            __syncthreads();
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                if (j * THREADS + tid < complete && (small[j] & next_mask) == next_pref) {
                    s_cut_found = small[j];
                }
            }
            if (complete > TILE) {
                for (int g = TILE + tid; g < complete; g += THREADS) {
                    const uint32_t x = key_of_v27(__ldg(row + g));
                    if ((x & next_mask) == next_pref) s_cut_found = x;
                }
            }
            __syncthreads();
            cut = s_cut_found;
            need = 1;
            done_radix = true;
        } else if (pass < 3 && next_cnt == next_need) {
            if (tid == 0) s_cut_found = 0xFFFFFFFFu;
            __syncthreads();
            uint32_t mn = 0xFFFFFFFFu;
            bool has_m = false;
#pragma unroll
            for (int j = 0; j < KPT; ++j) {
                if (j * THREADS + tid < complete && (small[j] & next_mask) == next_pref) {
                    if (!has_m || small[j] < mn) mn = small[j];
                    has_m = true;
                }
            }
            if (complete > TILE) {
                for (int g = TILE + tid; g < complete; g += THREADS) {
                    const uint32_t x = key_of_v27(__ldg(row + g));
                    if ((x & next_mask) == next_pref) {
                        if (!has_m || x < mn) mn = x;
                        has_m = true;
                    }
                }
            }
            if (__any_sync(FULL, has_m)) {
                const uint32_t wmin = __reduce_min_sync(FULL, has_m ? mn : 0xFFFFFFFFu);
                if (lane == 0) atomicMin(&s_cut_found, wmin);
            }
            __syncthreads();
            cut = s_cut_found;
            need = static_cast<int>(next_cnt);
            done_radix = true;
        } else if (pass == 3) {
            cut = next_pref;
            need = static_cast<int>(next_need);
            done_radix = true;
        }
    }

    const bool compact = idw < 0;
    const bool stage_smem = (top <= 512);
    int* const out = ids + static_cast<long long>(r) * (compact ? -idw : idw);
    unsigned skip = 0u, base = 0u;
    for (int start = 0; start < complete && static_cast<int>(base) < top; start += TILE) {
#pragma unroll
        for (int j = 0; j < KPT; ++j) {
            const int g = start + j * THREADS + tid;
            const bool in_b = (g < complete);
            const uint32_t x = (start == 0) ? small[j] : (in_b ? key_of_v27(__ldg(row + g)) : 0u);
            const unsigned a = __ballot_sync(FULL, in_b && x > cut);
            const unsigned b = __ballot_sync(FULL, in_b && x == cut);
            if (lane == 0) {
                s_gt[j * 8 + wid] = a;
                s_eq[j * 8 + wid] = b;
            }
        }
        __syncthreads();
        unsigned ties = (tid < NW_CHUNK) ? s_eq[tid] : 0u;
        const unsigned nt = __popc(ties);
        const unsigned before = skip + excl_scan_256(nt, lane, wid, s_w);
        unsigned bits = (tid < NW_CHUNK) ? s_gt[tid] : 0u;
        const int rem_eq = need - static_cast<int>(before);
        const int take = (rem_eq > 0) ? min(static_cast<int>(nt), rem_eq) : 0;
        for (int q = 0; q < take; ++q) {
            bits |= (ties & (~ties + 1u));
            ties &= (ties - 1u);
        }
        const unsigned num = __popc(bits);
        const unsigned p0 = base + excl_scan_256(num, lane, wid, s_w);
        if (tid == 255) {
            s_skip = before + nt;
            s_base = p0 + num;
        }
        unsigned p = p0;
        while (bits) {
            const int blk = start + tid * 32 + (__ffs(static_cast<int>(bits)) - 1);
            if (static_cast<int>(p) < top) {
                if (stage_smem) {
                    s_out[p] = blk;
                } else if (compact) {
                    out[p] = blk;
                } else {
                    for (int k = 0; k < ratio; ++k) out[static_cast<int>(p) * ratio + k] = blk * ratio + k;
                }
            }
            ++p;
            bits &= (bits - 1u);
        }
        __syncthreads();
        skip = s_skip;
        base = s_base;
    }

    if (stage_smem) {
        emit_staged_out<THREADS>(s_out, out, nkr, spr, r, end, complete, top, ratio, compact, tid);
    } else {
        const int tail = end - ratio * complete;
        if (compact) {
            if (tail > 0 && tid == 0) out[top] = complete;
        } else {
            if (tid < tail) out[top * ratio + tid] = ratio * complete + tid;
        }
        if (tid == 0) {
            nkr[r] = top * ratio + tail;
            spr[r] = 1;
        }
    }
}

}  // namespace thor_sel_v27

#define TF_THOR_V27_SELECT_REG(K, MIN_B)                                                                               \
    extern "C" __global__ void __launch_bounds__(256, MIN_B)                                                           \
        tf_thor_v27_select_top512_256_##K(const float* __restrict__ sc, const int* __restrict__ pos0,                  \
                                          int* __restrict__ ids, int* __restrict__ nkr, int* __restrict__ spr, int nb, \
                                          int idw, int top, int ratio) {                                               \
        const int end = __ldg(pos0) + static_cast<int>(blockIdx.x) + 1;                                                \
        thor_sel_v27::select_row_v27_reg_end<K>(sc, end, ids, nkr, spr, nb, idw, top, ratio);                          \
    }                                                                                                                  \
    extern "C" __global__ void __launch_bounds__(256, MIN_B)                                                           \
        tf_thor_v27_select_lanes_top512_256_##K(const float* __restrict__ sc,                                          \
                                                const thor_sel_v27::LaneMeta64V27* __restrict__ meta,                  \
                                                const int* __restrict__ rlane, int* __restrict__ ids,                  \
                                                int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,         \
                                                int top, int ratio) {                                                  \
        const int r = static_cast<int>(blockIdx.x);                                                                    \
        const int l = __ldg(rlane + r);                                                                                \
        if (l < 0) return;                                                                                             \
        const int end = __ldg(&meta[l].shift) + r + 1;                                                                 \
        thor_sel_v27::select_row_v27_reg_end<K>(sc, end, ids, nkr, spr, nb, idw, top, ratio);                          \
    }

TF_THOR_V27_SELECT_REG(4, 6)
TF_THOR_V27_SELECT_REG(16, 4)
TF_THOR_V27_SELECT_REG(32, 2)
