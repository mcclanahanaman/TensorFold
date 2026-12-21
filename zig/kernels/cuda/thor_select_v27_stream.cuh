// Thor Forge V27 Track A1 (`TF_THOR_V27_QSA_TOP512=1`, default OFF):
// 2-Pass float4 SMEM-Gather 1024-Thread Long-Context QSA Top-512 Selector (64K..1M+ ctx, sm_110a).
//
// Attribution: Adapted in part from ALDRISE V8.2 (@robertjala, Apache-2.0:
//   w12_dec_select.cuh `w12_finalize_k` ascending tie-break & bitonic sort).
//
// Design:
//   - Pass 0: Single float4-coalesced 11-bit (2048-bin) MSB histogram with warp `+0.0f` zero-skip.
//   - Pass 1 (99.9%+ fast path: `top <= 512 && cand0 <= 2048`): Single float4-coalesced gather of `> d0`
//     into SMEM `s_gt_ids[512]` and `== d0` into SMEM `s_eq_kv[2048]`, followed by 3 SMEM 7-bit radix passes,
//     3-pass ascending 8-bit block-ID tie-break, and 512-element parallel Bitonic Sort -> 2 DRAM reads total
//     (vs 4 passes + 768 MATCH.ANY in V21 and 5 passes in ALDRISE `idea2`).
//   - Exact overflow fallback (`cand0 > 2048 || top > 512`) and exact `+0.0f` early exit (`d0 == 0x400 && cand0 == ztot`).
#pragma once

#include "thor_select_v27_reg.cuh"

namespace thor_sel_v27 {

__device__ __forceinline__ unsigned excl_scan_1024(unsigned x, int lane, int wid, unsigned* s_w) {
    unsigned y = x;
#pragma unroll
    for (int s = 1; s <= 16; s <<= 1) {
        const unsigned v = __shfl_up_sync(FULL, y, s);
        if (lane >= s) y += v;
    }
    if (lane == 31) s_w[wid] = y;
    __syncthreads();
    if (wid == 0) {
        const unsigned wv = s_w[lane];
        unsigned ws = wv;
#pragma unroll
        for (int s = 1; s <= 16; s <<= 1) {
            const unsigned v = __shfl_up_sync(FULL, ws, s);
            if (lane >= s) ws += v;
        }
        s_w[lane] = ws - wv;
    }
    __syncthreads();
    const unsigned out = (y - x) + s_w[wid];
    __syncthreads();
    return out;
}

__device__ __forceinline__ void select_row_v27_stream_end(const float* __restrict__ sc, int end, int* __restrict__ ids,
                                                          int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw,
                                                          int top, int ratio) {
    constexpr int THREADS = 1024;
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

    __shared__ unsigned s_hist[2048];
    __shared__ __align__(16) int32_t s_gt_ids[512];
    __shared__ uint64_t s_eq_kv[2048];
    __shared__ unsigned s_w[32];
    __shared__ unsigned s_d0, s_need1, s_cand0, s_ztot, s_gt_cnt, s_eq_cnt;
    __shared__ unsigned s_pref, s_need, s_wpos, s_base, s_skip;

    const float* const row = sc + static_cast<long long>(r) * nb;
    const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
    const int n4 = aligned16 ? (complete >> 2) : 0;

    s_hist[tid] = 0u;
    s_hist[tid + 1024] = 0u;
    if (tid == 0) {
        s_ztot = 0u;
        s_gt_cnt = 0u;
        s_eq_cnt = 0u;
        s_base = 0u;
        s_skip = 0u;
    }
    __syncthreads();

    unsigned zc = 0u;
    auto vote11 = [&](uint32_t k) {
        if (k == ZERO_KEY) {
            ++zc;
        } else {
            atomicAdd(&s_hist[k >> 21], 1u);
        }
    };
    const float4* const row4 = reinterpret_cast<const float4*>(row);
    for (int i4 = tid; i4 < n4; i4 += THREADS) {
        const float4 v = __ldg(row4 + i4);
        vote11(key_of_v27(v.x));
        vote11(key_of_v27(v.y));
        vote11(key_of_v27(v.z));
        vote11(key_of_v27(v.w));
    }
    for (int g = n4 * 4 + tid; g < complete; g += THREADS) {
        vote11(key_of_v27(__ldg(row + g)));
    }
    if (__any_sync(FULL, zc != 0u)) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) zc += __shfl_xor_sync(FULL, zc, o);
        if (lane == 0) {
            atomicAdd(&s_hist[ZERO_KEY >> 21], zc);
            atomicAdd(&s_ztot, zc);
        }
    }
    __syncthreads();

    const int hi_bin = 2047 - 2 * tid;
    const int lo_bin = 2046 - 2 * tid;
    const unsigned c_hi = s_hist[hi_bin];
    const unsigned c_lo = s_hist[lo_bin];
    const unsigned c_pair = c_hi + c_lo;
    const unsigned prior = excl_scan_1024(c_pair, lane, wid, s_w);
    const unsigned utop = static_cast<unsigned>(top);
    if (prior < utop && prior + c_pair >= utop) {
        if (prior + c_hi >= utop) {
            s_d0 = static_cast<unsigned>(hi_bin);
            s_need1 = utop - prior;
            s_cand0 = c_hi;
        } else {
            s_d0 = static_cast<unsigned>(lo_bin);
            s_need1 = utop - (prior + c_hi);
            s_cand0 = c_lo;
        }
    }
    __syncthreads();

    const uint32_t d0 = s_d0;
    const unsigned need1 = s_need1;
    const unsigned cand0 = s_cand0;
    const bool compact = idw < 0;
    const bool stage_smem = (top <= 512);
    int* const out = ids + static_cast<long long>(r) * (compact ? -idw : idw);

    const bool exact_zero_cut = (d0 == (ZERO_KEY >> 21)) && (cand0 == s_ztot);
    if (!exact_zero_cut && stage_smem && cand0 <= 2048u) {
        const bool take_all_d0 = (cand0 == need1);
        auto push_item = [&](int g, uint32_t k, bool valid) {
            const uint32_t hi = k >> 21;
            const bool is_gt = valid && (hi > d0 || (take_all_d0 && hi == d0));
            const bool is_eq = valid && (!take_all_d0 && hi == d0);
            const unsigned b_gt = __ballot_sync(FULL, is_gt);
            if (b_gt) {
                unsigned wb = 0u;
                if (lane == 0) wb = atomicAdd(&s_gt_cnt, static_cast<unsigned>(__popc(b_gt)));
                wb = __shfl_sync(FULL, wb, 0);
                if (is_gt) {
                    const unsigned pos = wb + static_cast<unsigned>(__popc(b_gt & ((1u << lane) - 1u)));
                    if (pos < 512u) s_gt_ids[pos] = g;
                }
            }
            const unsigned b_eq = __ballot_sync(FULL, is_eq);
            if (b_eq) {
                unsigned wb = 0u;
                if (lane == 0) wb = atomicAdd(&s_eq_cnt, static_cast<unsigned>(__popc(b_eq)));
                wb = __shfl_sync(FULL, wb, 0);
                if (is_eq) {
                    const unsigned pos = wb + static_cast<unsigned>(__popc(b_eq & ((1u << lane) - 1u)));
                    if (pos < 2048u) s_eq_kv[pos] = (static_cast<uint64_t>(k) << 32) | static_cast<uint32_t>(g);
                }
            }
        };
        const int n4_blocks = (n4 + THREADS - 1) / THREADS;
        for (int blk = 0; blk < n4_blocks; ++blk) {
            const int i4 = blk * THREADS + tid;
            const bool v4 = (i4 < n4);
            const float4 v = v4 ? __ldg(row4 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            push_item(i4 * 4 + 0, key_of_v27(v.x), v4);
            push_item(i4 * 4 + 1, key_of_v27(v.y), v4);
            push_item(i4 * 4 + 2, key_of_v27(v.z), v4);
            push_item(i4 * 4 + 3, key_of_v27(v.w), v4);
        }
        const int tail0 = n4 * 4;
        const int tail_blocks = (complete - tail0 + THREADS - 1) / THREADS;
        for (int blk = 0; blk < tail_blocks; ++blk) {
            const int g = tail0 + blk * THREADS + tid;
            const bool ok = (g < complete);
            push_item(g, ok ? key_of_v27(__ldg(row + g)) : 0u, ok);
        }
        __syncthreads();

        if (!take_all_d0) {
            const unsigned eq_cnt = min(2048u, s_eq_cnt);
            if (tid == 0) {
                s_pref = d0 << 21;
                s_need = need1;
                s_wpos = s_gt_cnt;
            }
            __syncthreads();
#pragma unroll 1
            for (int p = 0; p < 3; ++p) {
                const int sh = 14 - 7 * p;
                const uint32_t mask = 0xFFFFFFFFu << (sh + 7);
                const uint32_t pref = s_pref;
                const unsigned cneed = s_need;
                if (tid < 128) s_hist[tid] = 0u;
                __syncthreads();
                for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
                    const uint32_t k = static_cast<uint32_t>(s_eq_kv[i] >> 32);
                    if ((k & mask) == pref) atomicAdd(&s_hist[(k >> sh) & 0x7Fu], 1u);
                }
                __syncthreads();
                const unsigned cnt = (tid < 128) ? s_hist[127 - tid] : 0u;
                const unsigned pr = excl_scan_1024(cnt, lane, wid, s_w);
                if (tid < 128 && pr < cneed && pr + cnt >= cneed) {
                    s_pref = pref | (static_cast<uint32_t>(127 - tid) << sh);
                    s_need = cneed - pr;
                }
                __syncthreads();
            }
            const uint32_t u_thr = s_pref;
            for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
                const uint64_t kv = s_eq_kv[i];
                if (static_cast<uint32_t>(kv >> 32) > u_thr) {
                    const unsigned wp = atomicAdd(&s_wpos, 1u);
                    if (wp < 512u) s_gt_ids[wp] = static_cast<int32_t>(kv & 0xFFFFFFFFu);
                }
            }
            __syncthreads();

            const unsigned eq_need = (s_wpos < utop) ? (utop - s_wpos) : 0u;
            if (eq_need > 0u) {
                if (tid == 0) {
                    s_pref = 0u;
                    s_need = eq_need;
                }
                __syncthreads();
#pragma unroll 1
                for (int p = 0; p < 3; ++p) {
                    const int sh = 16 - 8 * p;
                    const uint32_t mask = (p == 0) ? 0u : (0xFFFFFFFFu << (sh + 8));
                    const uint32_t pref = s_pref;
                    const unsigned cneed = s_need;
                    if (tid < 256) s_hist[tid] = 0u;
                    __syncthreads();
                    for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
                        const uint64_t kv = s_eq_kv[i];
                        if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                            const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                            if ((g & mask) == pref) atomicAdd(&s_hist[(g >> sh) & 0xFFu], 1u);
                        }
                    }
                    __syncthreads();
                    const unsigned cnt = (tid < 256) ? s_hist[tid] : 0u;
                    const unsigned pr = excl_scan_1024(cnt, lane, wid, s_w);
                    if (tid < 256 && pr < cneed && pr + cnt >= cneed) {
                        s_pref = pref | (static_cast<uint32_t>(tid) << sh);
                        s_need = cneed - pr;
                    }
                    __syncthreads();
                }
                const uint32_t g_thr = s_pref;
                for (unsigned i = static_cast<unsigned>(tid); i < eq_cnt; i += THREADS) {
                    const uint64_t kv = s_eq_kv[i];
                    if (static_cast<uint32_t>(kv >> 32) == u_thr) {
                        const uint32_t g = static_cast<uint32_t>(kv & 0xFFFFFFFFu);
                        if (g <= g_thr) {
                            const unsigned wp = atomicAdd(&s_wpos, 1u);
                            if (wp < 512u) s_gt_ids[wp] = static_cast<int32_t>(g);
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (tid < 512 && tid >= top) s_gt_ids[tid] = 0x7FFFFFFF;
        __syncthreads();
        for (int k = 2; k <= 512; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < 512) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const bool asc = ((tid & k) == 0);
                        const int32_t a = s_gt_ids[tid];
                        const int32_t b = s_gt_ids[ixj];
                        if (asc ? (a > b) : (a < b)) {
                            s_gt_ids[tid] = b;
                            s_gt_ids[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
        emit_staged_out<THREADS>(s_gt_ids, out, nkr, spr, r, end, complete, top, ratio, compact, tid);
        return;
    }

    // Exact `+0.0f` early exit OR overflow fallback (`cand0 > 2048 || top > 512`).
    uint32_t cut = ZERO_KEY;
    int need = static_cast<int>(need1);
    if (!exact_zero_cut) {
        if (tid == 0) {
            s_pref = d0 << 21;
            s_need = need1;
        }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < 3; ++p) {
            const int sh = 14 - 7 * p;
            const uint32_t mask = 0xFFFFFFFFu << (sh + 7);
            const uint32_t pref = s_pref;
            const unsigned cneed = s_need;
            if (tid < 128) s_hist[tid] = 0u;
            __syncthreads();
            auto vote7 = [&](uint32_t k) {
                if ((k & mask) == pref) atomicAdd(&s_hist[(k >> sh) & 0x7Fu], 1u);
            };
            for (int i4 = tid; i4 < n4; i4 += THREADS) {
                const float4 v = __ldg(row4 + i4);
                vote7(key_of_v27(v.x));
                vote7(key_of_v27(v.y));
                vote7(key_of_v27(v.z));
                vote7(key_of_v27(v.w));
            }
            for (int g = n4 * 4 + tid; g < complete; g += THREADS) {
                vote7(key_of_v27(__ldg(row + g)));
            }
            __syncthreads();
            const unsigned cnt = (tid < 128) ? s_hist[127 - tid] : 0u;
            const unsigned pr = excl_scan_1024(cnt, lane, wid, s_w);
            if (tid < 128 && pr < cneed && pr + cnt >= cneed) {
                s_pref = pref | (static_cast<uint32_t>(127 - tid) << sh);
                s_need = cneed - pr;
            }
            __syncthreads();
        }
        cut = s_pref;
        need = static_cast<int>(s_need);
    }

    unsigned skip = 0u, base = 0u;
    for (int start = 0; start < complete && static_cast<int>(base) < top; start += THREADS) {
        const int g = start + tid;
        const bool in_b = (g < complete);
        const uint32_t k = in_b ? key_of_v27(__ldg(row + g)) : 0u;
        const unsigned gt_m = __ballot_sync(FULL, in_b && k > cut);
        const unsigned eq_m = __ballot_sync(FULL, in_b && k == cut);
        if (lane == 0) {
            s_hist[wid] = gt_m;
            s_hist[32 + wid] = eq_m;
        }
        __syncthreads();
        if (wid == 0) {
            unsigned ties = s_hist[32 + lane];
            const unsigned nt = __popc(ties);
            unsigned eq_inc = nt;
#pragma unroll
            for (int s = 1; s <= 16; s <<= 1) {
                const unsigned v = __shfl_up_sync(FULL, eq_inc, s);
                if (lane >= s) eq_inc += v;
            }
            const unsigned before = skip + (eq_inc - nt);
            unsigned bits = s_hist[lane];
            const int rem_eq = need - static_cast<int>(before);
            const int take = (rem_eq > 0) ? min(static_cast<int>(nt), rem_eq) : 0;
            for (int q = 0; q < take; ++q) {
                bits |= (ties & (~ties + 1u));
                ties &= (ties - 1u);
            }
            const unsigned num = __popc(bits);
            unsigned p_inc = num;
#pragma unroll
            for (int s = 1; s <= 16; s <<= 1) {
                const unsigned v = __shfl_up_sync(FULL, p_inc, s);
                if (lane >= s) p_inc += v;
            }
            const unsigned p0 = base + (p_inc - num);
            if (lane == 31) {
                s_skip = before + nt;
                s_base = p0 + num;
            }
            unsigned p = p0;
            while (bits) {
                const int blk = start + lane * 32 + (__ffs(static_cast<int>(bits)) - 1);
                if (static_cast<int>(p) < top) {
                    if (stage_smem) {
                        s_gt_ids[p] = blk;
                    } else if (compact) {
                        out[p] = blk;
                    } else {
                        for (int qk = 0; qk < ratio; ++qk) out[static_cast<int>(p) * ratio + qk] = blk * ratio + qk;
                    }
                }
                ++p;
                bits &= (bits - 1u);
            }
        }
        __syncthreads();
        skip = s_skip;
        base = s_base;
    }

    if (stage_smem) {
        emit_staged_out<THREADS>(s_gt_ids, out, nkr, spr, r, end, complete, top, ratio, compact, tid);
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

extern "C" __global__ void __launch_bounds__(1024, 1)
    tf_thor_v27_select_top512_stream(const float* __restrict__ sc, const int* __restrict__ pos0, int* __restrict__ ids,
                                     int* __restrict__ nkr, int* __restrict__ spr, int nb, int idw, int top,
                                     int ratio) {
    const int end = __ldg(pos0) + static_cast<int>(blockIdx.x) + 1;
    thor_sel_v27::select_row_v27_stream_end(sc, end, ids, nkr, spr, nb, idw, top, ratio);
}

extern "C" __global__ void __launch_bounds__(1024, 1)
    tf_thor_v27_select_lanes_top512_stream(const float* __restrict__ sc,
                                           const thor_sel_v27::LaneMeta64V27* __restrict__ meta,
                                           const int* __restrict__ rlane, int* __restrict__ ids, int* __restrict__ nkr,
                                           int* __restrict__ spr, int nb, int idw, int top, int ratio) {
    const int r = static_cast<int>(blockIdx.x);
    const int l = __ldg(rlane + r);
    if (l < 0) return;
    const int end = __ldg(&meta[l].shift) + r + 1;
    thor_sel_v27::select_row_v27_stream_end(sc, end, ids, nkr, spr, nb, idw, top, ratio);
}
