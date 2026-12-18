// Thor (sm_110a) indexer block scores for prompt rows on tcgen05: qsa_tile::scores' values (attention._scores) with the
// dot products on tensor cores.
//
// A sparse row r (more than TOP complete blocks, (P0 + r + 1) / RATIO) scores each complete block b of the pooled index
// keys: SC[r][b] = (relu(q0 . k) + relu(q1 . k) + relu(q2 . k) + relu(q3 . k)) / sqrt(128), q_h = iq[r][h], k =
// pooled[b]. qsa_tile::scores sums every dot product in a fixed tree on CUDA cores; here tcgen05 MMAs make them. A CTA
// takes 64 rows of a call (N = 256: the rows' (row, head) query vectors in iq's order) and a range of `chunk` blocks in
// steps of 128 (M = 128), K = 128 in 8 MMAs of 16, fp32 sums in tensor memory. Warps: 0 loads by TMA (the queries once,
// a step's keys into one of 4 stages; 64-input boxes, 128-byte swizzle; rows and blocks past the maps read as zeros),
// 1 issues the MMAs into one of two accumulators, 2-9 drain: thread = block (a tensor-memory lane), a warp a quarter of
// the lanes and half the rows; each 32-column load = 8 rows x 4 heads: relu, the heads added in order from 0
// (qsa_tile's sum), / sqrt(128) by __fdiv_rn, and each row's 32 consecutive blocks of a warp stored in one 128-byte line.
// One CTA a multiprocessor; the launch gives each CTA about an equal share of a row group's blocks (cuda_thor_scores.zig).
// The products are exact in fp32; the sums are the tensor cores' (not qsa_tile's tree), so the bits differ from
// qsa_tile's: tools/thor/thor_scores_check.py compares both with fp64 on synthetic and real rows.

#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

#include "thor_tc.cuh"

namespace thor_scores {
using namespace thor_tc;
constexpr int DI = 128, HI = 4, RATIO = 4, TOP = 512;
constexpr int ROWS = 64, N = ROWS * HI;               // a CTA's rows; the MMA's N: (row, head) in iq's order
constexpr int BM = 128;                                // blocks a step: the MMA's M
constexpr int Q_HALF = N * 128, K_HALF = BM * 128;     // a 64-input half of each operand (128-byte rows)
constexpr int K_STG = 2 * K_HALF, STAGES = 4;          // a step's keys; their stages
constexpr int S_Q = 0, S_K = 2 * Q_HALF, S_BAR = S_K + STAGES * K_STG;
constexpr int NBAR = 1 + 2 * STAGES + 2 * 2;           // queries; keys full / empty; accumulators full / empty
constexpr int SMEM = S_BAR + NBAR * 8 + 8;             // + the tensor-memory slot
constexpr int EPI = 8, THREADS = 32 * (2 + EPI);       // load, MMA, 8 draining warps
constexpr uint32_t TM_COLS = 2 * N;                    // two accumulators of [128 blocks][256 (row, head)] fp32
constexpr float INV_SQRT_DI = 0x1.6a09e6p-4f;          // 1 / sqrt(128) = 0.08838834764831845f (1-cycle FMUL vs 25-cycle __fdiv_rn)
static_assert(RATIO == 4 && DI == 128 && HI == 4, "the checkpoint's indexer shape (cuda_thor_scores.zig checks it)");
static_assert(Q_HALF % 1024 == 0 && K_HALF % 1024 == 0, "swizzled boxes at 1,024-byte boundaries");
static_assert(SMEM + 1024 <= 227 * 1024, "one CTA a multiprocessor");

template <bool USE_DIV, bool OUT_BF16 = false>
__device__ __forceinline__ void scores_impl(const int* __restrict__ POS0, void* __restrict__ SC_raw, int NB, int rows,
                                            int chunk, const CUtensorMap& tmq, const CUtensorMap& tmk) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * ROWS, pos0 = __ldg(POS0);
  const int last = (pos0 + min(r0 + ROWS, rows)) >> 2;  // the group's last row's complete blocks (RATIO == 4)
  const int b_begin = blockIdx.y * chunk;
  if (last <= TOP || b_begin >= last) return;           // no sparse row, or no complete block in the range
  const int steps = (min(b_begin + chunk, last) - b_begin + BM - 1) / BM;
  const uint32_t base = su32(sm), qf = base + S_BAR, kf = qf + 8, ke = kf + 8 * STAGES, af = ke + 8 * STAGES, ae = af + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);
  if (tid == 0) {
    bar_init(qf, 1);
    for (int i = 0; i < STAGES; ++i) {
      bar_init(kf + 8 * i, 1);
      bar_init(ke + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(af + 8 * i, 1);
      bar_init(ae + 8 * i, 32 * EPI);
    }
    bar_init_fence();
  }
  if (warp == 1) tm_alloc(su32(slot), TM_COLS);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 0) {  // loads: the queries once, then each step's keys when the MMAs have freed its stage
    if (lane == 0) {
      bar_expect(qf, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma2d(base + S_Q + h * Q_HALF, &tmq, 64 * h, r0 * HI, qf);
      for (int s = 0; s < steps; ++s) {
        const int st = s % STAGES;
        bar_wait(ke + 8 * st, ((s / STAGES) & 1) ^ 1);
        bar_expect(kf + 8 * st, K_STG);
        for (int h = 0; h < 2; ++h) tma2d(base + S_K + st * K_STG + h * K_HALF, &tmk, 64 * h, b_begin + s * BM, kf + 8 * st);
      }
    }
  } else if (warp == 1) {  // MMAs: step s into accumulator s & 1 once the drain has emptied it
    bar_wait(qf, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s % STAGES, b = s & 1;
      bar_wait(ae + 8 * b, ((s >> 1) & 1) ^ 1);
      bar_wait(kf + 8 * st, (s / STAGES) & 1);
      tc_after();
      const uint32_t ks = base + S_K + st * K_STG;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k)
        mma_s(tm + b * N, sdesc128(ks + (k >> 2) * K_HALF + (k & 3) * 32),
              sdesc128(base + S_Q + (k >> 2) * Q_HALF + (k & 3) * 32), idesc_bf16(N), k > 0 ? 1u : 0u);
      commit_e(ke + 8 * st);
      commit_e(af + 8 * b);
    }
  } else {  // drain: the warp's lane quarter (warp % 4) = 32 blocks, its half ((warp - 2) / 4) = 32 rows (128 columns)
    const int q = warp & 3, half = (warp - 2) >> 2;
    const float scale = USE_DIV ? __fsqrt_rn(static_cast<float>(DI)) : INV_SQRT_DI;
    for (int s = 0; s < steps; ++s) {
      const int b = s & 1, blk = b_begin + s * BM + 32 * q + lane;
      bar_wait(af + 8 * b, (s >> 1) & 1);
      tc_after();
      const uint32_t tl = tm + b * N + ((uint32_t)(32 * q) << 16) + 128 * half;
      float* out_f32 = OUT_BF16 ? nullptr : (reinterpret_cast<float*>(SC_raw) + static_cast<long long>(r0 + 32 * half) * NB + blk);
      uint16_t* out_bf16 = OUT_BF16 ? (reinterpret_cast<uint16_t*>(SC_raw) + static_cast<long long>(r0 + 32 * half) * NB + blk) : nullptr;
#pragma unroll 1
      for (int c = 0; c < 4; ++c) {
        uint32_t v[32];
        ld32(tl + 32 * c, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl = 8 * c + i, r = r0 + 32 * half + rl;
          const int complete = (pos0 + r + 1) >> 2;
          float total = 0.0f;
#pragma unroll
          for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
          if (r < rows && complete > TOP && blk < complete) {
            const float score = USE_DIV ? __fdiv_rn(total, scale) : __fmul_rn(total, scale);
            if constexpr (OUT_BF16) {
              out_bf16[static_cast<long long>(rl) * NB] = __bfloat16_as_ushort(__float2bfloat16_rn(score));
            } else {
              out_f32[static_cast<long long>(rl) * NB] = score;
            }
          }
        }
      }
      tc_before();
      bar_arrive(ae + 8 * b);
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 1) tm_dealloc(tm, TM_COLS);
#endif
}

}  // namespace thor_scores

// Grid: (64-row groups of the call's `rows`, `chunk`-block ranges of its blocks); thor_scores::THREADS threads;
// thor_scores::SMEM bytes. tmq: iq [rows x 4][128] bf16, boxes of 64 inputs x 256 query vectors; tmk: pooled
// [blocks][128] bf16, boxes of 64 inputs x 128 blocks; both 128-byte swizzle. SC [rows][NB] fp32: only sparse rows'
// complete blocks are written.
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores(const int* __restrict__ POS0, float* __restrict__ SC, int NB, int rows, int chunk,
                   const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<false>(POS0, SC, NB, rows, chunk, tmq, tmk);
}

// Legacy IEEE __fdiv_rn path for instant A/B via TF_THOR_SCORES_DIV=1.
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores_div(const int* __restrict__ POS0, float* __restrict__ SC, int NB, int rows, int chunk,
                       const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<true, false>(POS0, SC, NB, rows, chunk, tmq, tmk);
}

// V15-P3c BF16 packed score writer (2x lower DRAM score traffic paired with tf_thor_select_bf16_*; gated by TF_THOR_V15_SELECT_BF16=1).
extern "C" __global__ void __launch_bounds__(thor_scores::THREADS, 1)
    tf_thor_scores_bf16(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB, int rows, int chunk,
                        const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores::scores_impl<false, true>(POS0, SC, NB, rows, chunk, tmq, tmk);
}

namespace thor_scores_v17 {
using namespace thor_tc;
constexpr int DI = 128, HI = 4, TOP = 512;
constexpr int ROWS = 32, N = ROWS * HI;                 // 32 rows/CTA -> N=128 -> 256 TMEM cols -> 2 CTAs/SM!
constexpr int BM = 128;
constexpr int Q_HALF = N * 128, K_HALF = BM * 128;      // 16 KiB each Q half, 16 KiB each K half
constexpr int K_STG = 2 * K_HALF, STAGES = 2;           // 64 KiB K ring
constexpr int S_Q = 0, S_K = 2 * Q_HALF, S_BAR = S_K + STAGES * K_STG;
constexpr int NBAR = 1 + 2 * STAGES + 2 * 2;            // 9 barriers
constexpr int SMEM = S_BAR + NBAR * 8 + 8;              // 98,384 B (96.08 KiB -> 2*(98384+1024)=198,816 <= 227 KiB!)
constexpr int EPI = 4, THREADS = 32 * (2 + EPI);        // 192T -> 384T/SM at 2 CTAs/SM
constexpr uint32_t TM_COLS = 2 * N;                     // 256 TMEM cols -> 2 CTAs/SM!
constexpr float INV_SQRT_DI = 0x1.6a09e6p-4f;
static_assert(2 * (SMEM + 1024) <= 227 * 1024, "two V17 scores CTAs must fit per SM");
static_assert(2 * TM_COLS <= 512, "two V17 scores CTAs must fit in 512 TMEM cols");

__device__ __forceinline__ uint64_t v17_l2_policy_last() {
  uint64_t pol;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}

__device__ __forceinline__ void st_l2_last_u16(uint16_t* dst, uint16_t v, uint64_t pol) {
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.b16 [%0], %1, %2;\n" ::"l"(dst), "h"(v), "l"(pol) : "memory");
}

__device__ __forceinline__ void scores_bf16_v17_impl(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB,
                                                     int sub_rows, int row_off, int chunk, const CUtensorMap& tmq,
                                                     const CUtensorMap& tmk) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0_loc = blockIdx.x * ROWS, pos0 = __ldg(POS0);
  const int last = (pos0 + row_off + min(r0_loc + ROWS, sub_rows)) >> 2;
  const int b_begin = blockIdx.y * chunk;
  if (last <= TOP || b_begin >= last) return;
  const int steps = (min(b_begin + chunk, last) - b_begin + BM - 1) / BM;
  const uint32_t base = su32(sm), qf = base + S_BAR, kf = qf + 8, ke = kf + 8 * STAGES, af = ke + 8 * STAGES,
                 ae = af + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);
  if (tid == 0) {
    bar_init(qf, 1);
    for (int i = 0; i < STAGES; ++i) {
      bar_init(kf + 8 * i, 1);
      bar_init(ke + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(af + 8 * i, 1);
      bar_init(ae + 8 * i, 32 * EPI);
    }
    bar_init_fence();
  }
  if (warp == 1) tm_alloc(su32(slot), TM_COLS);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 0) {
    if (lane == 0) {
      bar_expect(qf, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma2d(base + S_Q + h * Q_HALF, &tmq, 64 * h, r0_loc * HI, qf);
      for (int s = 0; s < steps; ++s) {
        const int st = s & 1;
        bar_wait(ke + 8 * st, ((s >> 1) & 1) ^ 1);
        bar_expect(kf + 8 * st, K_STG);
        for (int h = 0; h < 2; ++h) tma2d(base + S_K + st * K_STG + h * K_HALF, &tmk, 64 * h, b_begin + s * BM, kf + 8 * st);
      }
    }
  } else if (warp == 1) {
    bar_wait(qf, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s & 1, b = s & 1;
      bar_wait(ae + 8 * b, ((s >> 1) & 1) ^ 1);
      bar_wait(kf + 8 * st, (s >> 1) & 1);
      tc_after();
      const uint32_t ks = base + S_K + st * K_STG;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k)
        mma_s(tm + b * N, sdesc128(ks + (k >> 2) * K_HALF + (k & 3) * 32),
              sdesc128(base + S_Q + (k >> 2) * Q_HALF + (k & 3) * 32), idesc_bf16(N), k > 0 ? 1u : 0u);
      commit_e(ke + 8 * st);
      commit_e(af + 8 * b);
    }
  } else {
    const int q = warp & 3;
    const uint64_t pol_last = v17_l2_policy_last();
    for (int s = 0; s < steps; ++s) {
      const int b = s & 1, blk = b_begin + s * BM + 32 * q + lane;
      bar_wait(af + 8 * b, (s >> 1) & 1);
      tc_after();
      const uint32_t tl = tm + b * N + ((uint32_t)(32 * q) << 16);
      uint16_t* out_bf16 = SC + static_cast<long long>(r0_loc) * NB + blk;
#pragma unroll 1
      for (int c = 0; c < 4; ++c) {
        uint32_t v[32];
        ld32(tl + 32 * c, v);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl = 8 * c + i, r_loc = r0_loc + rl, r_glob = row_off + r_loc;
          const int complete = (pos0 + r_glob + 1) >> 2;
          float total = 0.0f;
#pragma unroll
          for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
          if (r_loc < sub_rows && complete > TOP && blk < complete) {
            const uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(total, INV_SQRT_DI)));
            st_l2_last_u16(out_bf16 + static_cast<long long>(rl) * NB, b16, pol_last);
          }
        }
      }
      tc_before();
      bar_arrive(ae + 8 * b);
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 1) tm_dealloc(tm, TM_COLS);
#endif
}
}  // namespace thor_scores_v17

// V17 2-CTA/SM L2-hot strip BF16 score writer (SMEM=96.08 KiB, TMEM=256 cols, L2::evict_last stores; TF_THOR_V17_DSA_FUSED_TOPK=1).
extern "C" __global__ void __launch_bounds__(thor_scores_v17::THREADS, 2)
    tf_thor_scores_bf16_v17(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB, int sub_rows, int row_off,
                            int chunk, const __grid_constant__ CUtensorMap tmq,
                            const __grid_constant__ CUtensorMap tmk) {
  thor_scores_v17::scores_bf16_v17_impl(POS0, SC, NB, sub_rows, row_off, chunk, tmq, tmk);
}

namespace thor_scores_v17 {
// Tier-3 opt-in (TF_THOR_V17_QSA_BLK16=1, default OFF): 16-query max-pooled block scores (ALDRISE Q4_QSA_BLK16_POOL parity).
// Each CTA processes ROWS=32 queries = 2 groups of 16 queries (`g = 2*blockIdx.x + {0, 1}`), reducing 16x SC writes to
// 2.0 MiB @ 32K (4.0 MiB @ 64K) -> 100% L2-resident and eliminates 2.2x union bloat in downstream DSA!
__device__ __forceinline__ void scores_bf16_blk16_impl(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB,
                                                       int rows, int chunk, const CUtensorMap& tmq,
                                                       const CUtensorMap& tmk) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * ROWS, pos0 = __ldg(POS0);
  // Group 1 (r0 + 16) is the widest complete_first in this 32-row CTA; if even it is <= TOP, both groups are dense!
  const int r_g1 = min(r0 + 16, max(rows - 1, 0));
  const int cf_max = (pos0 + r_g1 + 1) >> 2;
  const int b_begin = blockIdx.y * chunk;
  if (cf_max <= TOP || b_begin >= cf_max) return;
  const int steps = (min(b_begin + chunk, cf_max) - b_begin + BM - 1) / BM;
  const uint32_t base = su32(sm), qf = base + S_BAR, kf = qf + 8, ke = kf + 8 * STAGES, af = ke + 8 * STAGES,
                 ae = af + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);
  if (tid == 0) {
    bar_init(qf, 1);
    for (int i = 0; i < STAGES; ++i) {
      bar_init(kf + 8 * i, 1);
      bar_init(ke + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(af + 8 * i, 1);
      bar_init(ae + 8 * i, 32 * EPI);
    }
    bar_init_fence();
  }
  if (warp == 1) tm_alloc(su32(slot), TM_COLS);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 0) {
    if (lane == 0) {
      bar_expect(qf, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma2d(base + S_Q + h * Q_HALF, &tmq, 64 * h, r0 * HI, qf);
      for (int s = 0; s < steps; ++s) {
        const int st = s & 1;
        bar_wait(ke + 8 * st, ((s >> 1) & 1) ^ 1);
        bar_expect(kf + 8 * st, K_STG);
        for (int h = 0; h < 2; ++h) tma2d(base + S_K + st * K_STG + h * K_HALF, &tmk, 64 * h, b_begin + s * BM, kf + 8 * st);
      }
    }
  } else if (warp == 1) {
    bar_wait(qf, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s & 1, b = s & 1;
      bar_wait(ae + 8 * b, ((s >> 1) & 1) ^ 1);
      bar_wait(kf + 8 * st, (s >> 1) & 1);
      tc_after();
      const uint32_t ks = base + S_K + st * K_STG;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k)
        mma_s(tm + b * N, sdesc128(ks + (k >> 2) * K_HALF + (k & 3) * 32),
              sdesc128(base + S_Q + (k >> 2) * Q_HALF + (k & 3) * 32), idesc_bf16(N), k > 0 ? 1u : 0u);
      commit_e(ke + 8 * st);
      commit_e(af + 8 * b);
    }
  } else {
    const int q = warp & 3;
    const uint64_t pol_last = v17_l2_policy_last();
    const int g_base = blockIdx.x * 2;
    for (int s = 0; s < steps; ++s) {
      const int b = s & 1, blk = b_begin + s * BM + 32 * q + lane;
      bar_wait(af + 8 * b, (s >> 1) & 1);
      tc_after();
      const uint32_t tl = tm + b * N + ((uint32_t)(32 * q) << 16);
#pragma unroll 1
      for (int gl = 0; gl < 2; ++gl) {
        const int gr0 = r0 + 16 * gl;
        const int complete_first = (pos0 + gr0 + 1) >> 2;
        float g_max = 0.0f;
#pragma unroll 1
        for (int c2 = 0; c2 < 2; ++c2) {
          uint32_t v[32];
          ld32(tl + 32 * (2 * gl + c2), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int r = gr0 + 8 * c2 + i;
            if (r < rows) {
              float total = 0.0f;
#pragma unroll
              for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
              g_max = fmaxf(g_max, total);
            }
          }
        }
        if (gr0 < rows && complete_first > TOP && blk < complete_first) {
          const uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g_max, INV_SQRT_DI)));
          st_l2_last_u16(SC + static_cast<long long>(g_base + gl) * NB + blk, b16, pol_last);
        }
      }
      tc_before();
      bar_arrive(ae + 8 * b);
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 1) tm_dealloc(tm, TM_COLS);
#endif
}
}  // namespace thor_scores_v17

// Tier-3 opt-in 16-query max-pooled BF16 score writer (TF_THOR_V17_QSA_BLK16=1, default OFF).
extern "C" __global__ void __launch_bounds__(thor_scores_v17::THREADS, 2)
    tf_thor_scores_bf16_blk16(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB, int rows, int chunk,
                              const __grid_constant__ CUtensorMap tmq, const __grid_constant__ CUtensorMap tmk) {
  thor_scores_v17::scores_bf16_blk16_impl(POS0, SC, NB, rows, chunk, tmq, tmk);
}

namespace thor_scores_v17 {
// V18 Hybrid Tail-Exact QSA_BLK16 (`TF_THOR_V18_QSA_HYBRID=1` / `TF_THOR_V18_QSA_BLK16_TAIL_EXACT=N`, default OFF):
// Body rows `[0 .. exact_r0)` run 16-query max-pooled BLK16 writing SC[gr0 * NB + blk] (16x less write traffic);
// Trailing exact rows `[exact_r0 .. rows)` (aligned down to 16-row boundary covering last `tail_exact` prompt tokens)
// write 100% bit-exact per-row scores to SC[r * NB + blk] (disjoint from gr0 < exact_r0, strictly < rows * NB).
__device__ __forceinline__ int v18_hybrid_exact_r0(int pos0, int rows, int exact_from_pos) {
  const int rel = (exact_from_pos >= 0) ? (exact_from_pos - pos0) : (rows + exact_from_pos);
  if (rel <= 0) return 0;
  if (rel >= rows) return rows;
  return rel & ~15;
}

__device__ __forceinline__ void scores_bf16_blk16_hybrid_impl(const int* __restrict__ POS0, uint16_t* __restrict__ SC,
                                                              int NB, int rows, int chunk, int exact_from_pos,
                                                              const CUtensorMap& tmq, const CUtensorMap& tmk) {
#if TF_THOR_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = blockIdx.x * ROWS, pos0 = __ldg(POS0);
  const int exact_r0 = v18_hybrid_exact_r0(pos0, rows, exact_from_pos);
  const int last_r = min(r0 + ROWS, rows);
  const int cf_max = (pos0 + last_r) >> 2;
  const int b_begin = blockIdx.y * chunk;
  if (cf_max <= TOP || b_begin >= cf_max) return;
  const int steps = (min(b_begin + chunk, cf_max) - b_begin + BM - 1) / BM;
  const uint32_t base = su32(sm), qf = base + S_BAR, kf = qf + 8, ke = kf + 8 * STAGES, af = ke + 8 * STAGES,
                 ae = af + 16;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S_BAR + NBAR * 8);
  if (tid == 0) {
    bar_init(qf, 1);
    for (int i = 0; i < STAGES; ++i) {
      bar_init(kf + 8 * i, 1);
      bar_init(ke + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) {
      bar_init(af + 8 * i, 1);
      bar_init(ae + 8 * i, 32 * EPI);
    }
    bar_init_fence();
  }
  if (warp == 1) tm_alloc(su32(slot), TM_COLS);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 0) {
    if (lane == 0) {
      bar_expect(qf, 2 * Q_HALF);
      for (int h = 0; h < 2; ++h) tma2d(base + S_Q + h * Q_HALF, &tmq, 64 * h, r0 * HI, qf);
      for (int s = 0; s < steps; ++s) {
        const int st = s & 1;
        bar_wait(ke + 8 * st, ((s >> 1) & 1) ^ 1);
        bar_expect(kf + 8 * st, K_STG);
        for (int h = 0; h < 2; ++h) tma2d(base + S_K + st * K_STG + h * K_HALF, &tmk, 64 * h, b_begin + s * BM, kf + 8 * st);
      }
    }
  } else if (warp == 1) {
    bar_wait(qf, 0);
    for (int s = 0; s < steps; ++s) {
      const int st = s & 1, b = s & 1;
      bar_wait(ae + 8 * b, ((s >> 1) & 1) ^ 1);
      bar_wait(kf + 8 * st, (s >> 1) & 1);
      tc_after();
      const uint32_t ks = base + S_K + st * K_STG;
#pragma unroll
      for (int k = 0; k < DI / 16; ++k)
        mma_s(tm + b * N, sdesc128(ks + (k >> 2) * K_HALF + (k & 3) * 32),
              sdesc128(base + S_Q + (k >> 2) * Q_HALF + (k & 3) * 32), idesc_bf16(N), k > 0 ? 1u : 0u);
      commit_e(ke + 8 * st);
      commit_e(af + 8 * b);
    }
  } else {
    const int q = warp & 3;
    const uint64_t pol_last = v17_l2_policy_last();
    for (int s = 0; s < steps; ++s) {
      const int b = s & 1, blk = b_begin + s * BM + 32 * q + lane;
      bar_wait(af + 8 * b, (s >> 1) & 1);
      tc_after();
      const uint32_t tl = tm + b * N + ((uint32_t)(32 * q) << 16);
#pragma unroll 1
      for (int gl = 0; gl < 2; ++gl) {
        const int gr0 = r0 + 16 * gl;
        if (gr0 >= rows) continue;
        if (gr0 < exact_r0) {
          // Body group: 16-query max-pooled BLK16 -> SC[gr0 * NB + blk]
          const int complete_first = (pos0 + gr0 + 1) >> 2;
          float g_max = 0.0f;
#pragma unroll 1
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t v[32];
            ld32(tl + 32 * (2 * gl + c2), v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int r = gr0 + 8 * c2 + i;
              if (r < rows) {
                float total = 0.0f;
#pragma unroll
                for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
                g_max = fmaxf(g_max, total);
              }
            }
          }
          if (complete_first > TOP && blk < complete_first) {
            const uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(g_max, INV_SQRT_DI)));
            st_l2_last_u16(SC + static_cast<long long>(gr0 >> 4) * NB + blk, b16, pol_last);
          }
        } else {
          // Exact tail group: bit-exact per-row scores -> L2-contiguous SC[(groups + (r - exact_r0)) * NB + blk]
          const int groups = (rows + 15) >> 4;
#pragma unroll 1
          for (int c2 = 0; c2 < 2; ++c2) {
            uint32_t v[32];
            ld32(tl + 32 * (2 * gl + c2), v);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              const int r = gr0 + 8 * c2 + i;
              const int complete = (pos0 + r + 1) >> 2;
              float total = 0.0f;
#pragma unroll
              for (int h = 0; h < HI; ++h) total = __fadd_rn(total, fmaxf(__uint_as_float(v[HI * i + h]), 0.0f));
              if (r < rows && complete > TOP && blk < complete) {
                const int sc_row = groups + (r - exact_r0);
                const uint16_t b16 = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(total, INV_SQRT_DI)));
                st_l2_last_u16(SC + static_cast<long long>(sc_row) * NB + blk, b16, pol_last);
              }
            }
          }
        }
      }
      tc_before();
      bar_arrive(ae + 8 * b);
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 1) tm_dealloc(tm, TM_COLS);
#endif
}
}  // namespace thor_scores_v17

extern "C" __global__ void __launch_bounds__(thor_scores_v17::THREADS, 2)
    tf_thor_scores_bf16_blk16_hybrid(const int* __restrict__ POS0, uint16_t* __restrict__ SC, int NB, int rows,
                                     int chunk, int exact_from_pos, const __grid_constant__ CUtensorMap tmq,
                                     const __grid_constant__ CUtensorMap tmk) {
  thor_scores_v17::scores_bf16_blk16_hybrid_impl(POS0, SC, NB, rows, chunk, exact_from_pos, tmq, tmk);
}



// ---- V24 SG-6 Kernel C: 20-SM MMA Batched QSA Decode Scorer (M=1..16, 1x POOLED read, 0 B spills) ----
// Replaces slow non-TC qsa_tile::scores fallback (0.470 ms @ M~7) & low-BW scalar qsa_scores_dec (0.194 ms @ M=1).
// Uses warp-level mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 (A = 16 blocks of POOLED[b, 0..127],
// B = 2 query rows x 4 heads = 8 vectors of IQ[r, h, 0..127]):
//   - Bit-invariant between M=1 (Plain) and M=2..16 (Spec) because each (block, row, head) dot product uses the
//     exact same m16n8k16 accumulation tree regardless of M.
//   - Reads POOLED exactly ONCE across all M rows with coalesced 16B double-buffered cp.async.cg (L2-streaming).
//   - Persistent 80-CTA grid (4 CTAs/SM x 20 SMs) reads live POS0[0] from device memory -> 100% CUDA graph replay safe.
//   - Coalesced 64B (16-float) SC writes eliminate the 0.1155x writeback amplification of scalar lane-0 stores.
namespace thor_scores_v24 {

struct Pg {
  const int* pt;
  long long ps;
  int ptok;
};

constexpr int DI = 128;
constexpr int HI = 4;
constexpr int MAX_M = 16;
constexpr int STRIDE = DI + 8;  // 136 bf16 = 272 B (16B aligned, 0 SMEM bank conflicts for ldmatrix)
constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;  // 128
constexpr int BLK_PER_WARP = 16;
constexpr int BLK_STEP = WARPS * BLK_PER_WARP;  // 64 blocks/CTA/iter
constexpr float INV_SQRT_DI = 0x1.6a09e6p-4f;

__device__ __forceinline__ unsigned smem_u32(const void* p) {
  return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16z_cg(void* dst, const void* src, bool pred) {
  const unsigned a = smem_u32(dst);
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(a), "l"(src), "r"(sz));
}

__device__ __forceinline__ void cp_commit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix4(uint32_t (&r)[4], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldmatrix2(uint32_t (&r)[2], const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
               : "=r"(r[0]), "=r"(r[1])
               : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ long long page_row_bf16(const Pg& pg, int pos, int ptok_b) {
  const unsigned upos = static_cast<unsigned>(pos);
  const bool p2 = (ptok_b & (ptok_b - 1)) == 0;
  const int p = p2 ? static_cast<int>(upos >> (__ffs(ptok_b) - 1)) : (pos / ptok_b);
  const int o = p2 ? static_cast<int>(upos & static_cast<unsigned>(ptok_b - 1)) : (pos % ptok_b);
  return static_cast<long long>(__ldg(pg.pt + p)) * pg.ps + static_cast<long long>(o) * DI;
}

template <bool PAGED>
__device__ __forceinline__ void qsa_scores_dec_v24_body(const __nv_bfloat16* __restrict__ IQ,
                                                        const __nv_bfloat16* __restrict__ POOLED,
                                                        const int* __restrict__ POS0, float* __restrict__ SC, int NB,
                                                        int RATIO, int TOP, int rows, Pg pg = {}) {
  __shared__ __align__(16) __nv_bfloat16 qs[MAX_M * HI][STRIDE];              // 17,408 B
  __shared__ __align__(16) __nv_bfloat16 ks[2][WARPS][BLK_PER_WARP][STRIDE];  // 34,816 B
  __shared__ __align__(16) float sc_out[WARPS][2][BLK_PER_WARP];              // 512 B
  __shared__ long long pg_off[PAGED ? 2 : 1][PAGED ? WARPS : 1][PAGED ? BLK_PER_WARP : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int r_base = static_cast<int>(blockIdx.y) * MAX_M;
  const int m = min(MAX_M, rows - r_base);
  if (m <= 0) return;

  const int pos0 = __ldg(POS0);
  const int cmax = min(NB, (pos0 + r_base + m) / RATIO);
  if (cmax <= TOP) return;

  const int stride_blks = static_cast<int>(gridDim.x) * BLK_STEP;
  const int b0_first = static_cast<int>(blockIdx.x) * BLK_STEP;
  if (b0_first >= cmax) return;

  // Stage IQ[r_base .. r_base + m - 1, 0..3, 0..127] into SMEM once per CTA (16B aligned).
  const int n_qvecs = ((m + 1) & ~1) * HI;  // pad odd m with one zeroed partner row
  for (int e = tid; e < n_qvecs * (DI / 8); e += THREADS) {
    const int qv = e >> 4;
    const int c8 = (e & 15) << 3;
    const int r_loc = qv >> 2;
    const bool valid = r_loc < m;
    const __nv_bfloat16* src = IQ + (static_cast<long long>(r_base + min(r_loc, m - 1)) * HI + (qv & 3)) * DI + c8;
    cp16z_cg(&qs[qv][c8], src, valid);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();

  const int ptok_b = PAGED ? (pg.ptok / RATIO) : 1;
  const int n_pairs = (m + 1) >> 1;

  auto issue_load = [&](int b_tile, int buf) {
    const int bw = b_tile + warp * BLK_PER_WARP;
    if constexpr (PAGED) {
      if (lane < BLK_PER_WARP) {
        const int b = bw + lane;
        pg_off[buf][warp][lane] = (b < cmax) ? page_row_bf16(pg, b, ptok_b) : 0LL;
      }
      __syncwarp();
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int idx = e * 32 + lane;
      const int bl = idx >> 4;        // 0..15
      const int c8 = (idx & 15) << 3; // 0..120 step 8
      const int b = bw + bl;
      const bool ok = b < cmax;
      const long long off = PAGED ? pg_off[buf][warp][bl] : (static_cast<long long>(ok ? b : 0) * DI);
      cp16z_cg(&ks[buf][warp][bl][c8], POOLED + off + c8, ok);
    }
    cp_commit();
  };

  // Double-buffered warp-autonomous loop over strided 64-block steps (zero CTA syncs inside loop!).
  issue_load(b0_first, 0);
  int step_idx = 0;
  for (int b_tile = b0_first; b_tile < cmax; b_tile += stride_blks, ++step_idx) {
    const int buf = step_idx & 1;
    const int b_next = b_tile + stride_blks;
    const bool has_next = b_next < cmax;
    if (has_next) {
      issue_load(b_next, buf ^ 1);
      cp_wait<1>();
    } else {
      cp_wait<0>();
    }
    __syncwarp();

    const int bw = b_tile + warp * BLK_PER_WARP;
    if (bw >= cmax) continue;

    for (int rp = 0; rp < n_pairs; ++rp) {
      const int qv0 = rp * 8;
      float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
      for (int kstep = 0; kstep < DI / 16; ++kstep) {
        uint32_t a[4], b_frag[2];
        ldmatrix4(a, &ks[buf][warp][lane & 15][kstep * 16 + (lane >> 4) * 8]);
        ldmatrix2(b_frag, &qs[qv0 + (lane & 7)][kstep * 16 + ((lane >> 3) & 1) * 8]);
        mma_bf16(d, a, b_frag);
      }
      // d[0], d[1] -> block g; d[2], d[3] -> block g+8.
      // t=0,1 -> row 2*rp (heads 0,1 and 2,3); t=2,3 -> row 2*rp+1 (heads 0,1 and 2,3).
      float s_lo = __fadd_rn(fmaxf(d[0], 0.0f), fmaxf(d[1], 0.0f));
      float s_hi = __fadd_rn(fmaxf(d[2], 0.0f), fmaxf(d[3], 0.0f));
      s_lo = __fadd_rn(s_lo, __shfl_xor_sync(0xffffffffu, s_lo, 1));
      s_hi = __fadd_rn(s_hi, __shfl_xor_sync(0xffffffffu, s_hi, 1));
      if (t == 0) {
        sc_out[warp][0][g] = __fmul_rn(s_lo, INV_SQRT_DI);
        sc_out[warp][0][g + 8] = __fmul_rn(s_hi, INV_SQRT_DI);
      } else if (t == 2) {
        sc_out[warp][1][g] = __fmul_rn(s_lo, INV_SQRT_DI);
        sc_out[warp][1][g + 8] = __fmul_rn(s_hi, INV_SQRT_DI);
      }
      __syncwarp();

#pragma unroll
      for (int ri = 0; ri < 2; ++ri) {
        const int r_loc = 2 * rp + ri;
        if (r_loc >= m) break;
        const int r_glob = r_base + r_loc;
        const int complete = min(NB, (pos0 + r_glob + 1) / RATIO);
        if (complete <= TOP || bw >= complete) continue;
        float* const dst = SC + static_cast<long long>(r_glob) * NB + bw;
        if (bw + BLK_PER_WARP <= complete && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
          if (lane < 4) {
            *reinterpret_cast<float4*>(dst + lane * 4) = *reinterpret_cast<const float4*>(&sc_out[warp][ri][lane * 4]);
          }
        } else if (lane < BLK_PER_WARP) {
          if (bw + lane < complete) dst[lane] = sc_out[warp][ri][lane];
        }
      }
      __syncwarp();
    }
  }
}

}  // namespace thor_scores_v24

extern "C" __global__ void __launch_bounds__(thor_scores_v24::THREADS, 4)
    tf_thor_v24_qsa_scores_dec(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                               const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP,
                               int rows) {
  thor_scores_v24::qsa_scores_dec_v24_body<false>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(thor_scores_v24::THREADS, 4)
    tf_thor_v24_qsa_scores_dec_paged(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                     const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP,
                                     int rows, thor_scores_v24::Pg pg) {
  thor_scores_v24::qsa_scores_dec_v24_body<true>(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows, pg);
}
