// Thor (sm_110a) V26 Track-3 Zero-Bank-Conflict Native Pre-Packed W4A16 Decode Experts (`TF_THOR_V26_MOE_NOBANK`, default OFF).
// Preserves hardware TMEM quarter rule (warp_id % 4 == q) while eliminating 100% of W_sfa 4-way SMEM bank conflicts
// via conflict-free in-place LDS.128 -> __syncwarp() -> 4x STS.32 transpose in sfa_sm + bar.sync 1 (0 ULP bit-exact).
#pragma once

namespace tf_thor_v26 {

using namespace tf_thor;
#if TF_THOR_TC
using tf_thor_v25::UEntryV25;
using tf_thor_v25::e2m1b0_v25;
using tf_thor_v25::e2m1b1_v25;
using tf_thor_v25::e2m1b2_v25;
using tf_thor_v25::e2m1b3_v25;
using tf_thor_v25::next_u_v25;
using tf_thor_v25::push_u_v25;
using tf_thor_v25::tma2d_hint_v25;

// In-place transpose of one W_sfa stage (4 steps x 512 B) from [step][lane=0..31][q=0..3] -> [step][q=0..3][lane=0..31].
// Each warp w=0..3 touches ONLY its disjoint 512 B step slice -> LDS.128 (0 conflicts) + __syncwarp() + 4x STS.32 (0 conflicts).
template <int DW_>
__device__ __forceinline__ void transpose_sfa_v26(uint8_t* __restrict__ sfa_stage, int warp, int lane) {
  if (warp < 4) {
    const uint4 s4 = *reinterpret_cast<const uint4*>(sfa_stage + warp * 512 + lane * 16);
    __syncwarp();
    uint32_t* dst = reinterpret_cast<uint32_t*>(sfa_stage + warp * 512);
    dst[0 * 32 + lane] = s4.x;
    dst[1 * 32 + lane] = s4.y;
    dst[2 * 32 + lane] = s4.z;
    dst[3 * 32 + lane] = s4.w;
  }
  asm volatile("bar.sync 1, %0;\n" ::"n"(DW_ * 32) : "memory");
}

// Decodes 2 k32 groups (`step` -> `g_w = step*2 + sb`) for quarter `q == warp & 3` into `acol + g_out*16`.
// Both sfa_stage (step*512 + q*128 + lane*4, LDS.32) and wfp4_stage (LDS.128) have 0 bank conflicts!
__device__ __forceinline__ void decode_step_v26(const uint8_t* __restrict__ wfp4_stage,
                                                const uint8_t* __restrict__ sfa_stage, uint32_t acol,
                                                int step, int g_out_base, int gc_left, int q, int lane) {
  const int r_out = 32 * q + lane;
  const int row_sw = r_out & 7;
  const uint32_t s_word = *reinterpret_cast<const uint32_t*>(sfa_stage + step * 512 + q * 128 + lane * 4);
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    const int g_out = g_out_base + sb;
    if (g_out >= gc_left) break;
    const int g_w = step * 2 + sb;
    const uint4 q4 = *reinterpret_cast<const uint4*>(wfp4_stage + r_out * 128 + ((g_w ^ row_sw) << 4));
    const uint32_t sc = e4m3x2(sb ? (s_word >> 16) : s_word);
    uint32_t r[16];
    r[0]  = bmul_lo(e2m1b0_v25(q4.x), sc); r[1]  = bmul_lo(e2m1b1_v25(q4.x), sc);
    r[2]  = bmul_lo(e2m1b2_v25(q4.x), sc); r[3]  = bmul_lo(e2m1b3_v25(q4.x), sc);
    r[4]  = bmul_lo(e2m1b0_v25(q4.y), sc); r[5]  = bmul_lo(e2m1b1_v25(q4.y), sc);
    r[6]  = bmul_lo(e2m1b2_v25(q4.y), sc); r[7]  = bmul_lo(e2m1b3_v25(q4.y), sc);
    r[8]  = bmul_hi(e2m1b0_v25(q4.z), sc); r[9]  = bmul_hi(e2m1b1_v25(q4.z), sc);
    r[10] = bmul_hi(e2m1b2_v25(q4.z), sc); r[11] = bmul_hi(e2m1b3_v25(q4.z), sc);
    r[12] = bmul_hi(e2m1b0_v25(q4.w), sc); r[13] = bmul_hi(e2m1b1_v25(q4.w), sc);
    r[14] = bmul_hi(e2m1b2_v25(q4.w), sc); r[15] = bmul_hi(e2m1b3_v25(q4.w), sc);
    st32x32x16(acol + ((uint32_t)(32 * q) << 16) + g_out * 16, r);
  }
}

template <bool GATED, int G_STEP, int NMAX, int SB, int BSTAGE>
__device__ __forceinline__ void bprod_v26(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                          const int* __restrict__ members, const UEntryV25& ue,
                                          int* __restrict__ xrows, uint8_t* __restrict__ bring,
                                          uint32_t bfull, uint32_t bempty, int KG, int nst_b, int lane, int& it) {
  if (ue.cnt == 1) {
    const int m = __ldg(members + ue.first);
    const int xr0 = (GATED && slots) ? (m / slots) : m;
    const __nv_bfloat16* const xrow = X + (size_t)xr0 * x_stride;
    for (int st = 0; st < nst_b; ++st, ++it) {
      const int bslot = it % SB;
      const int g0 = st * G_STEP, gc = min(G_STEP, KG - g0);
      bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
      const uint32_t bs = su32(bring + bslot * BSTAGE);
      const int pieces = gc * 4;
      if (lane < pieces) cp16(bs + lane * (NMAX * 16), xrow + g0 * 32 + lane * 8);
      cp_commit(); cp_wait<0>(); proxy_fence(); __syncwarp();
      if (lane == 0) bar_arrive(bfull + 8 * bslot);
    }
  } else {
    __syncwarp();
    for (int n = lane; n < ue.cnt; n += 32) {
      const int m = __ldg(members + ue.first + n);
      xrows[n] = (GATED && slots) ? m / slots : m;
    }
    __syncwarp();
    for (int st = 0; st < nst_b; ++st, ++it) {
      const int bslot = it % SB;
      const int g0 = st * G_STEP, gc = min(G_STEP, KG - g0);
      bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
      const uint32_t bs = su32(bring + bslot * BSTAGE);
      const int pieces = gc * 4, total = ue.cnt * pieces;
      for (int id = lane; id < total; id += 32) {
        const int n = id / pieces, c = id - n * pieces;
        cp16(bs + c * (NMAX * 16) + (n >> 3) * 128 + (n & 7) * 16,
             X + (size_t)xrows[n] * x_stride + g0 * 32 + c * 8);
      }
      cp_commit(); cp_wait<0>(); proxy_fence(); __syncwarp();
      if (lane == 0) bar_arrive(bfull + 8 * bslot);
    }
  }
}

template <bool GATED, bool Y16, int G_STEP, int PARTS, int ND, int NMAX>
__device__ __forceinline__ void epi_stage_v26(const UEntryV25& ue, uint32_t dlane, uint32_t dfull, uint32_t dempty,
                                              const float* __restrict__ scale, const int* __restrict__ members,
                                              void* __restrict__ out, int N, float limit, int KG, int nst_d,
                                              int lane, int q, int& it) {
  const int m0 = lane < ue.cnt ? __ldg(members + ue.first + lane) : 0;
  const float alpha = GATED ? __ldg(scale + 2 * ue.e + (lane >> 4)) : __ldg(scale + ue.e);
  const int ch = GATED ? (ue.tile * 64 + q * 16 + (lane & 15)) : (ue.tile * 128 + q * 32 + lane);

  auto read_acc = [&](auto& acc, int nc) __attribute__((always_inline)) {
    for (int st = 0; st < nst_d; ++st, ++it) {
      const int db = it % ND;
      const int gc = min(G_STEP, KG - st * G_STEP);
      const int np = (PARTS == 1) ? 1 : ((2 * gc + 7) >> 3);
      bar_wait(dfull + 8 * db, (it / ND) & 1);
      tc_after();
      for (int pp = 0; pp < np; ++pp) {
        if (nc <= 4) {
          uint32_t v[4];
          ld32x32x4(dlane + (uint32_t)((db * PARTS + pp) * NMAX), v);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc[i] += __uint_as_float(v[i]);
        } else if (nc <= 8) {
          uint32_t v[8];
          ld32x32x8(dlane + (uint32_t)((db * PARTS + pp) * NMAX), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += __uint_as_float(v[i]);
        } else {
          uint32_t v[8];
          ld32x32x8(dlane + (uint32_t)((db * PARTS + pp) * NMAX), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[i] += __uint_as_float(v[i]);
          ld32x32x8(dlane + (uint32_t)((db * PARTS + pp) * NMAX + 8), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc[8 + i] += __uint_as_float(v[i]);
        }
      }
      tc_before(); __syncwarp();
      if (lane == 0) bar_arrive(dempty + 8 * db);
    }
  };

  if (ue.cnt <= 4) {
    float acc4[4] = {0.f, 0.f, 0.f, 0.f};
    read_acc(acc4, 4);
    if constexpr (GATED) epi_gpairs<4>(acc4, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
    else if constexpr (Y16) epi_pairs<4>(acc4, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
    else if (ue.cnt == 1) {
      reinterpret_cast<float*>(out)[(size_t)__shfl_sync(FULL, m0, 0) * N + ch] = acc4[0] * alpha;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i >= ue.cnt) break;
        epi_col<false, false>(acc4[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
      }
    }
  } else if (ue.cnt <= 8) {
    float acc8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    read_acc(acc8, 8);
    if constexpr (GATED) epi_gpairs<8>(acc8, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
    else if constexpr (Y16) epi_pairs<8>(acc8, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
    else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (i >= ue.cnt) break;
        epi_col<false, false>(acc8[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
      }
    }
  } else {
    float acc16[16] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    read_acc(acc16, 16);
    if constexpr (GATED) epi_gpairs<16>(acc16, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
    else if constexpr (Y16) epi_pairs<16>(acc16, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
    else {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        if (i >= ue.cnt) break;
        epi_col<false, false>(acc16[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
      }
    }
  }
}
#endif

constexpr int V26_THREADS_480 = 480;
constexpr int V26_THREADS_352 = 352;
constexpr int V26_THREADS_864 = 864;
constexpr uint32_t V26_UP_2CTA_SMEM = 4 * 18432u + 6 * 4096u; // 98,304 B (96 KiB -> 2 CTAs/SM)
constexpr uint32_t V26_UP_3CTA_SMEM = 3 * 18432u + 4 * 4096u; // 71,680 B (70 KiB -> 3 CTAs/SM)
constexpr uint32_t V26_DN_2CTA_SMEM = 4 * 18432u + 3 * 8192u; // 98,304 B (96 KiB -> 2 CTAs/SM)
constexpr uint32_t V26_DN_1CTA_SMEM = 8 * 18432u + 6 * 8192u; // 196,608 B (192 KiB -> 1 CTA/SM)

// Kernel Family A: GH=4 (half-stage KPP=8, PARTS=1), strictly preserving warp % 4 == q!
template <bool GATED, bool Y16, int DW_, int SW, int SB, int NA, int ND_H>
__device__ __forceinline__ void body_nat16_gh4_v26(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                     const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale,
                                                     int KG, int NB, const int* __restrict__ items,
                                                     const int* __restrict__ counts, const int* __restrict__ members,
                                                     void* __restrict__ out, int N, float limit, int skip, int n_items,
                                                     const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert(DW_ == 4 || DW_ == 8, "DW_ must be 4 or 8 (quarter warp % 4 == q)");
  constexpr int NMAX = 16, GH = 4, GW = 8, EW_ = 4;
  constexpr int WPROD_ = DW_ + EW_, BPROD_ = WPROD_ + 1, MMAW_ = BPROD_ + 1;
  constexpr int ACOLS = GH * 16, DCOL = NA * ACOLS;
  constexpr int TMEM_COLS = (DCOL + ND_H * NMAX <= 128) ? 128 : (DCOL + ND_H * NMAX <= 256) ? 256 : 512;
  constexpr int WFP4_ST = 128 * 128, WSFA_ST = 4 * 512, BSTAGE_H = NMAX * GH * 32 * 2, UQ = 64;

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SB + 2 * NA + 2 * ND_H + UQ];
  __shared__ uint32_t tslot;
  __shared__ int xrows[NMAX];
  __shared__ UEntryV25 u_ring[UQ];

  uint8_t* wfp4 = smem;
  uint8_t* bring = wfp4 + SW * WFP4_ST;
  uint8_t* sfa_sm = bring + SB * BSTAGE_H;
  const uint32_t wfull = su32(&bars[0]), wempty = wfull + 8 * SW;
  const uint32_t bfull = wempty + 8 * SW, bempty = bfull + 8 * SB;
  const uint32_t afull = bempty + 8 * SB, aempty = afull + 8 * NA;
  const uint32_t dfull = aempty + 8 * NA, dempty = dfull + 8 * ND_H;
  const uint32_t ufull = dempty + 8 * ND_H;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = GATED ? (NB / 2) : (NB / 4);
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst_w = (KG + GW - 1) / GW;
  const int nst_h = (KG + GH - 1) / GH;

  if (threadIdx.x == 0) {
    for (int i = 0; i < SW; ++i) { bar_init(wfull + 8 * i, 1); bar_init(wempty + 8 * i, DW_); }
    for (int i = 0; i < SB; ++i) { bar_init(bfull + 8 * i, 1); bar_init(bempty + 8 * i, 1); }
    for (int i = 0; i < NA; ++i) { bar_init(afull + 8 * i, DW_); bar_init(aempty + 8 * i, 1); }
    for (int i = 0; i < ND_H; ++i) { bar_init(dfull + 8 * i, 1); bar_init(dempty + 8 * i, EW_); }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW_) { tm_alloc(su32(&tslot), TMEM_COLS); tm_relinquish(); }
  tc_before(); __syncthreads(); tc_after();
  const uint32_t tb = tslot;

  if (warp == WPROD_) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int iw = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        const int iu = (u < units) ? (u / T) : 0;
        const int tile = (u < units) ? (u - iu * T) : 0;
        push_u_v25<UQ>(u_ring, ufull, seq, {u, im.e, im.first, im.cnt, tile});
        if (u >= units) break;
        const int w_row0 = (im.e * T + tile) * 128;
        const size_t sfa_tile = ((size_t)im.e * T + tile) * nst_w;
        for (int st = 0; st < nst_w; ++st, ++iw) {
          const int wslot = iw % SW;
          bar_wait(wempty + 8 * wslot, ((iw / SW) & 1) ^ 1);
          const uint32_t fb = wfull + 8 * wslot;
          bar_expect(fb, (uint32_t)(WFP4_ST + WSFA_ST));
          tma2d_hint_v25(su32(wfp4 + wslot * WFP4_ST), tmx_w_fp4, st * 128, w_row0, fb, pol);
          bulk(su32(sfa_sm + wslot * WSFA_ST), W_sfa + (sfa_tile + st) * WSFA_ST, (uint32_t)WSFA_ST, fb, pol);
        }
      }
    }
  } else if (warp < DW_) {
    const int q = warp & 3;
    int iw = 0, ia = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      for (int ih = 0; ih < nst_h; ++ih, ++ia) {
        const int hs = ih & 1, wslot = iw % SW;
        if (hs == 0) {
          bar_wait(wfull + 8 * wslot, (iw / SW) & 1);
          transpose_sfa_v26<DW_>(sfa_sm + wslot * WSFA_ST, warp, lane);
        }
        const int abuf = ia % NA, gc_h = min(GH, KG - ih * GH);
        bar_wait(aempty + 8 * abuf, ((ia / NA) & 1) ^ 1);
        tc_after();
        if constexpr (DW_ == 8) {
          const int sub = warp >> 2;
          decode_step_v26(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST, tb + (uint32_t)(abuf * ACOLS),
                          hs * 2 + sub, sub * 2, gc_h, q, lane);
        } else {
          for (int sub = 0; sub < 2; ++sub) {
            decode_step_v26(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST, tb + (uint32_t)(abuf * ACOLS),
                            hs * 2 + sub, sub * 2, gc_h, q, lane);
          }
        }
        st_wait(); tc_before(); __syncwarp();
        if (lane == 0) {
          if (hs == 1 || ih + 1 == nst_h) bar_arrive(wempty + 8 * wslot);
          bar_arrive(afull + 8 * abuf);
        }
        if (hs == 1 || ih + 1 == nst_h) ++iw;
      }
    }
  } else if (warp < DW_ + EW_) {
    const int q = warp - DW_;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      epi_stage_v26<GATED, Y16, GH, 1, ND_H, NMAX>(ue, dlane, dfull, dempty, scale, members, out, N, limit, KG, nst_h, lane, q, it);
    }
  } else if (warp == BPROD_) {
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      bprod_v26<GATED, GH, NMAX, SB, BSTAGE_H>(X, x_stride, slots, members, ue, xrows, bring, bfull, bempty, KG, nst_h, lane, it);
    }
  } else {
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (ue.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int ih = 0; ih < nst_h; ++ih, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_H, gc_h = min(GH, KG - ih * GH);
        bar_wait(afull + 8 * abuf, (it / NA) & 1);
        bar_wait(bfull + 8 * bslot, (it / SB) & 1);
        bar_wait(dempty + 8 * db, ((it / ND_H) & 1) ^ 1);
        tc_after();
        const uint32_t bs = su32(bring + bslot * BSTAGE_H);
        for (int j = 0; j < 2 * gc_h; ++j)
          mma_e(tb + (uint32_t)(DCOL + db * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                bdesc<false, NMAX>(bs, j), idesc, j != 0);
        commit_e(bempty + 8 * bslot);
        commit_e(aempty + 8 * abuf);
        commit_e(dfull + 8 * db);
      }
    }
  }

  tc_before(); __syncthreads();
  if (warp == MMAW_) { __syncwarp(); tc_after(); tm_dealloc(tb, TMEM_COLS); }
  finish_dyn_ctr(dyn_ctr);
#else
  (void)X; (void)x_stride; (void)slots; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)items; (void)counts; (void)members; (void)out; (void)N; (void)limit; (void)skip;
  (void)n_items; (void)tmx_w_fp4; (void)dyn_ctr;
  __trap();
#endif
}

// Kernel Family B: G=8 (full-stage KPP=8, PARTS=2), strictly preserving warp % 4 == q!
// Supports DW_=8, EW_=4 (480T 2-CTA/SM) and DW_=16, EW_=8 (864T 1-CTA/SM).
template <bool GATED, bool Y16, int DW_, int EW_, int SW, int SB, int NA, int ND_D>
__device__ __forceinline__ void body_nat16_g8_v26(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                  const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale,
                                                  int KG, int NB, const int* __restrict__ items,
                                                  const int* __restrict__ counts, const int* __restrict__ members,
                                                  void* __restrict__ out, int N, float limit, int skip, int n_items,
                                                  const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert(DW_ == 8 || DW_ == 16, "DW_ must be 8 or 16");
  static_assert(EW_ == 4 || EW_ == 8, "EW_ must be 4 or 8");
  constexpr int NMAX = 16, G = 8, PARTS = 2, CW = NMAX / (EW_ / 4);
  constexpr int WPROD_ = DW_ + EW_, BPROD_ = WPROD_ + 1, MMAW_ = BPROD_ + 1;
  constexpr int ACOLS = G * 16, DCOL = NA * ACOLS;
  constexpr int TMEM_COLS = (DCOL + ND_D * PARTS * NMAX <= 256) ? 256 : 512;
  constexpr int WFP4_ST = 128 * 128, WSFA_ST = 4 * 512, BSTAGE = NMAX * G * 32 * 2, UQ = 64;

  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * SW + 2 * SB + 2 * NA + 2 * ND_D + UQ];
  __shared__ uint32_t tslot;
  __shared__ int xrows[NMAX];
  __shared__ UEntryV25 u_ring[UQ];

  uint8_t* wfp4 = smem;
  uint8_t* bring = wfp4 + SW * WFP4_ST;
  uint8_t* sfa_sm = bring + SB * BSTAGE;
  const uint32_t wfull = su32(&bars[0]), wempty = wfull + 8 * SW;
  const uint32_t bfull = wempty + 8 * SW, bempty = bfull + 8 * SB;
  const uint32_t afull = bempty + 8 * SB, aempty = afull + 8 * NA;
  const uint32_t dfull = aempty + 8 * NA, dempty = dfull + 8 * ND_D;
  const uint32_t ufull = dempty + 8 * ND_D;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = GATED ? (NB / 2) : (NB / 4);
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + G - 1) / G;

  if (threadIdx.x == 0) {
    for (int i = 0; i < SW; ++i) { bar_init(wfull + 8 * i, 1); bar_init(wempty + 8 * i, DW_); }
    for (int i = 0; i < SB; ++i) { bar_init(bfull + 8 * i, 1); bar_init(bempty + 8 * i, 1); }
    for (int i = 0; i < NA; ++i) { bar_init(afull + 8 * i, DW_); bar_init(aempty + 8 * i, 1); }
    for (int i = 0; i < ND_D; ++i) { bar_init(dfull + 8 * i, 1); bar_init(dempty + 8 * i, EW_); }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == MMAW_) { tm_alloc(su32(&tslot), TMEM_COLS); tm_relinquish(); }
  tc_before(); __syncthreads(); tc_after();
  const uint32_t tb = tslot;

  if (warp == WPROD_) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int iw = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        const int iu = (u < units) ? (u / T) : 0;
        const int tile = (u < units) ? (u - iu * T) : 0;
        push_u_v25<UQ>(u_ring, ufull, seq, {u, im.e, im.first, im.cnt, tile});
        if (u >= units) break;
        const int w_row0 = (im.e * T + tile) * 128;
        const size_t sfa_tile = ((size_t)im.e * T + tile) * nst;
        for (int st = 0; st < nst; ++st, ++iw) {
          const int wslot = iw % SW;
          bar_wait(wempty + 8 * wslot, ((iw / SW) & 1) ^ 1);
          const uint32_t fb = wfull + 8 * wslot;
          bar_expect(fb, (uint32_t)(WFP4_ST + WSFA_ST));
          tma2d_hint_v25(su32(wfp4 + wslot * WFP4_ST), tmx_w_fp4, st * 128, w_row0, fb, pol);
          bulk(su32(sfa_sm + wslot * WSFA_ST), W_sfa + (sfa_tile + st) * WSFA_ST, (uint32_t)WSFA_ST, fb, pol);
        }
      }
    }
  } else if (warp < DW_) {
    const int q = warp & 3, sub = warp >> 2;
    int iw = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      for (int st = 0; st < nst; ++st, ++iw) {
        const int wslot = iw % SW, abuf = iw % NA, gc = min(G, KG - st * G);
        bar_wait(wfull + 8 * wslot, (iw / SW) & 1);
        transpose_sfa_v26<DW_>(sfa_sm + wslot * WSFA_ST, warp, lane);
        bar_wait(aempty + 8 * abuf, ((iw / NA) & 1) ^ 1);
        tc_after();
        if constexpr (DW_ == 16) {
          decode_step_v26(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST, tb + (uint32_t)(abuf * ACOLS),
                          sub, sub * 2, gc, q, lane);
        } else {
          for (int ss = 0; ss < 2; ++ss) {
            const int step = sub * 2 + ss;
            decode_step_v26(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST, tb + (uint32_t)(abuf * ACOLS),
                            step, step * 2, gc, q, lane);
          }
        }
        st_wait(); tc_before(); __syncwarp();
        if (lane == 0) {
          bar_arrive(wempty + 8 * wslot);
          bar_arrive(afull + 8 * abuf);
        }
      }
    }
  } else if (warp < DW_ + EW_) {
    const int w = warp - DW_, q = w & 3, sub = w >> 2;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    if constexpr (EW_ == 4) {
      int it = 0, seq = 0;
      for (;;) {
        const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
        if (ue.u >= units) break;
        if (ue.cnt <= 0) continue;
        epi_stage_v26<GATED, Y16, G, PARTS, ND_D, NMAX>(ue, dlane, dfull, dempty, scale, members, out, N, limit, KG, nst, lane, q, it);
      }
    } else {
      const int c0 = sub * CW;
      int it = 0, seq = 0;
      for (;;) {
        const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
        if (ue.u >= units) break;
        if (ue.cnt <= 0) continue;
        const int nm = max(16, (ue.cnt + 15) & ~15);
        const int m0 = lane < ue.cnt ? __ldg(members + ue.first + lane) : 0;
        const float alpha = __ldg(scale + ue.e);
        float acc[CW];
#pragma unroll
        for (int i = 0; i < CW; ++i) acc[i] = 0.f;
        for (int st = 0; st < nst; ++st, ++it) {
          const int db = it % ND_D, np = (2 * min(G, KG - st * G) + 7) >> 3;
          bar_wait(dfull + 8 * db, (it / ND_D) & 1);
          tc_after();
          if (c0 < nm) {
            for (int pp = 0; pp < np; ++pp) {
              uint32_t v[CW];
              ldcols<CW, true>(dlane + (uint32_t)((db * PARTS + pp) * NMAX + c0), v);
#pragma unroll
              for (int i = 0; i < CW; ++i) acc[i] += __uint_as_float(v[i]);
            }
          }
          tc_before(); __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * db);
        }
        const int ch = ue.tile * 128 + q * 32 + lane;
        if (c0 < ue.cnt) {
          if constexpr (Y16) epi_pairs<CW>(acc, alpha, c0, ue.cnt, m0, 0, lane, ch, out, N);
          else {
#pragma unroll
            for (int i = 0; i < CW; ++i) {
              if (c0 + i >= ue.cnt) break;
              epi_col<false, false>(acc[i], alpha, c0 + i, ue.cnt, m0, 0, lane, ch, out, N, limit);
            }
          }
        }
      }
    }
  } else if (warp == BPROD_) {
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      bprod_v26<GATED, G, NMAX, SB, BSTAGE>(X, x_stride, slots, members, ue, xrows, bring, bfull, bempty, KG, nst, lane, it);
    }
  } else {
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (ue.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int st = 0; st < nst; ++st, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_D, gc = min(G, KG - st * G);
        bar_wait(afull + 8 * abuf, (it / NA) & 1);
        bar_wait(bfull + 8 * bslot, (it / SB) & 1);
        bar_wait(dempty + 8 * db, ((it / ND_D) & 1) ^ 1);
        tc_after();
        const uint32_t bs = su32(bring + bslot * BSTAGE);
        for (int j = 0; j < 2 * gc; ++j)
          mma_e(tb + (uint32_t)(DCOL + (db * PARTS + (j >> 3)) * NMAX), tb + (uint32_t)(abuf * ACOLS + j * 8),
                bdesc<false, NMAX>(bs, j), idesc, (j & 7) != 0);
        commit_e(bempty + 8 * bslot);
        commit_e(aempty + 8 * abuf);
        commit_e(dfull + 8 * db);
      }
    }
  }

  tc_before(); __syncthreads();
  if (warp == MMAW_) { __syncwarp(); tc_after(); tm_dealloc(tb, TMEM_COLS); }
  finish_dyn_ctr(dyn_ctr);
#else
  (void)X; (void)x_stride; (void)slots; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)items; (void)counts; (void)members; (void)out; (void)N; (void)limit; (void)skip;
  (void)n_items; (void)tmx_w_fp4; (void)dyn_ctr;
  __trap();
#endif
}

}  // namespace tf_thor_v26
