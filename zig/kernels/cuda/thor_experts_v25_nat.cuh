// Thor (sm_110a) V25 2-CTA/SM Native Pre-Packed W4A16 Decode Experts (`TF_THOR_V25_EXPERTS_2CTA=1..3`, default OFF).
// Reshapes 20x864 (1 CTA/SM, 192 KiB SMEM, 512 TMEM cols) -> 40x480 (2 CTAs/SM, 96 KiB SMEM, 256 TMEM cols, <=64 regs).
// Preserves 100% bit-exact K-order & KPP=8 tcgen05.mma math (half-stage A=64 cols, PARTS=1, KPP=8) and SwiGLU/FP32 epilogue.
#pragma once

namespace tf_thor_v25 {

using namespace tf_thor;

#if TF_THOR_TC
__device__ __forceinline__ uint32_t e2m1b0_v25(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {s, _}, l;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e2m1b1_v25(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {_, s}, l;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e2m1b2_v25(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {s, _}, h;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e2m1b3_v25(uint32_t x) {
  uint32_t r;
  asm("{\n\t.reg .b8 s;\n\t.reg .b16 l, h;\n\tmov.b32 {l, h}, %1;\n\tmov.b16 {_, s}, h;\n\tcvt.rn.bf16x2.e2m1x2 %0, s;\n\t}\n"
      : "=r"(r) : "r"(x));
  return r;
}

// Decodes one half-stage (4 k32 groups = 128 K-elements) into 64-col TMEM A buffer.
// DW = 8 warps: q = warp & 3 (32 channels each), sub = warp >> 2 (0..1, 1 step = 2 k32 groups each).
__device__ __forceinline__ void decode_half_stage_nat_v25(const uint8_t* __restrict__ wfp4_stage,
                                                          const uint8_t* __restrict__ sfa_stage, uint32_t acol,
                                                          int hs, int gc_h, int q, int sub, int lane) {
  const int r_out = 32 * q + lane;
  const int row_sw = r_out & 7;
  const int step = hs * 2 + sub;
  const int g_base_in_w = hs * 4;
  const uint32_t s_word = *reinterpret_cast<const uint32_t*>(sfa_stage + step * 512 + lane * 16 + q * 4);
#pragma unroll
  for (int sb = 0; sb < 2; ++sb) {
    const int g_h = sub * 2 + sb;
    if (g_h >= gc_h) break;
    const int g_w = g_base_in_w + g_h;
    const uint4 q4 = *reinterpret_cast<const uint4*>(wfp4_stage + r_out * 128 + ((g_w ^ row_sw) << 4));
    const uint32_t sc = e4m3x2(sb ? (s_word >> 16) : s_word);
    uint32_t r[16];
    r[0]  = bmul_lo(e2m1b0_v25(q4.x), sc);
    r[1]  = bmul_lo(e2m1b1_v25(q4.x), sc);
    r[2]  = bmul_lo(e2m1b2_v25(q4.x), sc);
    r[3]  = bmul_lo(e2m1b3_v25(q4.x), sc);
    r[4]  = bmul_lo(e2m1b0_v25(q4.y), sc);
    r[5]  = bmul_lo(e2m1b1_v25(q4.y), sc);
    r[6]  = bmul_lo(e2m1b2_v25(q4.y), sc);
    r[7]  = bmul_lo(e2m1b3_v25(q4.y), sc);
    r[8]  = bmul_hi(e2m1b0_v25(q4.z), sc);
    r[9]  = bmul_hi(e2m1b1_v25(q4.z), sc);
    r[10] = bmul_hi(e2m1b2_v25(q4.z), sc);
    r[11] = bmul_hi(e2m1b3_v25(q4.z), sc);
    r[12] = bmul_hi(e2m1b0_v25(q4.w), sc);
    r[13] = bmul_hi(e2m1b1_v25(q4.w), sc);
    r[14] = bmul_hi(e2m1b2_v25(q4.w), sc);
    r[15] = bmul_hi(e2m1b3_v25(q4.w), sc);
    st32x32x16(acol + ((uint32_t)(32 * q) << 16) + g_h * 16, r);
  }
}

__device__ __forceinline__ void tma2d_hint_v25(uint32_t dst, const void* m, int x, int y, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst), "l"(m), "r"(x), "r"(y), "r"(b), "l"(policy) : "memory");
}

struct UEntryV25 {
  int u;
  int e;
  int first;
  int cnt;
  int tile;
};

template <int UQ>
__device__ __forceinline__ void push_u_v25(UEntryV25* __restrict__ ring, uint32_t ufull, int& seq, const UEntryV25& val) {
  ring[seq % UQ] = val;
  __threadfence_block();
  bar_arrive(ufull + 8 * (seq % UQ));
  ++seq;
}

template <int UQ>
__device__ __forceinline__ UEntryV25 next_u_v25(const UEntryV25* __restrict__ ring, uint32_t ufull, int& seq) {
  const int slot = seq % UQ;
  bar_wait(ufull + 8 * slot, (seq / UQ) & 1);
  const UEntryV25 v = ring[slot];
  ++seq;
  return v;
}
#endif

constexpr int V25_DW = 8;
constexpr int V25_EW = 4;
constexpr int V25_WPROD = V25_DW + V25_EW;  // 12
constexpr int V25_BPROD = V25_WPROD + 1;    // 13
constexpr int V25_MMAW  = V25_BPROD + 1;    // 14
constexpr int V25_THREADS = (V25_MMAW + 1) * 32;  // 480 (15 warps -> 30 warps/SM at 2 CTAs/SM!)
constexpr int V25_SW = 4;                   // 4 * 18,432 = 73,728 B
constexpr int V25_SB = 6;                   // 6 * 4,096  = 24,576 B -> 98,304 B (96 KiB) dynamic SMEM!
constexpr uint32_t V25_SMEM_BYTES = V25_SW * 18432u + V25_SB * 4096u;  // 98,304 B

template <bool GATED, bool Y16>
__device__ __forceinline__ void body_nat16_v25(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                                 const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale,
                                                 int KG, int NB, const int* __restrict__ items,
                                                 const int* __restrict__ counts, const int* __restrict__ members,
                                                 void* __restrict__ out, int N, float limit, int skip, int n_items,
                                                 const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int NMAX = 16;
  constexpr int GH = 4;     // k32 groups per half-stage (128 K-elements)
  constexpr int GW = 8;     // k32 groups per full TMA weight stage (256 K-elements)
  constexpr int SW = V25_SW;
  constexpr int SB = V25_SB;
  constexpr int NA = 3;     // triple-buffered 64-col A in TMEM (192 cols)
  constexpr int ACOLS = GH * 16;  // 64 cols
  constexpr int DCOL = NA * ACOLS;  // 192 cols
  constexpr int ND_H = 4;   // quad-buffered 16-col D in TMEM (64 cols) -> 192 + 64 = 256 TMEM cols/CTA!
  constexpr int TMEM_COLS_V25 = 256;
  constexpr int WFP4_ST = 128 * 128;  // 16,384 B
  constexpr int WSFA_ST = 4 * 512;    //  2,048 B
  constexpr int BSTAGE_H = NMAX * GH * 32 * 2;  // 4,096 B
  constexpr int UQ = 64;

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
    for (int i = 0; i < SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, V25_DW);
    }
    for (int i = 0; i < SB; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < NA; ++i) {
      bar_init(afull + 8 * i, V25_DW);
      bar_init(aempty + 8 * i, 1);
    }
    for (int i = 0; i < ND_H; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, V25_EW);
    }
    for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == V25_MMAW) {
    tm_alloc(su32(&tslot), TMEM_COLS_V25);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;

  if (warp == V25_WPROD) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int iw = 0, seq = 0, s_static = 0;
      for (;;) {
        Item im;
        const int u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
        const int iu = (u < units) ? (u / T) : 0;
        const int tile = (u < units) ? (u - iu * T) : 0;
        const UEntryV25 ue{u, im.e, im.first, im.cnt, tile};
        push_u_v25<UQ>(u_ring, ufull, seq, ue);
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
  } else if (warp < V25_DW) {
    const int q = warp & 3, sub = warp >> 2;
    int iw = 0, ia = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      for (int ih = 0; ih < nst_h; ++ih, ++ia) {
        const int hs = ih & 1;
        const int wslot = iw % SW;
        if (hs == 0) bar_wait(wfull + 8 * wslot, (iw / SW) & 1);
        const int abuf = ia % NA;
        const int gc_h = min(GH, KG - ih * GH);
        bar_wait(aempty + 8 * abuf, ((ia / NA) & 1) ^ 1);
        tc_after();
        decode_half_stage_nat_v25(wfp4 + wslot * WFP4_ST, sfa_sm + wslot * WSFA_ST,
                                  tb + (uint32_t)(abuf * ACOLS), hs, gc_h, q, sub, lane);
        st_wait();
        tc_before();
        __syncwarp();
        if (lane == 0) {
          if (hs == 1 || ih + 1 == nst_h) bar_arrive(wempty + 8 * wslot);
          bar_arrive(afull + 8 * abuf);
        }
        if (hs == 1 || ih + 1 == nst_h) ++iw;
      }
    }
  } else if (warp < V25_DW + V25_EW) {
    const int q = warp - V25_DW;
    const uint32_t dlane = tb + ((uint32_t)(32 * q) << 16) + (uint32_t)DCOL;
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      const int m0 = lane < ue.cnt ? __ldg(members + ue.first + lane) : 0;
      const float alpha = GATED ? __ldg(scale + 2 * ue.e + (lane >> 4)) : __ldg(scale + ue.e);
      const int ch = GATED ? (ue.tile * 64 + q * 16 + (lane & 15)) : (ue.tile * 128 + q * 32 + lane);
      if (ue.cnt <= 4) {
        float acc4[4] = {0.f, 0.f, 0.f, 0.f};
        for (int ih = 0; ih < nst_h; ++ih, ++it) {
          const int db = it % ND_H;
          bar_wait(dfull + 8 * db, (it / ND_H) & 1);
          tc_after();
          uint32_t v[4];
          ld32x32x4(dlane + (uint32_t)(db * NMAX), v);
#pragma unroll
          for (int i = 0; i < 4; ++i) acc4[i] += __uint_as_float(v[i]);
          tc_before();
          __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * db);
        }
        if constexpr (GATED) {
          epi_gpairs<4>(acc4, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
        } else if constexpr (Y16) {
          epi_pairs<4>(acc4, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
        } else {
          if (ue.cnt == 1) {
            const int pr0 = __shfl_sync(FULL, m0, 0);
            reinterpret_cast<float*>(out)[(size_t)pr0 * N + ch] = acc4[0] * alpha;
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              if (i >= ue.cnt) break;
              epi_col<false, false>(acc4[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
            }
          }
        }
      } else if (ue.cnt <= 8) {
        float acc8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int ih = 0; ih < nst_h; ++ih, ++it) {
          const int db = it % ND_H;
          bar_wait(dfull + 8 * db, (it / ND_H) & 1);
          tc_after();
          uint32_t v[8];
          ld32x32x8(dlane + (uint32_t)(db * NMAX), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc8[i] += __uint_as_float(v[i]);
          tc_before();
          __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * db);
        }
        if constexpr (GATED) {
          epi_gpairs<8>(acc8, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
        } else if constexpr (Y16) {
          epi_pairs<8>(acc8, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            if (i >= ue.cnt) break;
            epi_col<false, false>(acc8[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
          }
        }
      } else {
        float acc16[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) acc16[i] = 0.f;
        for (int ih = 0; ih < nst_h; ++ih, ++it) {
          const int db = it % ND_H;
          bar_wait(dfull + 8 * db, (it / ND_H) & 1);
          tc_after();
          uint32_t v[8];
          ld32x32x8(dlane + (uint32_t)(db * NMAX), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc16[i] += __uint_as_float(v[i]);
          ld32x32x8(dlane + (uint32_t)(db * NMAX + 8), v);
#pragma unroll
          for (int i = 0; i < 8; ++i) acc16[8 + i] += __uint_as_float(v[i]);
          tc_before();
          __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * db);
        }
        if constexpr (GATED) {
          epi_gpairs<16>(acc16, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N, limit);
        } else if constexpr (Y16) {
          epi_pairs<16>(acc16, alpha, 0, ue.cnt, m0, 0, lane, ch, out, N);
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            if (i >= ue.cnt) break;
            epi_col<false, false>(acc16[i], alpha, i, ue.cnt, m0, 0, lane, ch, out, N, limit);
          }
        }
      }
    }
  } else if (warp == V25_BPROD) {
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      if (ue.cnt == 1) {
        const int m = __ldg(members + ue.first);
        const int xr0 = (GATED && slots) ? (m / slots) : m;
        const __nv_bfloat16* const xrow = X + (size_t)xr0 * x_stride;
        for (int ih = 0; ih < nst_h; ++ih, ++it) {
          const int bslot = it % SB;
          const int g0 = ih * GH, gc_h = min(GH, KG - g0);
          bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
          const uint32_t bs = su32(bring + bslot * BSTAGE_H);
          const int pieces = gc_h * 4;
          if (lane < pieces) {
            cp16(bs + lane * (NMAX * 16), xrow + g0 * 32 + lane * 8);
          }
          cp_commit();
          cp_wait<0>();
          proxy_fence();
          __syncwarp();
          if (lane == 0) bar_arrive(bfull + 8 * bslot);
        }
      } else {
        __syncwarp();
        for (int n = lane; n < ue.cnt; n += 32) {
          const int m = __ldg(members + ue.first + n);
          xrows[n] = (GATED && slots) ? m / slots : m;
        }
        __syncwarp();
        for (int ih = 0; ih < nst_h; ++ih, ++it) {
          const int bslot = it % SB;
          const int g0 = ih * GH, gc_h = min(GH, KG - g0);
          bar_wait(bempty + 8 * bslot, ((it / SB) & 1) ^ 1);
          const uint32_t bs = su32(bring + bslot * BSTAGE_H);
          const int pieces = gc_h * 4, total = ue.cnt * pieces;
          for (int id = lane; id < total; id += 32) {
            const int n = id / pieces, c = id - n * pieces;
            cp16(bs + c * (NMAX * 16) + (n >> 3) * 128 + (n & 7) * 16,
                 X + (size_t)xrows[n] * x_stride + g0 * 32 + c * 8);
          }
          cp_commit();
          cp_wait<0>();
          proxy_fence();
          __syncwarp();
          if (lane == 0) bar_arrive(bfull + 8 * bslot);
        }
      }
    }
  } else {  // V25_MMAW
    int it = 0, seq = 0;
    for (;;) {
      const UEntryV25 ue = next_u_v25<UQ>(u_ring, ufull, seq);
      if (ue.u >= units) break;
      if (ue.cnt <= 0) continue;
      const uint32_t nm = (uint32_t)max(16, (ue.cnt + 15) & ~15);
      const uint32_t idesc = idesc_bf16(nm, 24);
      for (int ih = 0; ih < nst_h; ++ih, ++it) {
        const int bslot = it % SB, abuf = it % NA, db = it % ND_H;
        const int gc_h = min(GH, KG - ih * GH);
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

  tc_before();
  __syncthreads();
  if (warp == V25_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TMEM_COLS_V25);
  }
  finish_dyn_ctr(dyn_ctr);
#else
  (void)X; (void)x_stride; (void)slots; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)items; (void)counts; (void)members; (void)out; (void)N; (void)limit; (void)skip;
  (void)n_items; (void)tmx_w_fp4; (void)dyn_ctr;
  __trap();
#endif
}

}  // namespace tf_thor_v25
