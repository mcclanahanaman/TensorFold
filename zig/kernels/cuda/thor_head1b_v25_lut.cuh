// Thor (sm_110a) V25 Worker A4 (`TF_THOR_V25_HEAD1B_LUT=1`, default OFF):
//   Register-ALU & IMAD+LOP3 LUT Stage-1 for M=1 and M<=4 (0 SMEM bank conflicts, 0 B spills).
//   Replaces 28-inst/byte bit-by-bit u1_accum4 with 12-inst/byte IMAD+LOP3(0x78)+HADD2 and 4x ILP accumulators,
//   and replaces 16-inst unpack_u3_prmt + codes[4] with 8-inst IMAD+PRMT+LOP3 + funnelshift.
//   Coarse Stage-1 only; Stage-2 exact BF16 top-128 refinement stays 100% untouched.
#pragma once

namespace thor_head1b_v25 {

using namespace thor_head1b;

__device__ __forceinline__ uint32_t lop3_xor_mask_v25(uint32_t xv, uint32_t t, uint32_t mask) {
    uint32_t r;
    // 0x78 = A ^ (B & C)
    asm("lop3.b32 %0, %1, %2, %3, 0x78;\n" : "=r"(r) : "r"(xv), "r"(t), "r"(mask));
    return r;
}

__device__ __forceinline__ __half2 unpack_u3_lut_v25(uint32_t code6, uint32_t m01, uint32_t m23) {
    const uint32_t i0 = code6 & 3u;
    const uint32_t i1 = (code6 >> 3) & 3u;
    const uint32_t sel = 0x1010u + i0 * 0x22u + i1 * 0x2200u;
    const uint32_t w_uns = __byte_perm(m01, m23, sel);
    const uint32_t sgn = (code6 & 0x24u) * 0x04002000u;
    const uint32_t w = lop3_xor_mask_v25(w_uns, sgn, 0x80008000u);
    return *reinterpret_cast<const __half2*>(&w);
}

__device__ __forceinline__ void u1_init4_v25(
    uint32_t u8, const uint4& xv, __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
    constexpr uint32_t SMASK = 0x80008000u;
    const uint32_t x0 = lop3_xor_mask_v25(xv.x, u8 * 0x40008000u, SMASK);
    const uint32_t x1 = lop3_xor_mask_v25(xv.y, u8 * 0x10002000u, SMASK);
    const uint32_t x2 = lop3_xor_mask_v25(xv.z, u8 * 0x04000800u, SMASK);
    const uint32_t x3 = lop3_xor_mask_v25(xv.w, u8 * 0x01000200u, SMASK);
    h0 = *reinterpret_cast<const __half2*>(&x0);
    h1 = *reinterpret_cast<const __half2*>(&x1);
    h2 = *reinterpret_cast<const __half2*>(&x2);
    h3 = *reinterpret_cast<const __half2*>(&x3);
}

__device__ __forceinline__ void u1_accum4_v25(
    uint32_t u8, const uint4& xv, __half2& h0, __half2& h1, __half2& h2, __half2& h3
) {
    constexpr uint32_t SMASK = 0x80008000u;
    const uint32_t x0 = lop3_xor_mask_v25(xv.x, u8 * 0x40008000u, SMASK);
    const uint32_t x1 = lop3_xor_mask_v25(xv.y, u8 * 0x10002000u, SMASK);
    const uint32_t x2 = lop3_xor_mask_v25(xv.z, u8 * 0x04000800u, SMASK);
    const uint32_t x3 = lop3_xor_mask_v25(xv.w, u8 * 0x01000200u, SMASK);
    h0 = __hadd2(h0, *reinterpret_cast<const __half2*>(&x0));
    h1 = __hadd2(h1, *reinterpret_cast<const __half2*>(&x1));
    h2 = __hadd2(h2, *reinterpret_cast<const __half2*>(&x2));
    h3 = __hadd2(h3, *reinterpret_cast<const __half2*>(&x3));
}

template <int M_CAP>
__device__ __forceinline__ void stage1_v25_lut_impl(
    const __half2* __restrict__ X_had_h2,
    const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot,
    const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1,
    const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32,
    int M, int V_r
) {
    static_assert(M_CAP == 1 || M_CAP == 4);
    constexpr int WARPS = 4;
    constexpr int BLOCK = WARPS * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint4 (*s_X)[256] = reinterpret_cast<uint4 (*)[256]>(smem_raw);
    uint64_t (*s_wtop)[M_CAP][32] = reinterpret_cast<uint64_t (*)[M_CAP][32]>(
        smem_raw + static_cast<size_t>(M_CAP) * 1024u * 4u);
    __shared__ uint64_t s_wmin[WARPS][M_CAP];
    __shared__ float s_xsc[M_CAP];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid < M_CAP) s_xsc[tid] = (tid < M && X_sc != nullptr) ? X_sc[tid] : 1.0f;
    if (lane < M_CAP) s_wmin[wid][lane] = 0ULL;
    if constexpr (M_CAP > 1) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) s_wtop[wid][m][lane] = 0ULL;
    }

    for (int idx = tid; idx < M_CAP * 256; idx += BLOCK) {
        const int m = idx >> 8;
        const int c = idx & 255;
        s_X[m][c] = (m < M)
            ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024)[c]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint64_t reg_top0 = 0ULL;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + WARPS - 1) / WARPS;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + WARPS - 1) / WARPS;
    const uint64_t pol = head1b_evict_first_pol();
    const int m_eff = (M_CAP == 1) ? 1 : min(M_CAP, M);

    auto flush_row = [&](uint32_t vgid, float row_sc, const float (&acc)[M_CAP]) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m >= m_eff) break;
            const uint64_t pkt = pack_max_val_id(acc[m] * row_sc * s_xsc[m], vgid);
            if (!__any_sync(0xffffffffu, pkt > s_wmin[wid][m])) continue;
            const uint64_t inc = warp_bitonic_desc32(pkt, lane);
            if constexpr (M_CAP == 1) {
                reg_top0 = warp_merge_top32_desc(reg_top0, inc, lane);
                if (lane == 31) s_wmin[wid][0] = reg_top0;
            } else {
                const uint64_t cur = warp_merge_top32_desc(s_wtop[wid][m][lane], inc, lane);
                s_wtop[wid][m][lane] = cur;
                if (lane == 31) s_wmin[wid][m] = cur;
            }
            __syncwarp();
        }
    };

    const __half2 hm01 = __floats2half2_rn(0.24509f, 0.75601f);
    const __half2 hm23 = __floats2half2_rn(1.34391f, 2.15195f);
    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&hm01);
    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&hm23);
    const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);

    // Tier 1: Hot Vocab (3-bit)
#pragma unroll 1
    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * WARPS + wid;
        if (h_vblk >= hot_total_vblk) continue;
        const int64_t qb = static_cast<int64_t>(h_vblk) * N_SG128 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * N_SG128 * 32;

        float acc[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
            const uint4 q0 = ld_ef_u4(W_q3_hot + qoff + 0 * 32, pol);
            const uint4 q1 = ld_ef_u4(W_q3_hot + qoff + 1 * 32, pol);
            const uint4 q2 = ld_ef_u4(W_q3_hot + qoff + 2 * 32, pol);
            const uint32_t sp = ld_ef_u32(W_s3_hot + sb + static_cast<int64_t>(sg) * 32 + lane, pol);
            __half2 sc01, sc23;
            decode_fp8x4_h2(sp, sc01, sc23);
            const float2 sf01 = __half22float2(sc01);
            const float2 sf23 = __half22float2(sc23);

#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u0, u1, u2;
                float sc_f;
                if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; sc_f = sf01.x; }
                else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; sc_f = sf01.y; }
                else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; sc_f = sf23.x; }
                else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; sc_f = sf23.y; }

                __half2 ga[M_CAP];
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) ga[m] = hzero;

                const int xc = sg * 16 + g4 * 4;
                const uint32_t p15 = ((u0 >> 30) | ((u2 >> 28) & 4u)) | (((u1 >> 30) | ((u2 >> 29) & 4u)) << 3);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ck =
                        (k == 0) ? u0 :
                        (k == 1) ? (((u0 >> 24) & 63u) | (u1 << 6)) :
                        (k == 2) ? (((u1 >> 18) & 0xFFFu) | (u2 << 12)) :
                                   (((u2 >> 12) & 0x3FFFFu) | (p15 << 18));
                    const __half2 w0 = unpack_u3_lut_v25(ck & 63u, m01, m23);
                    const __half2 w1 = unpack_u3_lut_v25((ck >> 6) & 63u, m01, m23);
                    const __half2 w2 = unpack_u3_lut_v25((ck >> 12) & 63u, m01, m23);
                    const __half2 w3 = unpack_u3_lut_v25((ck >> 18) & 63u, m01, m23);
#pragma unroll
                    for (int m = 0; m < M_CAP; ++m) {
                        const uint4 xv = s_X[m][xc + k];
                        ga[m] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), ga[m]);
                        ga[m] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), ga[m]);
                        ga[m] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), ga[m]);
                        ga[m] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), ga[m]);
                    }
                }
#pragma unroll
                for (int m = 0; m < M_CAP; ++m) {
                    const float2 gf = __half22float2(ga[m]);
                    acc[m] = __fmaf_rn(gf.x + gf.y, sc_f, acc[m]);
                }
            }
        }
        const uint32_t vgid = static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]);
        flush_row(vgid, ws2_3b, acc);
    }

    // Tier 2: Cold Vocab (1.008-bit) — IMAD+LOP3(0x78)+HADD2 with 4-way ILP accumulators
    const int c_start = (static_cast<int>(blockIdx.x) + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * WARPS + wid;
        if (c_vblk >= cold_vblk) continue;
        const int64_t qb = static_cast<int64_t>(c_vblk) * N_SG128 * 32;

        float acc[M_CAP];
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        uint4 q0 = ld_ef_u4(W_q1 + qb + lane, pol);
#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 nq0 = make_uint4(0u, 0u, 0u, 0u);
            if (sg + 1 < N_SG128) nq0 = ld_ef_u4(W_q1 + qb + static_cast<int64_t>(sg + 1) * 32 + lane, pol);
            const int sg_c = sg * 16;
#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                const int xc = sg_c + g4 * 4;
                const uint32_t b0 = u & 0xFFu;
                const uint32_t b1 = __byte_perm(u, 0u, 0x4441u);
                const uint32_t b2 = __byte_perm(u, 0u, 0x4442u);
                const uint32_t b3 = u >> 24;
                if constexpr (M_CAP == 1) {
                    const uint4 xv0 = s_X[0][xc + 0];
                    const uint4 xv1 = s_X[0][xc + 1];
                    const uint4 xv2 = s_X[0][xc + 2];
                    const uint4 xv3 = s_X[0][xc + 3];
                    __half2 h0, h1, h2, h3;
                    u1_init4_v25(b0, xv0, h0, h1, h2, h3);
                    u1_accum4_v25(b1, xv1, h0, h1, h2, h3);
                    u1_accum4_v25(b2, xv2, h0, h1, h2, h3);
                    u1_accum4_v25(b3, xv3, h0, h1, h2, h3);
                    const __half2 hsum = __hadd2(__hadd2(h0, h1), __hadd2(h2, h3));
                    const float2 gf = __half22float2(hsum);
                    acc[0] += gf.x + gf.y;
                } else {
                    __half2 ha0 = hzero, ha1 = hzero, ha2 = hzero, ha3 = hzero;
                    auto acc_byte = [&](uint32_t u8, int k) {
                        const uint32_t t0 = u8 * 0x40008000u;
                        const uint32_t t1 = u8 * 0x10002000u;
                        const uint32_t t2 = u8 * 0x04000800u;
                        const uint32_t t3 = u8 * 0x01000200u;
                        auto acc_m = [&](int m, __half2& ha) {
                            const uint4 xv = s_X[m][xc + k];
                            const uint32_t x0 = lop3_xor_mask_v25(xv.x, t0, 0x80008000u);
                            const uint32_t x1 = lop3_xor_mask_v25(xv.y, t1, 0x80008000u);
                            const uint32_t x2 = lop3_xor_mask_v25(xv.z, t2, 0x80008000u);
                            const uint32_t x3 = lop3_xor_mask_v25(xv.w, t3, 0x80008000u);
                            const __half2 s01 = __hadd2(*reinterpret_cast<const __half2*>(&x0), *reinterpret_cast<const __half2*>(&x1));
                            const __half2 s23 = __hadd2(*reinterpret_cast<const __half2*>(&x2), *reinterpret_cast<const __half2*>(&x3));
                            ha = __hadd2(ha, __hadd2(s01, s23));
                        };
                        acc_m(0, ha0); acc_m(1, ha1); acc_m(2, ha2); acc_m(3, ha3);
                    };
                    acc_byte(b0, 0);
                    acc_byte(b1, 1);
                    acc_byte(b2, 2);
                    acc_byte(b3, 3);
                    float2 f0 = __half22float2(ha0); acc[0] += f0.x + f0.y;
                    float2 f1 = __half22float2(ha1); acc[1] += f1.x + f1.y;
                    float2 f2 = __half22float2(ha2); acc[2] += f2.x + f2.y;
                    float2 f3 = __half22float2(ha3); acc[3] += f3.x + f3.y;
                }
            }
            q0 = nq0;
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = static_cast<uint32_t>(W_cold_ids[c_row]);
        const float row_sc = __half2float(W_rs1[c_row]);
        flush_row(vgid, row_sc, acc);
    }

    if constexpr (M_CAP == 1) {
        s_wtop[wid][0][lane] = reg_top0;
        __syncthreads();
        if (wid == 0 && M >= 1) {
            uint64_t top = s_wtop[0][0][lane];
            top = warp_merge_top32_desc(top, s_wtop[1][0][lane], lane);
            top = warp_merge_top32_desc(top, s_wtop[2][0][lane], lane);
            top = warp_merge_top32_desc(top, s_wtop[3][0][lane], lane);
            cta_top32[static_cast<int64_t>(blockIdx.x) * 32 + lane] = top;
        }
    } else {
        __syncthreads();
        if (wid < M) {
            uint64_t top = s_wtop[0][wid][lane];
            top = warp_merge_top32_desc(top, s_wtop[1][wid][lane], lane);
            top = warp_merge_top32_desc(top, s_wtop[2][wid][lane], lane);
            top = warp_merge_top32_desc(top, s_wtop[3][wid][lane], lane);
            cta_top32[(static_cast<int64_t>(wid) * CTA_GRID + static_cast<int64_t>(blockIdx.x)) * 32 + lane] = top;
        }
    }
}

}  // namespace thor_head1b_v25
