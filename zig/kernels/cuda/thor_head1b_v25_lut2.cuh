// Thor (sm_110a) V25 Wave-2 Target 1 (`TF_THOR_V25_HEAD1B_LUT=2`, default OFF):
//   - M=1 (`tf_thor_head1b_stage1_m1_v25_lut2_k`): `__launch_bounds__(128, 12)` (`REG:40`, single 240-CTA wave),
//     1-step Hot-3b prefetch + 2-step Cold-1b prefetch + unrolled uint4 LOP3+HADD2.
//   - 2<=M<=4 dispatches to certified bit-exact `tf_thor_head1b_stage1_m4_v25_lut_k` (`LUT=1`).
#pragma once

namespace thor_head1b_v25_lut2 {

using namespace thor_head1b;
using namespace thor_head1b_v25;

__device__ __forceinline__ void stage1_m1_v25_lut2_impl(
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
    constexpr int WARPS = 4;
    constexpr int BLOCK = WARPS * 32;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    uint4 (*s_X)[256] = reinterpret_cast<uint4 (*)[256]>(smem_raw);
    uint64_t (*s_wtop)[1][32] = reinterpret_cast<uint64_t (*)[1][32]>(smem_raw + 4096u);
    __shared__ float s_xsc0;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) s_xsc0 = (M >= 1 && X_sc != nullptr) ? X_sc[0] : 1.0f;
    for (int idx = tid; idx < 256; idx += BLOCK) {
        s_X[0][idx] = (M >= 1) ? reinterpret_cast<const uint4*>(X_had_h2)[idx] : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    uint64_t reg_top0 = 0ULL;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + WARPS - 1) / WARPS;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + WARPS - 1) / WARPS;
    const uint64_t pol = head1b_evict_first_pol();

    auto flush_row = [&](uint32_t vgid, float row_sc, float acc0) {
        const uint64_t pkt = pack_max_val_id(acc0 * row_sc * s_xsc0, vgid);
        const uint64_t cur_min = __shfl_sync(0xffffffffu, reg_top0, 31);
        if (!__any_sync(0xffffffffu, pkt > cur_min)) return;
        const uint64_t inc = warp_bitonic_desc32(pkt, lane);
        reg_top0 = warp_merge_top32_desc(reg_top0, inc, lane);
        __syncwarp();
    };

    const __half2 hm01 = __floats2half2_rn(0.24509f, 0.75601f);
    const __half2 hm23 = __floats2half2_rn(1.34391f, 2.15195f);
    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&hm01);
    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&hm23);
    const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);

#pragma unroll 1
    for (int t_idx = static_cast<int>(blockIdx.x); t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * WARPS + wid;
        if (h_vblk >= hot_total_vblk) continue;
        const int64_t qb = static_cast<int64_t>(h_vblk) * N_SG128 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * N_SG128 * 32;
        float acc0 = 0.0f;

        uint4 q0 = ld_ef_u4(W_q3_hot + qb + lane, pol);
        uint4 q1 = ld_ef_u4(W_q3_hot + qb + 32 + lane, pol);
        uint4 q2 = ld_ef_u4(W_q3_hot + qb + 64 + lane, pol);
        uint32_t sp = ld_ef_u32(W_s3_hot + sb + lane, pol);

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            __half2 sc01, sc23;
            decode_fp8x4_h2(sp, sc01, sc23);
            const float2 sf01 = __half22float2(sc01);
            const float2 sf23 = __half22float2(sc23);
            const bool has_next = (sg + 1 < N_SG128);
            const int64_t qoff_n = qb + static_cast<int64_t>(sg + 1) * 96 + lane;

            auto run_g4 = [&](uint32_t u0, uint32_t u1, uint32_t u2, float sc_f, int xc) {
                __half2 ga = hzero;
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
                    const uint4 xv = s_X[0][xc + k];
                    ga = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), ga);
                    ga = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), ga);
                    ga = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), ga);
                    ga = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), ga);
                }
                const float2 gf = __half22float2(ga);
                acc0 = __fmaf_rn(gf.x + gf.y, sc_f, acc0);
            };
            const int sg_xc = sg * 16;
            run_g4(q0.x, q0.y, q0.z, sf01.x, sg_xc + 0);
            const uint32_t q0w = q0.w;
            q0 = has_next ? ld_ef_u4(W_q3_hot + qoff_n + 0 * 32, pol) : make_uint4(0u, 0u, 0u, 0u);
            run_g4(q0w, q1.x, q1.y, sf01.y, sg_xc + 4);
            const uint32_t q1z = q1.z, q1w = q1.w;
            q1 = has_next ? ld_ef_u4(W_q3_hot + qoff_n + 1 * 32, pol) : make_uint4(0u, 0u, 0u, 0u);
            run_g4(q1z, q1w, q2.x, sf23.x, sg_xc + 8);
            const uint32_t q2y = q2.y, q2z = q2.z, q2w = q2.w;
            q2 = has_next ? ld_ef_u4(W_q3_hot + qoff_n + 2 * 32, pol) : make_uint4(0u, 0u, 0u, 0u);
            sp = has_next ? ld_ef_u32(W_s3_hot + sb + static_cast<int64_t>(sg + 1) * 32 + lane, pol) : 0u;
            run_g4(q2y, q2z, q2w, sf23.y, sg_xc + 12);
        }
        const uint32_t vgid = static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]);
        flush_row(vgid, ws2_3b, acc0);
    }

    const int c_start = (static_cast<int>(blockIdx.x) + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * WARPS + wid;
        if (c_vblk >= cold_vblk) continue;
        const int64_t qb = static_cast<int64_t>(c_vblk) * N_SG128 * 32;
        float acc0 = 0.0f;

        uint4 q0 = ld_ef_u4(W_q1 + qb + lane, pol);
        uint4 q1 = ld_ef_u4(W_q1 + qb + 32 + lane, pol);
#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 q2 = make_uint4(0u, 0u, 0u, 0u);
            if (sg + 2 < N_SG128) q2 = ld_ef_u4(W_q1 + qb + static_cast<int64_t>(sg + 2) * 32 + lane, pol);
            const int sg_c = sg * 16;
            __half2 h0, h1, h2, h3;
            auto accum_u32 = [&](uint32_t u, int base_xc) {
                u1_accum4_v25(u & 0xFFu, s_X[0][base_xc + 0], h0, h1, h2, h3);
                u1_accum4_v25(__byte_perm(u, 0u, 0x4441u), s_X[0][base_xc + 1], h0, h1, h2, h3);
                u1_accum4_v25(__byte_perm(u, 0u, 0x4442u), s_X[0][base_xc + 2], h0, h1, h2, h3);
                u1_accum4_v25(u >> 24, s_X[0][base_xc + 3], h0, h1, h2, h3);
            };
            {
                const uint32_t u = q0.x;
                u1_init4_v25(u & 0xFFu, s_X[0][sg_c + 0], h0, h1, h2, h3);
                u1_accum4_v25(__byte_perm(u, 0u, 0x4441u), s_X[0][sg_c + 1], h0, h1, h2, h3);
                u1_accum4_v25(__byte_perm(u, 0u, 0x4442u), s_X[0][sg_c + 2], h0, h1, h2, h3);
                u1_accum4_v25(u >> 24, s_X[0][sg_c + 3], h0, h1, h2, h3);
            }
            accum_u32(q0.y, sg_c + 4);
            accum_u32(q0.z, sg_c + 8);
            accum_u32(q0.w, sg_c + 12);
            const __half2 hsum = __hadd2(__hadd2(h0, h1), __hadd2(h2, h3));
            const float2 gf = __half22float2(hsum);
            acc0 += gf.x + gf.y;
            q0 = q1;
            q1 = q2;
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = static_cast<uint32_t>(W_cold_ids[c_row]);
        const float row_sc = __half2float(W_rs1[c_row]);
        flush_row(vgid, row_sc, acc0);
    }

    s_wtop[wid][0][lane] = reg_top0;
    __syncthreads();
    if (wid == 0 && M >= 1) {
        uint64_t top = s_wtop[0][0][lane];
        top = warp_merge_top32_desc(top, s_wtop[1][0][lane], lane);
        top = warp_merge_top32_desc(top, s_wtop[2][0][lane], lane);
        top = warp_merge_top32_desc(top, s_wtop[3][0][lane], lane);
        cta_top32[static_cast<int64_t>(blockIdx.x) * 32 + lane] = top;
    }
}

}  // namespace thor_head1b_v25_lut2

extern "C" __global__ void __launch_bounds__(128, 12) tf_thor_head1b_stage1_m1_v25_lut2_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot, const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1, const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b_v25_lut2::stage1_m1_v25_lut2_impl(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}
