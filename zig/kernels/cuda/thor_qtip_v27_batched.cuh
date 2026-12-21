// AGX Thor (sm_110a, 20 SMs) V27 Track D1 Batched (M_TILE in {4,8,16,32}) QTIP W13 & W2 Kernels.
// Zero `s_W` SMEM in K-loop via direct MMA-A `w4_frag_zbc`, 32-banked 0-conflict `sLUT32`, zero-conflict XOR-swizzled
// `s_X` / `s_I`, and L2-hot pre-rotated `inter_had_h2` for Stage-2 W2 (0 redundant FWHT-64 across 16 CTAs).
#pragma once
#include "thor_qtip_v27_common.cuh"

namespace tf_thor_qtip_v27 {

template <int TAG, int M_TILE>
__device__ __forceinline__ void moe_qtip_w13_v27_impl(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W13_q, const __half* __restrict__ W13_rs,
    const uint32_t* __restrict__ d_lut256, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    float* __restrict__ inter_out, float* __restrict__ inter_amax, int32_t slots
) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= ld_cg_i32(counts)) return;
    const int e = ld_cg_i32(items + 3 * it + 0);
    const int off_base = ld_cg_i32(items + 3 * it + 1);
    const int cnt = ld_cg_i32(items + 3 * it + 2);
    if (e < 0 || e >= 256 || cnt <= 0) return;

    const int n_blk = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int kwid = tid >> 5;
    const int lane = tid & 31;

    constexpr int MAX_B = (TAG == W22_TAG) ? 7 : TAG;
    constexpr int X_ROWS = (M_TILE < 8) ? 8 : M_TILE;
    constexpr int NG = X_ROWS / 8;

    alignas(16) __shared__ uint32_t sLUT32[256 * 32];
    __shared__ int s_toks[X_ROWS];
    alignas(16) __shared__ __half2 s_X[4][X_ROWS][16];
    __shared__ uint4 s_B[4][4 * MAX_B];
    __shared__ float s_red[4][8][32];

    load_lut_w32(sLUT32, d_lut256, tid);

    dispatch_qtip_slab<TAG>(W13_q, e, 32ll * 128ll * 2ll, [&](auto k_tag, const uint4* q_exp) {
        constexpr int B = decltype(k_tag)::value;
        constexpr int U4_PAIR = 2 * B;
        constexpr int BURST_U4 = 2 * U4_PAIR;
        constexpr int WORDS_TILE = 4 * B;
        const uint4* w_ptr = q_exp + (static_cast<int64_t>(n_blk) * 128 + kwid * 32) * U4_PAIR;
        const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[kwid][0]);

        if (cnt == 1) {
            __syncthreads();
            const int pair = ld_cg_i32(members + off_base);
            const int tok = pair / slots;
            const __half2* px = X_had_h2 + static_cast<int64_t>(tok) * 1024;
            const int r_in_tile = lane & 15;
            const int tile_half = lane >> 4;
            float acc = 0.0f;
            uint4 pref = (lane < BURST_U4) ? ld_cs_u4(w_ptr + lane) : make_uint4(0, 0, 0, 0);
            #pragma unroll 1
            for (int burst = 0; burst < 16; ++burst) {
                const int k0 = kwid * 32 + burst * 2;
                if (lane < BURST_U4) s_B[kwid][lane] = pref;
                if (burst + 1 < 16 && lane < BURST_U4) pref = ld_cs_u4(w_ptr + (burst + 1) * BURST_U4 + lane);
                if (lane < 16) s_X[kwid][0][lane] = px[k0 * 8 + lane];
                __syncwarp();
                const __half2* sx = &s_X[kwid][0][0];
                acc += w4_dot_zbc<B>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT32, lane, sx);
                acc += w4_dot_zbc<B>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT32, lane, sx + 8);
                __syncwarp();
            }
            s_red[kwid][0][lane] = acc;
            __syncthreads();
            if (kwid == 0) {
                const float rs = __half2float(W13_rs[(static_cast<int64_t>(e) * 32 + n_blk) * 32 + lane]);
                const float val = (s_red[0][0][lane] + s_red[1][0][lane] + s_red[2][0][lane] + s_red[3][0][lane]) * rs * X_sc[tok];
                const float partner = __shfl_xor_sync(0xffffffffu, val, 16);
                const float y = (lane < 16) ? (silu_f32(val) * partner) : 0.0f;
                if (lane < 16) inter_out[static_cast<int64_t>(off_base) * 512 + n_blk * 16 + lane] = y;
                if (inter_amax) {
                    float am = fabsf(y);
                    #pragma unroll
                    for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    if (lane == 0) atomic_max_pos_f32(&inter_amax[off_base], am);
                }
            }
            return;
        }

        const int nc = (cnt < M_TILE) ? cnt : M_TILE;
        const bool keep_l2 = (M_TILE >= 16 && nc >= 16);
        uint4 pref = (lane < BURST_U4) ? (keep_l2 ? ld_ca_u4(w_ptr + lane) : ld_cs_u4(w_ptr + lane)) : make_uint4(0, 0, 0, 0);
        if (tid < nc) s_toks[tid] = ld_cg_i32(members + off_base + tid) / slots;
        __syncthreads();

        const __half2* X_had_w = X_had_h2 + kwid * 256;
        const int xb_r = lane & 7;
        const int xb_c0 = (((lane >> 3) & 1) ^ (xb_r >> 1)) * 4;
        const int xb_c1 = ((((lane >> 3) & 1) + 2) ^ (xb_r >> 1)) * 4;

        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        #pragma unroll 1
        for (int burst = 0; burst < 16; ++burst) {
            const int x_off = burst * 16;
            if (lane < BURST_U4) s_B[kwid][lane] = pref;
            if (burst + 1 < 16 && lane < BURST_U4) {
                pref = keep_l2 ? ld_ca_u4(w_ptr + (burst + 1) * BURST_U4 + lane)
                               : ld_cs_u4(w_ptr + (burst + 1) * BURST_U4 + lane);
            }
            {
                const int m = lane >> 2;
                const int c4 = lane & 3;
                const int dst_c4 = c4 ^ (m >> 1);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        const int mg = g * 8 + m;
                        uint4 xv = (mg < nc)
                            ? reinterpret_cast<const uint4*>(X_had_w + static_cast<int64_t>(s_toks[mg]) * 1024 + x_off)[c4]
                            : make_uint4(0, 0, 0, 0);
                        reinterpret_cast<uint4*>(s_X[kwid][mg])[dst_c4] = xv;
                    }
                }
            }
            __syncwarp();

            #pragma unroll
            for (int lk = 0; lk < 2; ++lk) {
                const int xcol = (lk == 0) ? xb_c0 : xb_c1;
                uint32_t a0, a1, a2, a3, b0, b1;
                w4_frag_zbc<B>(a0, a1, a2, a3, my_sB + (2 * lk + 0) * WORDS_TILE, sLUT32, lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xcol]);
                        mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                w4_frag_zbc<B>(a0, a1, a2, a3, my_sB + (2 * lk + 1) * WORDS_TILE, sLUT32, lane);
                #pragma unroll
                for (int g = 0; g < NG; ++g) {
                    if (g == 0 || nc > g * 8) {
                        ldmatrix_x2(b0, b1, &s_X[kwid][g * 8 + xb_r][xcol]);
                        mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            __syncwarp();
        }

        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const int64_t rs_base = (static_cast<int64_t>(e) * 32 + n_blk) * 32;
        auto emit_row = [&](int m_off, int cr) {
            const float rs = __half2float(W13_rs[rs_base + lane]);
            const float xsc = X_sc[s_toks[m_off + cr]];
            const float val = (s_red[0][cr][lane] + s_red[1][cr][lane] +
                               s_red[2][cr][lane] + s_red[3][cr][lane]) * rs * xsc;
            const float partner = __shfl_xor_sync(0xffffffffu, val, 16);
            const float y = (lane < 16) ? (silu_f32(val) * partner) : 0.0f;
            if (lane < 16) inter_out[static_cast<int64_t>(off_base + m_off + cr) * 512 + n_blk * 16 + lane] = y;
            if (inter_amax) {
                float am = fabsf(y);
                #pragma unroll
                for (int o = 8; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                if (lane == 0) atomic_max_pos_f32(&inter_amax[off_base + m_off + cr], am);
            }
        };
        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            __syncthreads();
            s_red[kwid][t4 * 2 + 0][gid]      = r0_0; s_red[kwid][t4 * 2 + 1][gid]      = r0_1;
            s_red[kwid][t4 * 2 + 0][gid + 8]  = r0_2; s_red[kwid][t4 * 2 + 1][gid + 8]  = r0_3;
            s_red[kwid][t4 * 2 + 0][gid + 16] = r1_0; s_red[kwid][t4 * 2 + 1][gid + 16] = r1_1;
            s_red[kwid][t4 * 2 + 0][gid + 24] = r1_2; s_red[kwid][t4 * 2 + 1][gid + 24] = r1_3;
            __syncthreads();
            if (kwid < m_cnt) emit_row(m_off, kwid);
            if (kwid + 4 < m_cnt) emit_row(m_off, kwid + 4);
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int rem = nc - g * 8;
                flush_8(g * 8, (rem < 8) ? rem : 8,
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
    });
}

template <int TAG, int M_TILE>
__device__ __forceinline__ void moe_qtip_w2_v27_impl(
    const __half2* __restrict__ inter_had_h2, const float* __restrict__ inter_amax,
    const uint4* __restrict__ W2_q, const __half* __restrict__ W2_rs,
    const uint32_t* __restrict__ d_lut256, const int32_t* __restrict__ items,
    const int32_t* __restrict__ counts, const int32_t* __restrict__ members,
    float* __restrict__ y_out
) {
    const int it = static_cast<int>(blockIdx.y);
    if (it >= ld_cg_i32(counts)) return;
    const int e = ld_cg_i32(items + 3 * it + 0);
    const int off_base = ld_cg_i32(items + 3 * it + 1);
    const int cnt = ld_cg_i32(items + 3 * it + 2);
    if (e < 0 || e >= 256 || cnt <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const int h = h_blk * 32 + lane;

    constexpr int MAX_B = (TAG == W22_TAG) ? 7 : TAG;
    constexpr int X_ROWS = (M_TILE < 8) ? 8 : M_TILE;
    constexpr int NG = X_ROWS / 8;

    alignas(16) __shared__ uint32_t sLUT32[256 * 32];
    alignas(16) __shared__ __half2 s_I[X_ROWS][64];
    __shared__ float s_Isc[X_ROWS];
    __shared__ int s_pairs[X_ROWS];
    __shared__ uint4 s_B[4][4 * MAX_B];
    __shared__ float s_out[4][8][32];

    load_lut_w32(sLUT32, d_lut256, tid);

    dispatch_qtip_slab<TAG>(W2_q, e, 64ll * 32ll * 2ll, [&](auto k_tag, const uint4* q_exp) {
        constexpr int B = decltype(k_tag)::value;
        constexpr int U4_PAIR = 2 * B;
        constexpr int BURST_U4 = 2 * U4_PAIR;
        constexpr int WORDS_TILE = 4 * B;
        const uint4* w_ptr = q_exp + static_cast<int64_t>(h_blk) * 32 * U4_PAIR;
        const uint32_t* my_sB = reinterpret_cast<const uint32_t*>(&s_B[wid][0]);

        if (cnt == 1) {
            uint4 pref = (lane < BURST_U4) ? ld_cs_u4(w_ptr + lane) : make_uint4(0, 0, 0, 0);
            __syncthreads();
            const uint4* src_u4 = reinterpret_cast<const uint4*>(inter_had_h2 + static_cast<int64_t>(off_base) * 256);
            const float sc = fmaxf(ld_cg_f32(inter_amax + off_base) * (1.0f / 256.0f), 1e-6f);
            const int r_in_tile = lane & 15;
            const int tile_half = lane >> 4;
            float acc = 0.0f;
            #pragma unroll 1
            for (int kt = 0; kt < 4; ++kt) {
                if (tid < 16) reinterpret_cast<uint4*>(s_I[0])[tid] = src_u4[kt * 16 + tid];
                __syncthreads();
                const int b_base = kt * 4;
                #pragma unroll 1
                for (int b_loc = 0; b_loc < 4; ++b_loc) {
                    if (lane < BURST_U4) s_B[wid][lane] = pref;
                    const int nb = b_base + b_loc + 1;
                    if (nb < 16 && lane < BURST_U4) pref = ld_cs_u4(w_ptr + static_cast<int64_t>(nb) * BURST_U4 + lane);
                    __syncwarp();
                    acc += w4_dot_zbc<B>(my_sB + tile_half * WORDS_TILE, r_in_tile, sLUT32, lane, &s_I[0][b_loc * 16]);
                    acc += w4_dot_zbc<B>(my_sB + (2 + tile_half) * WORDS_TILE, r_in_tile, sLUT32, lane, &s_I[0][b_loc * 16 + 8]);
                    __syncwarp();
                }
                if (kt + 1 < 4) __syncthreads();
            }
            const int pair = ld_cg_i32(members + off_base);
            const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
            y_out[static_cast<int64_t>(pair) * 2048 + h] = acc * row_sc * sc;
            return;
        }

        const int nc = (cnt < M_TILE) ? cnt : M_TILE;
        const bool keep_l2 = (M_TILE >= 16 && nc >= 16);
        uint4 pref = (lane < BURST_U4) ? (keep_l2 ? ld_ca_u4(w_ptr + lane) : ld_cs_u4(w_ptr + lane)) : make_uint4(0, 0, 0, 0);
        if (tid < X_ROWS) {
            if (tid < nc) {
                s_pairs[tid] = ld_cg_i32(members + off_base + tid);
                s_Isc[tid] = fmaxf(ld_cg_f32(inter_amax + off_base + tid) * (1.0f / 256.0f), 1e-6f);
            } else {
                s_pairs[tid] = 0;
                s_Isc[tid] = 1.0f;
            }
        }
        __syncthreads();

        const int xb_r = lane & 7;
        const int half_b = (lane >> 3) & 1;
        const int pad_c = ((nc + 7) & ~7) < X_ROWS ? ((nc + 7) & ~7) : X_ROWS;

        float acc0[NG][4];
        float acc1[NG][4];
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            acc0[g][0] = 0.0f; acc0[g][1] = 0.0f; acc0[g][2] = 0.0f; acc0[g][3] = 0.0f;
            acc1[g][0] = 0.0f; acc1[g][1] = 0.0f; acc1[g][2] = 0.0f; acc1[g][3] = 0.0f;
        }

        const int r_step = tid >> 4;
        const int c4_col = tid & 15;
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            for (int r0 = 0; r0 < pad_c; r0 += 8) {
                const int m = r0 + r_step;
                if (m < pad_c) {
                    const uint4 v = (m < nc)
                        ? reinterpret_cast<const uint4*>(inter_had_h2 + static_cast<int64_t>(off_base + m) * 256)[kt * 16 + c4_col]
                        : make_uint4(0, 0, 0, 0);
                    const int phys_c4 = (c4_col & 8) | ((c4_col & 7) ^ (m & 7));
                    reinterpret_cast<uint4*>(s_I[m])[phys_c4] = v;
                }
            }
            __syncthreads();

            const int b_base = kt * 4;
            #pragma unroll 1
            for (int b_loc = 0; b_loc < 4; ++b_loc) {
                if (lane < BURST_U4) s_B[wid][lane] = pref;
                const int nb = b_base + b_loc + 1;
                if (nb < 16 && lane < BURST_U4) {
                    pref = keep_l2 ? ld_ca_u4(w_ptr + static_cast<int64_t>(nb) * BURST_U4 + lane)
                                   : ld_cs_u4(w_ptr + static_cast<int64_t>(nb) * BURST_U4 + lane);
                }
                __syncwarp();

                #pragma unroll
                for (int lk = 0; lk < 2; ++lk) {
                    const int log_c4 = b_loc * 4 + lk * 2 + half_b;
                    const int phys_c4 = (log_c4 & 8) | ((log_c4 & 7) ^ xb_r);
                    uint32_t a0, a1, a2, a3, b0, b1;
                    w4_frag_zbc<B>(a0, a1, a2, a3, my_sB + (2 * lk + 0) * WORDS_TILE, sLUT32, lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &reinterpret_cast<const uint4*>(s_I[g * 8 + xb_r])[phys_c4]);
                            mma_m16n8k16_f32_f16(acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                    w4_frag_zbc<B>(a0, a1, a2, a3, my_sB + (2 * lk + 1) * WORDS_TILE, sLUT32, lane);
                    #pragma unroll
                    for (int g = 0; g < NG; ++g) {
                        if (g == 0 || nc > g * 8) {
                            ldmatrix_x2(b0, b1, &reinterpret_cast<const uint4*>(s_I[g * 8 + xb_r])[phys_c4]);
                            mma_m16n8k16_f32_f16(acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }
                __syncwarp();
            }
            if (kt + 1 < 4) __syncthreads();
        }

        const int gid = lane >> 2;
        const int t4 = lane & 3;
        const float row_sc = __half2float(W2_rs[static_cast<int64_t>(e) * 2048 + h]);
        auto flush_8 = [&](int m_off, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            s_out[wid][t4 * 2 + 0][gid]      = r0_0; s_out[wid][t4 * 2 + 1][gid]      = r0_1;
            s_out[wid][t4 * 2 + 0][gid + 8]  = r0_2; s_out[wid][t4 * 2 + 1][gid + 8]  = r0_3;
            s_out[wid][t4 * 2 + 0][gid + 16] = r1_0; s_out[wid][t4 * 2 + 1][gid + 16] = r1_1;
            s_out[wid][t4 * 2 + 0][gid + 24] = r1_2; s_out[wid][t4 * 2 + 1][gid + 24] = r1_3;
            __syncwarp();
            for (int c = 0; c < m_cnt; ++c) {
                const int pair = s_pairs[m_off + c];
                y_out[static_cast<int64_t>(pair) * 2048 + h] = s_out[wid][c][lane] * row_sc * s_Isc[m_off + c];
            }
        };
        #pragma unroll
        for (int g = 0; g < NG; ++g) {
            if (g == 0 || nc > g * 8) {
                const int rem = nc - g * 8;
                flush_8(g * 8, (rem < 8) ? rem : 8,
                        acc0[g][0], acc0[g][1], acc0[g][2], acc0[g][3],
                        acc1[g][0], acc1[g][1], acc1[g][2], acc1[g][3]);
            }
        }
    });
}

}  // namespace tf_thor_qtip_v27
