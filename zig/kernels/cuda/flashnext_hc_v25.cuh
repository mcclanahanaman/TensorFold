// V25 Wave-2 Target 2 (`TF_THOR_V25_HC_FUSE` & `TF_THOR_V25_HC_RHT4_FUSE`, default OFF):
//   1. `fn_hc_dense_mix_v25`: 32-CTA/row (1 warp per 64-col block, D=2048 -> 32 CTAs at M=1 vs 4 CTAs) + optional direct X_ROT.
//   2. `fn_hc_wbn_*_d8_lean_rht4_v25`: fused writeback+norm + direct 128-blk Block-64 RHT into X_ROT (-72 xform_x launches/r).
//   3. `fn_shared_swiglu_rht4_v25`: vectorized shared SwiGLU + direct Block-64 RHT into X_ROT (-36 xform_x launches/r).
// Included at the bottom of `flashnext_hc.cu`. All math preserves exact baseline rounding (0 ULP).
#pragma once

#include "common/rht4.cuh"

namespace fn_hc_v25 {

using namespace fn_hc;

// 32-CTA/row dense_mix (grid=(M, D/64), block=32): each warp owns 64 contiguous columns (2 cols/lane).
// Produces 0-ULP bit-exact MIXED[M, D] and XSM[M, D/32], plus optional X_ROT[M, D] (Block-64 RHT).
extern "C" __global__ void __launch_bounds__(32, 16)
fn_hc_dense_mix_v25(const __nv_bfloat16* __restrict__ UP,
                    const __nv_bfloat16* __restrict__ NORMED,
                    __nv_bfloat16* __restrict__ MIXED,
                    float* __restrict__ XSM,
                    __nv_bfloat16* __restrict__ X_ROT,
                    int D, int SS) {
    __shared__ float ms[64];
    const int r = static_cast<int>(blockIdx.x);
    const int bx = static_cast<int>(blockIdx.y);  // 64-col RHT block index (0..D/64 - 1)
    const int lane = static_cast<int>(threadIdx.x);
    const int d_pair = bx * 64 + lane * 2;
    const long long base = static_cast<long long>(r) * SS * D + d_pair;

    float m0 = 0.0f, m1 = 0.0f;
    if (SS == 4) {
        const uint32_t u0 = *reinterpret_cast<const uint32_t*>(UP + base + 0 * D);
        const uint32_t u1 = *reinterpret_cast<const uint32_t*>(UP + base + 1 * D);
        const uint32_t u2 = *reinterpret_cast<const uint32_t*>(UP + base + 2 * D);
        const uint32_t u3 = *reinterpret_cast<const uint32_t*>(UP + base + 3 * D);
        const uint32_t n0 = *reinterpret_cast<const uint32_t*>(NORMED + base + 0 * D);
        const uint32_t n1 = *reinterpret_cast<const uint32_t*>(NORMED + base + 1 * D);
        const uint32_t n2 = *reinterpret_cast<const uint32_t*>(NORMED + base + 2 * D);
        const uint32_t n3 = *reinterpret_cast<const uint32_t*>(NORMED + base + 3 * D);
        float tot0 = 0.0f, tot1 = 0.0f;
        auto step = [&](uint32_t uv, uint32_t nv) {
            const float u_lo = __uint_as_float(uv << 16);
            const float u_hi = __uint_as_float(uv & 0xFFFF0000u);
            const float n_lo = __uint_as_float(nv << 16);
            const float n_hi = __uint_as_float(nv & 0xFFFF0000u);
            tot0 = __fadd_rn(tot0, rbf(__fmul_rn(bsig(u_lo), n_lo)));
            tot1 = __fadd_rn(tot1, rbf(__fmul_rn(bsig(u_hi), n_hi)));
        };
        step(u0, n0); step(u1, n1); step(u2, n2); step(u3, n3);
        m0 = rbf(__fmul_rn(tot0, 0.25f));
        m1 = rbf(__fmul_rn(tot1, 0.25f));
    } else {
        float tot0 = 0.0f, tot1 = 0.0f;
        for (int s = 0; s < SS; ++s) {
            const uint32_t uv = *reinterpret_cast<const uint32_t*>(UP + base + static_cast<long long>(s) * D);
            const uint32_t nv = *reinterpret_cast<const uint32_t*>(NORMED + base + static_cast<long long>(s) * D);
            const float u_lo = __uint_as_float(uv << 16);
            const float u_hi = __uint_as_float(uv & 0xFFFF0000u);
            const float n_lo = __uint_as_float(nv << 16);
            const float n_hi = __uint_as_float(nv & 0xFFFF0000u);
            tot0 = __fadd_rn(tot0, rbf(__fmul_rn(bsig(u_lo), n_lo)));
            tot1 = __fadd_rn(tot1, rbf(__fmul_rn(bsig(u_hi), n_hi)));
        }
        m0 = rbf(__fdiv_rn(tot0, static_cast<float>(SS)));
        m1 = rbf(__fdiv_rn(tot1, static_cast<float>(SS)));
    }

    const uint32_t raw2 = pack(m0, m1);
    *reinterpret_cast<uint32_t*>(MIXED + static_cast<long long>(r) * D + d_pair) = raw2;

    ms[lane * 2 + 0] = m0;
    ms[lane * 2 + 1] = m1;
    __syncwarp();
    if (lane < 2) {
        float sum = 0.0f;
        const int off = lane * 32;
#pragma unroll
        for (int i = 0; i < 32; ++i) sum = __fadd_rn(sum, ms[off + i]);
        XSM[static_cast<long long>(r) * (D / 32) + bx * 2 + lane] = sum;
    }
    if (X_ROT != nullptr) {
        const uint32_t m0_s = tf_rht4::sign_mask32(static_cast<uint32_t>(bx * 2));
        const uint32_t m1_s = tf_rht4::sign_mask32(static_cast<uint32_t>(bx * 2 + 1));
        const uint32_t smask = (lane < 16) ? m0_s : m1_s;
        const int b0 = (lane & 15) * 2;
        const uint32_t flip0 = ((smask >> b0) & 1u) << 31;
        const uint32_t flip1 = ((smask >> (b0 + 1)) & 1u) << 31;
        const uint32_t out2 = tf_rht4::fwht64_warp32_bf16x2(raw2, flip0, flip1, lane);
        *reinterpret_cast<uint32_t*>(X_ROT + static_cast<long long>(r) * D + d_pair) = out2;
    }
}

// Fused D=2048 S=4 writeback+norm + direct 128-block Block-64 RHT into X_ROT (same bits as hc_wbn_d8_lean + tf_rht4_xform_x).
template <int MODE, bool Y16>
__device__ __forceinline__ void hc_wbn_d8_lean_rht4_impl(
        const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
        const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
        const float* __restrict__ WTS, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
        __nv_bfloat16* __restrict__ X_ROT,
        long long RS, float eps, int TOPK, int SLOTS, int WORLD, int ZERO) {
    constexpr int D = 2048, S = 4, NC = 8;
    __shared__ float slice_pss[NC][S];
    __shared__ float rinv[S];
    __shared__ __align__(16) uint4 s_norm[S][256];  // 16,384 B (4 streams x 2048 bf16)

    const int r = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int d0 = c * 256 + lane * 8;
    const long long at0 = static_cast<long long>(r) * S * D + d0;

    uint4 hraw[S];
    uint4 hout[S];
#pragma unroll
    for (int s = 0; s < S; ++s) hraw[s] = *reinterpret_cast<const uint4*>(H + at0 + static_cast<long long>(s) * D);

    if constexpr (MODE == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            hout[s] = hraw[s];
            const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hraw[s]);
            float ss[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float hv = bf(hp[e]);
                ss[e] = __fmul_rn(hv, hv);
            }
            const float total = fn_hc_slice_sum_vec8(ss);
            if (lane == 0) {
                slice_pss[c][s] = total;
                PSS[(static_cast<long long>(r) * NC + c) * S + s] = total;
            }
        }
    } else {
        float br[8];
        if constexpr (MODE == 4) {
            const float4 a0 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0);
            const float4 a1 = *reinterpret_cast<const float4*>(BR + static_cast<long long>(r) * D + d0 + 4);
            br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
            br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
            for (int k = 1; k < WORLD - ZERO; ++k) {
                const float4 b0 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0);
                const float4 b1 = *reinterpret_cast<const float4*>(BR + k * RS + static_cast<long long>(r) * D + d0 + 4);
                br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
                br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
                br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
                br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
            }
            if (ZERO) {
#pragma unroll
                for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = 0.0f;
            for (int k = 0; k < TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                const float wt = __ldg(WTS + at);
                if constexpr (Y16) {
                    const uint4 yv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
                    const __nv_bfloat16* yp = reinterpret_cast<const __nv_bfloat16*>(&yv);
#pragma unroll
                    for (int e = 0; e < 8; ++e) br[e] = __fmaf_rn(bf(yp[e]), wt, br[e]);
                } else {
                    const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
                    const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
                    br[0] = __fmaf_rn(y0.x, wt, br[0]); br[1] = __fmaf_rn(y0.y, wt, br[1]);
                    br[2] = __fmaf_rn(y0.z, wt, br[2]); br[3] = __fmaf_rn(y0.w, wt, br[3]);
                    br[4] = __fmaf_rn(y1.x, wt, br[4]); br[5] = __fmaf_rn(y1.y, wt, br[5]);
                    br[6] = __fmaf_rn(y1.z, wt, br[6]); br[7] = __fmaf_rn(y1.w, wt, br[7]);
                }
            }
            const long long at = static_cast<long long>(r) * SLOTS + TOPK;
            const float wt = __ldg(WTS + at);
            const float* sh_src = BR != nullptr ? (BR + static_cast<long long>(r) * D + d0) : (Y + at * D + d0);
            const float4 s0 = *reinterpret_cast<const float4*>(sh_src);
            const float4 s1 = *reinterpret_cast<const float4*>(sh_src + 4);
            br[0] = __fmaf_rn(s0.x, wt, br[0]); br[1] = __fmaf_rn(s0.y, wt, br[1]);
            br[2] = __fmaf_rn(s0.z, wt, br[2]); br[3] = __fmaf_rn(s0.w, wt, br[3]);
            br[4] = __fmaf_rn(s1.x, wt, br[4]); br[5] = __fmaf_rn(s1.y, wt, br[5]);
            br[6] = __fmaf_rn(s1.z, wt, br[6]); br[7] = __fmaf_rn(s1.w, wt, br[7]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float iv = bf(__ldg(INJ + r * S + s));
            const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hraw[s]);
            float hv[8], ss[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                hv[e] = rbf(__fmaf_rn(br[e], iv, bf(hp[e])));
                ss[e] = __fmul_rn(hv[e], hv[e]);
            }
            hout[s] = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
            *reinterpret_cast<uint4*>(HOUT + at0 + static_cast<long long>(s) * D) = hout[s];
            const float total = fn_hc_slice_sum_vec8(ss);
            if (lane == 0) {
                slice_pss[c][s] = total;
                PSS[(static_cast<long long>(r) * NC + c) * S + s] = total;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < S) {
        float all = 0.0f;
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) all = __fadd_rn(all, slice_pss[cc][threadIdx.x]);
        rinv[threadIdx.x] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rv = rinv[s];
        const int col = s * D + d0;
        const float4 sc0 = *reinterpret_cast<const float4*>(SCALE + col);
        const float4 sc1 = *reinterpret_cast<const float4*>(SCALE + col + 4);
        const __nv_bfloat16* hp = reinterpret_cast<const __nv_bfloat16*>(&hout[s]);
        const uint4 out = make_uint4(
            pack(__fmul_rn(__fmul_rn(bf(hp[0]), rv), sc0.x), __fmul_rn(__fmul_rn(bf(hp[1]), rv), sc0.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[2]), rv), sc0.z), __fmul_rn(__fmul_rn(bf(hp[3]), rv), sc0.w)),
            pack(__fmul_rn(__fmul_rn(bf(hp[4]), rv), sc1.x), __fmul_rn(__fmul_rn(bf(hp[5]), rv), sc1.y)),
            pack(__fmul_rn(__fmul_rn(bf(hp[6]), rv), sc1.z), __fmul_rn(__fmul_rn(bf(hp[7]), rv), sc1.w)));
        *reinterpret_cast<uint4*>(NORM + static_cast<long long>(r) * S * D + col) = out;
        s_norm[s][c * 32 + lane] = out;
    }
    if (X_ROT == nullptr) return;
    __syncthreads();

    // All 8 warps transform the 128 64-col blocks (4 streams x 2048 = 8192 cols) directly from s_norm!
    const uint32_t* const s_u32 = reinterpret_cast<const uint32_t*>(s_norm);
#pragma unroll 1
    for (int g = c; g < 128; g += NC) {
        const uint32_t m0_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2));
        const uint32_t m1_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2 + 1));
        const uint32_t smask = (lane < 16) ? m0_s : m1_s;
        const int b0 = (lane & 15) * 2;
        const uint32_t flip0 = ((smask >> b0) & 1u) << 31;
        const uint32_t flip1 = ((smask >> (b0 + 1)) & 1u) << 31;
        const uint32_t raw2 = s_u32[g * 32 + lane];
        const uint32_t out2 = tf_rht4::fwht64_warp32_bf16x2(raw2, flip0, flip1, lane);
        *reinterpret_cast<uint32_t*>(X_ROT + static_cast<long long>(r) * (S * D) + g * 64 + lane * 2) = out2;
    }
}

extern "C" __global__ void __launch_bounds__(256, 2)
fn_hc_wbn_mode0_d8_lean_rht4_v25(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM,
                                   __nv_bfloat16* X_ROT, float eps) {
    hc_wbn_d8_lean_rht4_impl<0, false>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, X_ROT,
                                       0, eps, 0, 1, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256, 2)
fn_hc_wbn_moe_d8_lean_rht4_v25(const __nv_bfloat16* H, float* PSS, const __nv_bfloat16* INJ,
                                 const float* Y, const float* WTS, const float* SH, const float* SCALE,
                                 __nv_bfloat16* NORM, __nv_bfloat16* X_ROT, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean_rht4_impl<2, false>(H, const_cast<__nv_bfloat16*>(H), PSS, SH, INJ, Y, WTS, SCALE, NORM, X_ROT,
                                       0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256, 2)
fn_hc_wbn_moe16_d8_rht4_v25(const __nv_bfloat16* H, float* PSS, const __nv_bfloat16* INJ,
                              const float* Y, const float* WTS, const float* SH, const float* SCALE,
                              __nv_bfloat16* NORM, __nv_bfloat16* X_ROT, float eps, int TOPK, int SLOTS) {
    hc_wbn_d8_lean_rht4_impl<2, true>(H, const_cast<__nv_bfloat16*>(H), PSS, SH, INJ, Y, WTS, SCALE, NORM, X_ROT,
                                      0, eps, TOPK, SLOTS, 1, 0);
}

extern "C" __global__ void __launch_bounds__(256, 2)
fn_hc_wbn_slices_d8_lean_rht4_v25(const __nv_bfloat16* H, float* PSS, const float* BR, const __nv_bfloat16* INJ,
                                    long long RS, const float* SCALE, __nv_bfloat16* NORM, __nv_bfloat16* X_ROT,
                                    float eps, int WORLD, int ZERO) {
    hc_wbn_d8_lean_rht4_impl<4, false>(H, const_cast<__nv_bfloat16*>(H), PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, X_ROT,
                                       RS, eps, 0, 1, WORLD, ZERO);
}

// Vectorized 1-warp/64-col shared SwiGLU + direct Block-64 RHT into X_ROT (grid=(M, W/64), block=32).
// Exact bit parity with `fn_shared_swiglu_vec` + `tf_rht4_xform_x`.
extern "C" __global__ void __launch_bounds__(32, 16)
fn_shared_swiglu_rht4_v25(const __nv_bfloat16* __restrict__ GATE,
                          const __nv_bfloat16* __restrict__ UP,
                          __nv_bfloat16* __restrict__ ACT,
                          __nv_bfloat16* __restrict__ X_ROT,
                          int W) {
    const int r = static_cast<int>(blockIdx.x);
    const int bx = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int col = bx * 64 + lane * 2;
    const long long at = static_cast<long long>(r) * W + col;

    const uint32_t gw = *reinterpret_cast<const uint32_t*>(GATE + at);
    const uint32_t uw = *reinterpret_cast<const uint32_t*>(UP + at);
    const float g0 = __uint_as_float(gw << 16);
    const float g1 = __uint_as_float(gw & 0xFFFF0000u);
    const float u0 = __uint_as_float(uw << 16);
    const float u1 = __uint_as_float(uw & 0xFFFF0000u);
    const uint32_t raw2 = pack(__fmul_rn(fn_hc::rbf_silu_fast(g0), u0), __fmul_rn(fn_hc::rbf_silu_fast(g1), u1));
    if (ACT != nullptr) *reinterpret_cast<uint32_t*>(ACT + at) = raw2;

    if (X_ROT != nullptr) {
        const uint32_t m0_s = tf_rht4::sign_mask32(static_cast<uint32_t>(bx * 2));
        const uint32_t m1_s = tf_rht4::sign_mask32(static_cast<uint32_t>(bx * 2 + 1));
        const uint32_t smask = (lane < 16) ? m0_s : m1_s;
        const int b0 = (lane & 15) * 2;
        const uint32_t flip0 = ((smask >> b0) & 1u) << 31;
        const uint32_t flip1 = ((smask >> (b0 + 1)) & 1u) << 31;
        const uint32_t out2 = tf_rht4::fwht64_warp32_bf16x2(raw2, flip0, flip1, lane);
        *reinterpret_cast<uint32_t*>(X_ROT + at) = out2;
    }
}

}  // namespace fn_hc_v25

#include "flashnext_hc_v26.cuh"
