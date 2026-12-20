// V26 Track 2 multi-CTA cluster writeback+norm + Block-64 RHT (`TF_THOR_V26_HC_WBN_MULTI=1|2`, default OFF).
// Replaces G=(M,1,1) (1 CTA on 20 SMs!) with G=(8,M,1) cluster=(8,1,1) B=128 (=1) or G=(4,M,1) cluster=(4,1,1) B=256 (=2).
// Preserves exact fn_hc_slice_sum_vec8 summation tree & NC=0..7 slice order -> 0 ULP bit-exact vs baseline.
#pragma once

namespace fn_hc_v26 {

__device__ __forceinline__ float bf( __nv_bfloat16 x ) { return __bfloat162float(x); }
__device__ __forceinline__ float bf_u16(uint32_t h16) { return __uint_as_float(h16 << 16); }
__device__ __forceinline__ float rbf(float x) { return tf_glue::rbf(x); }
__device__ __forceinline__ uint32_t pack(float lo, float hi) { return fn_hc::pack(lo, hi); }

__device__ __forceinline__ void cluster_sync() {
#if __CUDA_ARCH__ >= 900
    asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
#else
    __trap();
#endif
}

__device__ __forceinline__ float ld_cluster_pss(const float* p, uint32_t rank) {
#if __CUDA_ARCH__ >= 900
    const uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    uint32_t cl;
    float v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(cl) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(v) : "r"(cl));
    return v;
#else
    (void)p; (void)rank;
    __trap();
    return 0.0f;
#endif
}

// Exact binary-tree isomorphism of fn_hc_slice_sum_vec8 for 128 threads x 2 cols (= 256 cols/slice).
__device__ __forceinline__ void slice_sum_vec2_to_wsum(float ss0, float ss1, int lane, int warp_in_slice, float (&wsum_out)[8]) {
    constexpr unsigned FULL = 0xffffffffu;
    const float t0 = __fadd_rn(ss0, __shfl_xor_sync(FULL, ss0, 8));
    const float t1 = __fadd_rn(ss1, __shfl_xor_sync(FULL, ss1, 8));
    const float u0 = __fadd_rn(t0, __shfl_xor_sync(FULL, t0, 4));
    const float u1 = __fadd_rn(t1, __shfl_xor_sync(FULL, t1, 4));
    const float v0 = __fadd_rn(u0, __shfl_xor_sync(FULL, u0, 2));
    const float v1 = __fadd_rn(u1, __shfl_xor_sync(FULL, u1, 2));
    const float e0 = __fadd_rn(v0, __shfl_xor_sync(FULL, v0, 1));
    const float e1 = __fadd_rn(v1, __shfl_xor_sync(FULL, v1, 1));
    const float wsum = __fadd_rn(e0, e1);
    if (lane == 0) wsum_out[warp_in_slice * 2] = wsum;
    if (lane == 16) wsum_out[warp_in_slice * 2 + 1] = wsum;
}

template <int MODE, bool Y16, int CTAS_PER_ROW>
__device__ __forceinline__ void hc_wbn_d8_rht4_v26_impl(
        const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, float* __restrict__ PSS,
        const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
        const float* __restrict__ WTS, const float* __restrict__ SCALE, __nv_bfloat16* __restrict__ NORM,
        __nv_bfloat16* __restrict__ X_ROT,
        long long RS, float eps, int TOPK, int SLOTS, int WORLD, int ZERO) {
    static_assert(CTAS_PER_ROW == 8 || CTAS_PER_ROW == 4, "8x128 or 4x256");
    constexpr int D = 2048, S = 4, NC = 8;
    constexpr int SLICES_PER_CTA = NC / CTAS_PER_ROW;   // 1 or 2
    constexpr int COLS_PER_CTA = SLICES_PER_CTA * 256;  // 256 or 512
    constexpr int THREADS = SLICES_PER_CTA * 128;       // 128 or 256

    __shared__ float s_wsum[SLICES_PER_CTA][S][8];
    __shared__ float s_pss[SLICES_PER_CTA][S];
    __shared__ float rinv[S];
    __shared__ __align__(16) uint32_t s_norm[S][THREADS];  // 2,048 B (8c) or 4,096 B (4c)

    const int bx = static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int local_sl = (SLICES_PER_CTA == 1) ? 0 : (tid >> 7);
    const int tid_in_sl = tid & 127;
    const int warp_in_sl = tid_in_sl >> 5;
    const int c = bx * SLICES_PER_CTA + local_sl;
    const int d0 = c * 256 + tid_in_sl * 2;
    const long long at0 = static_cast<long long>(r) * S * D + d0;

    uint32_t hraw[S];
    uint32_t hout[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        hraw[s] = *reinterpret_cast<const uint32_t*>(H + at0 + static_cast<long long>(s) * D);
    }

    if constexpr (MODE == 0) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
            hout[s] = hraw[s];
            const float h0 = bf_u16(hraw[s] & 0xFFFFu);
            const float h1 = bf_u16(hraw[s] >> 16);
            slice_sum_vec2_to_wsum(__fmul_rn(h0, h0), __fmul_rn(h1, h1), lane, warp_in_sl, s_wsum[local_sl][s]);
        }
    } else {
        float br0 = 0.0f, br1 = 0.0f;
        if constexpr (MODE == 4) {
            const float2 a = *reinterpret_cast<const float2*>(BR + static_cast<long long>(r) * D + d0);
            br0 = a.x; br1 = a.y;
            for (int k = 1; k < WORLD - ZERO; ++k) {
                const float2 b = *reinterpret_cast<const float2*>(BR + k * RS + static_cast<long long>(r) * D + d0);
                br0 = __fadd_rn(br0, b.x);
                br1 = __fadd_rn(br1, b.y);
            }
            if (ZERO) {
                br0 = __fadd_rn(br0, 0.0f);
                br1 = __fadd_rn(br1, 0.0f);
            }
        } else {
#pragma unroll 1
            for (int k = 0; k < TOPK; ++k) {
                const long long at = static_cast<long long>(r) * SLOTS + k;
                const float wt = __ldg(WTS + at);
                if constexpr (Y16) {
                    const uint32_t yv = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
                    br0 = __fmaf_rn(bf_u16(yv & 0xFFFFu), wt, br0);
                    br1 = __fmaf_rn(bf_u16(yv >> 16), wt, br1);
                } else {
                    const float2 yv = *reinterpret_cast<const float2*>(Y + at * D + d0);
                    br0 = __fmaf_rn(yv.x, wt, br0);
                    br1 = __fmaf_rn(yv.y, wt, br1);
                }
            }
            const long long at = static_cast<long long>(r) * SLOTS + TOPK;
            const float wt = __ldg(WTS + at);
            const float* sh_src = BR != nullptr ? (BR + static_cast<long long>(r) * D + d0) : (Y + at * D + d0);
            const float2 sv = *reinterpret_cast<const float2*>(sh_src);
            br0 = __fmaf_rn(sv.x, wt, br0);
            br1 = __fmaf_rn(sv.y, wt, br1);
        }
        br0 = rbf(br0);
        br1 = rbf(br1);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const float iv = bf(__ldg(INJ + r * S + s));
            const float hv0 = rbf(__fmaf_rn(br0, iv, bf_u16(hraw[s] & 0xFFFFu)));
            const float hv1 = rbf(__fmaf_rn(br1, iv, bf_u16(hraw[s] >> 16)));
            hout[s] = pack(hv0, hv1);
            *reinterpret_cast<uint32_t*>(HOUT + at0 + static_cast<long long>(s) * D) = hout[s];
            slice_sum_vec2_to_wsum(__fmul_rn(hv0, hv0), __fmul_rn(hv1, hv1), lane, warp_in_sl, s_wsum[local_sl][s]);
        }
    }
    __syncthreads();

    if (tid < SLICES_PER_CTA * S) {
        const int sl = tid / S;
        const int s = tid % S;
        const int cc = bx * SLICES_PER_CTA + sl;
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total = __fadd_rn(total, s_wsum[sl][s][w]);
        s_pss[sl][s] = total;
        PSS[(static_cast<long long>(r) * NC + cc) * S + s] = total;
    }
    __syncthreads();
    cluster_sync();

    if (tid < S) {
        float all = 0.0f;
#pragma unroll
        for (int rank = 0; rank < CTAS_PER_ROW; ++rank) {
#pragma unroll
            for (int sl = 0; sl < SLICES_PER_CTA; ++sl) {
                const float v = (rank == bx) ? s_pss[sl][tid] : ld_cluster_pss(&s_pss[sl][tid], static_cast<uint32_t>(rank));
                all = __fadd_rn(all, v);
            }
        }
        rinv[tid] = tf_common::rms_scale(all, D, eps);
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float rv = rinv[s];
        const int col = s * D + d0;
        const float2 sc = *reinterpret_cast<const float2*>(SCALE + col);
        const float h0 = bf_u16(hout[s] & 0xFFFFu);
        const float h1 = bf_u16(hout[s] >> 16);
        const uint32_t out2 = pack(__fmul_rn(__fmul_rn(h0, rv), sc.x), __fmul_rn(__fmul_rn(h1, rv), sc.y));
        *reinterpret_cast<uint32_t*>(NORM + static_cast<long long>(r) * S * D + col) = out2;
        s_norm[s][tid] = out2;
    }
    if (X_ROT == nullptr) {
        cluster_sync();
        return;
    }
    __syncthreads();

    constexpr int RHT_PER_CTA = COLS_PER_CTA / 64;  // 4 (8c) or 8 (4c)
    const int g_base = bx * RHT_PER_CTA;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const int g = s * 32 + g_base + warp;
        const uint32_t m0_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2));
        const uint32_t m1_s = tf_rht4::sign_mask32(static_cast<uint32_t>(g * 2 + 1));
        const uint32_t smask = (lane < 16) ? m0_s : m1_s;
        const int b0 = (lane & 15) * 2;
        const uint32_t flip0 = ((smask >> b0) & 1u) << 31;
        const uint32_t flip1 = ((smask >> (b0 + 1)) & 1u) << 31;
        const uint32_t raw2 = s_norm[s][warp * 32 + lane];
        const uint32_t out2 = tf_rht4::fwht64_warp32_bf16x2(raw2, flip0, flip1, lane);
        *reinterpret_cast<uint32_t*>(X_ROT + static_cast<long long>(r) * (S * D) + g * 64 + lane * 2) = out2;
    }
    cluster_sync();
}

#define TF_V26_WBN_BODY(C, B, OCC, fn_mode0, fn_moe, fn_moe16, fn_slices) \
extern "C" __global__ void __launch_bounds__(B, OCC) \
fn_mode0(const __nv_bfloat16* H, float* PSS, const float* SCALE, __nv_bfloat16* NORM, \
         __nv_bfloat16* X_ROT, float eps) { \
    hc_wbn_d8_rht4_v26_impl<0, false, C>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, SCALE, NORM, X_ROT, \
                                         0, eps, 0, 1, 1, 0); \
} \
extern "C" __global__ void __launch_bounds__(B, OCC) \
fn_moe(const __nv_bfloat16* H, float* PSS, const __nv_bfloat16* INJ, \
       const float* Y, const float* WTS, const float* SH, const float* SCALE, \
       __nv_bfloat16* NORM, __nv_bfloat16* X_ROT, float eps, int TOPK, int SLOTS) { \
    hc_wbn_d8_rht4_v26_impl<2, false, C>(H, const_cast<__nv_bfloat16*>(H), PSS, SH, INJ, Y, WTS, SCALE, NORM, X_ROT, \
                                         0, eps, TOPK, SLOTS, 1, 0); \
} \
extern "C" __global__ void __launch_bounds__(B, OCC) \
fn_moe16(const __nv_bfloat16* H, float* PSS, const __nv_bfloat16* INJ, \
         const float* Y, const float* WTS, const float* SH, const float* SCALE, \
         __nv_bfloat16* NORM, __nv_bfloat16* X_ROT, float eps, int TOPK, int SLOTS) { \
    hc_wbn_d8_rht4_v26_impl<2, true, C>(H, const_cast<__nv_bfloat16*>(H), PSS, SH, INJ, Y, WTS, SCALE, NORM, X_ROT, \
                                        0, eps, TOPK, SLOTS, 1, 0); \
} \
extern "C" __global__ void __launch_bounds__(B, OCC) \
fn_slices(const __nv_bfloat16* H, float* PSS, const float* BR, const __nv_bfloat16* INJ, \
          long long RS, const float* SCALE, __nv_bfloat16* NORM, __nv_bfloat16* X_ROT, \
          float eps, int WORLD, int ZERO) { \
    hc_wbn_d8_rht4_v26_impl<4, false, C>(H, const_cast<__nv_bfloat16*>(H), PSS, BR, INJ, nullptr, nullptr, SCALE, NORM, X_ROT, \
                                         RS, eps, 0, 1, WORLD, ZERO); \
}

TF_V26_WBN_BODY(8, 128, 6, fn_hc_wbn_mode0_d8_rht4_v26, fn_hc_wbn_moe_d8_rht4_v26, fn_hc_wbn_moe16_d8_rht4_v26, fn_hc_wbn_slices_d8_rht4_v26)
TF_V26_WBN_BODY(4, 256, 3, fn_hc_wbn_mode0_d8_rht4_v26_4c, fn_hc_wbn_moe_d8_rht4_v26_4c, fn_hc_wbn_moe16_d8_rht4_v26_4c, fn_hc_wbn_slices_d8_rht4_v26_4c)
#undef TF_V26_WBN_BODY

}  // namespace fn_hc_v26
