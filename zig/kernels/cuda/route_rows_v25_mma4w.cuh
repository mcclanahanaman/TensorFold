// V25 Wave-3: Ultra-lean M=1-only 0-ULP Bit-Exact Direct-Streaming MMA Decode Router (sm_110a).
// Matches `tf_route_logits_few` + `tf_route_topk_w32` to 0 ULP (`max_diff == 0.0`) with zero spills.
#pragma once

namespace tf_route_v25_mma4w {

__device__ __forceinline__ uint64_t evict_first_pol() {
    uint64_t pol = 0;
#if __CUDA_ARCH__ >= 900
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
    return pol;
}

__device__ __forceinline__ uint4 ld_w_u4(const uint4* ptr, uint64_t pol) {
    uint4 r;
#if __CUDA_ARCH__ >= 900
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr), "l"(pol));
#else
    r = __ldg(ptr);
#endif
    return r;
}

// 4-lane transpose of 32 contiguous BF16 weights (`uint4`) into m16n8k16 B fragments for k16 #0 and k16 #1.
__device__ __forceinline__ void unpack_k32_b(
    uint4 w, int t, uint32_t& b0_0, uint32_t& b1_0, uint32_t& b0_1, uint32_t& b1_1) {
    const uint32_t p0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.x : w.y, 1);
    const uint32_t p1 = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.z : w.w, 1);
    const uint32_t c0 = (t & 1) ? p0 : w.x;
    const uint32_t c1 = (t & 1) ? w.y : p0;
    const uint32_t c2 = (t & 1) ? p1 : w.z;
    const uint32_t c3 = (t & 1) ? w.w : p1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? c0 : c2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? c1 : c3, 2);
    b0_0 = (t & 2) ? q0 : c0;
    b1_0 = (t & 2) ? q1 : c1;
    b0_1 = (t & 2) ? c2 : q0;
    b1_1 = (t & 2) ? c3 : q1;
}

__device__ __forceinline__ void mma_k16_m1(
    float (&acc)[4], const __nv_bfloat16* s_x, int k0, int g, int t, uint32_t b0, uint32_t b1) {
    uint32_t a[4] = {0u, 0u, 0u, 0u};
    if (g == 0) {
        a[0] = *reinterpret_cast<const uint32_t*>(s_x + k0 + t * 2);
        a[2] = *reinterpret_cast<const uint32_t*>(s_x + k0 + 8 + t * 2);
    }
    qmm_frag::mma(acc, a, b0, b1);
}

template <int EXP_W, int PF>
__device__ __forceinline__ void route_mma_m1_impl(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ L,
    int D, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS, int shared,
    int* __restrict__ dec_ctr) {
    extern __shared__ __align__(16) __nv_bfloat16 s_x[];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int need = NE + (shared ? 1 : 0);
    const int d_u4 = D >> 3;

    // 1. Preload X[0, 0..D-1] once into SMEM (`4 KiB` for D=2048).
    for (int c = lane; c < d_u4; c += 32) {
        *reinterpret_cast<uint4*>(s_x + c * 8) = __ldg(reinterpret_cast<const uint4*>(X) + c);
    }
    __syncwarp();

    // 2. Direct global-to-register uint4 prefetch of W (0 SMEM for W, 0 barriers in K-loop), ascending K -> 0 ULP.
    const int ew = static_cast<int>(blockIdx.x) * EXP_W;
    const int e_hi = min(ew + EXP_W, need);
    const uint4* const w_row = (ew < e_hi && ew + g < e_hi)
        ? reinterpret_cast<const uint4*>(W + static_cast<long long>(ew + g) * D + t * 8)
        : nullptr;
    const uint64_t pol = evict_first_pol();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int d_k32 = D >> 5;
    const int main_k32 = (d_k32 / PF) * PF;
    uint4 wq[PF];
#pragma unroll
    for (int j = 0; j < PF; ++j) {
        wq[j] = (w_row && j < d_k32) ? ld_w_u4(w_row + j * 4, pol) : make_uint4(0u, 0u, 0u, 0u);
    }

#pragma unroll 1
    for (int kc = 0; kc < main_k32; kc += PF) {
#pragma unroll
        for (int s = 0; s < PF; ++s) {
            const uint4 cur = wq[s];
            const int nxt = kc + PF + s;
            if (w_row && nxt < d_k32) wq[s] = ld_w_u4(w_row + nxt * 4, pol);
            uint32_t b0_0, b1_0, b0_1, b1_1;
            unpack_k32_b(cur, t, b0_0, b1_0, b0_1, b1_1);
            const int k_base = (kc + s) * 32;
            mma_k16_m1(acc, s_x, k_base, g, t, b0_0, b1_0);
            mma_k16_m1(acc, s_x, k_base + 16, g, t, b0_1, b1_1);
        }
    }
    for (int kc = main_k32; kc < d_k32; ++kc) {
        const uint4 cur = (w_row) ? ld_w_u4(w_row + kc * 4, pol) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t b0_0, b1_0, b0_1, b1_1;
        unpack_k32_b(cur, t, b0_0, b1_0, b0_1, b1_1);
        const int k_base = kc * 32;
        mma_k16_m1(acc, s_x, k_base, g, t, b0_0, b1_0);
        mma_k16_m1(acc, s_x, k_base + 16, g, t, b0_1, b1_1);
    }
    if ((D & 16) != 0) {
        const int k_tail = d_k32 * 32;
        const uint4 wt = (w_row && t < 2) ? ld_w_u4(w_row + d_k32 * 4, pol) : make_uint4(0u, 0u, 0u, 0u);
        uint32_t b0, b1, d0, d1;
        unpack_k32_b(wt, t, b0, b1, d0, d1);
        mma_k16_m1(acc, s_x, k_tail, g, t, b0, b1);
    }

    if (g == 0 && ew < e_hi) {
        const int e = ew + 2 * t;
        if (e < e_hi) {
            L[e] = acc[0];
            if (e + 1 < e_hi) L[e + 1] = acc[1];
        }
    }

    // 3. Cooperative last-CTA arrival + exact tf_route_topk softmax for M=1.
    __syncwarp();
    int is_last = 0;
    if (lane == 0) {
        asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
        const int prev = atomicAdd(&dec_ctr[0], 1);
        if (prev == static_cast<int>(gridDim.x) - 1) { dec_ctr[0] = 0; is_last = 1; }
    }
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
    if (!is_last) return;
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");

    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int i = lane + j * 32;
        float val = -INFINITY;
        if (i < NE) asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(val) : "l"(L + i));
        v[j] = val;
    }
    float top = 0.0f, total = 0.0f, mine = 0.0f;
    int pick = 0;
    for (int k = 0; k < TOPK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int i = lane + j * 32;
            if (v[j] > bv || (v[j] == bv && i < bi)) { bv = v[j]; bi = i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (k == 0) top = bv;
        if ((bi & 31) == lane) {
            const int j = bi >> 5;
#pragma unroll
            for (int q = 0; q < 8; ++q) if (q == j) v[q] = -INFINITY;
        }
        const float ex = tf_exp(__fsub_rn(bv, top));
        total = __fadd_rn(total, ex);
        if (lane == k) { mine = ex; pick = bi; }
    }
    if (lane < TOPK) {
        PICK[lane] = pick;
        WTS[lane] = rbf(__fdiv_rn(mine, total));
    }
    if (shared && lane == 0) {
        float sh_v = 0.0f;
        asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(sh_v) : "l"(L + NE));
        PICK[TOPK] = NE;
        WTS[TOPK] = rbf(tf_sigmoid(rbf(sh_v)));
    }
}

}  // namespace tf_route_v25_mma4w

#define TF_V25_MMA_M1_KERNEL(SYM, EXP_W, PF) \
extern "C" __global__ void __launch_bounds__(32, 8) SYM( \
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W, float* __restrict__ L, \
    int D, int NE, int TOPK, int* __restrict__ PICK, float* __restrict__ WTS, int SLOTS, int shared, \
    int* __restrict__ dec_ctr) { \
    tf_route_v25_mma4w::route_mma_m1_impl<EXP_W, PF>(X, W, L, D, NE, TOPK, PICK, WTS, SLOTS, shared, dec_ctr); \
}

TF_V25_MMA_M1_KERNEL(tf_route_dec_mma33_pf4_m1_v25, 8, 4)
TF_V25_MMA_M1_KERNEL(tf_route_dec_mma33_pf3_m1_v25, 8, 3)
TF_V25_MMA_M1_KERNEL(tf_route_dec_mma33_pf2_m1_v25, 8, 2)
TF_V25_MMA_M1_KERNEL(tf_route_dec_mma65_pf4_m1_v25, 4, 4)
TF_V25_MMA_M1_KERNEL(tf_route_dec_mma65_pf2_m1_v25, 4, 2)
