// Thor (sm_110a) Tiered 3-Bit Hot / 1.008-Bit Cold Had-32 lm_head + Exact BF16 Top-128 Refinement,
// plus Zero-Bubble Device-Argument Rollback & RecoverSSM Journal Control Kernels.
//
// Target: Jetson AGX Thor (sm_110a, 20 SMs, 273 GB/s LPDDR5X).
// 100% native sm_110a (mma.sync.aligned.m16n8k16 + ldmatrix + warp shuffles; ZERO sm_12x-only PTX, ZERO register spills).
// Compiles cleanly with TensorFold TORCH_FLAGS (-D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__
// -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ -std=c++20 -O3).
//
// Adapted in part from ALDRISE-Qwen4-Spark Apache-2.0 tiered Had-32 lm_head design for TensorFold qmmf.packBf16.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <math_constants.h>
#include <stdint.h>

namespace thor_head1b {

// 240 persistent CTAs: clean multiple of Thor's 20 SMs (12 CTAs/SM -> balanced waves at 1/2/3/4/6/12 CTAs/SM)
// and divisible by 8 warps (B_PER_W = 30) for exact 1-CTA Top-128 merge!
static constexpr int CTA_GRID = 240;
static constexpr int K_DIM = 2048;
static constexpr int N_SG128 = K_DIM >> 7;  // 16
static constexpr int N_GRP32 = K_DIM >> 5;  // 64
static constexpr int REFINE_CANDS = 128;

// ---- Warp & Hadamard-32 Helpers ----

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float had32_warp(float x, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, x, s);
        x = (lane & s) ? (o - x) : (x + o);
    }
    return x * 0.17677669529663688f;  // 1 / sqrt(32)
}

// ---- OCP FP8 E4M3 Encode/Decode (compatible with __CUDA_NO_HALF_CONVERSIONS__) ----

__device__ __forceinline__ uint8_t encode_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float decode_fp8_e4m3(uint8_t code) {
    const uint32_t ex = (static_cast<uint32_t>(code) >> 3) & 0xFu;
    const uint32_t man = static_cast<uint32_t>(code) & 7u;
    const float v = (ex == 0u)
        ? (static_cast<float>(man) * (1.0f / 512.0f))
        : __uint_as_float(((ex + 120u) << 23) | (man << 20));
    return (code & 0x80u) ? -v : v;
}

// ---- Optimal Gaussian Lloyd-Max 3-Bit Quantizer & Branchless LUT ----

__device__ __forceinline__ float decode_u3_lm(uint32_t q) {
    const float a = (q & 1u) ? 0.75601f : 0.24509f;
    const float b = (q & 1u) ? 2.15195f : 1.34391f;
    const float w = (q & 2u) ? b : a;
    return (q & 4u) ? -w : w;
}

__device__ __forceinline__ uint32_t f32_to_u3_lm(float x, float& deq_out) {
    const uint32_t sgn = (x < 0.0f) ? 4u : 0u;
    const float a = fabsf(x);
    uint32_t mag;
    float mval;
    if (a < 0.50055f) {
        mag = 0u; mval = 0.24509f;
    } else if (a < 1.04996f) {
        mag = 1u; mval = 0.75601f;
    } else if (a < 1.74793f) {
        mag = 2u; mval = 1.34391f;
    } else {
        mag = 3u; mval = 2.15195f;
    }
    deq_out = sgn ? -mval : mval;
    return sgn | mag;
}

__device__ __forceinline__ void init_lm3_lut_h2(__half2 sLUT[64], int tid) {
    if (tid < 64) {
        sLUT[tid] = __floats2half2_rn(decode_u3_lm(tid & 7u), decode_u3_lm((tid >> 3) & 7u));
    }
}

__device__ __forceinline__ void unpack16_u3_lut_lo(
    uint32_t u0, uint32_t u1, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[u0 & 63u];
    wh[1] = sLUT[(u0 >> 6) & 63u];
    wh[2] = sLUT[(u0 >> 12) & 63u];
    wh[3] = sLUT[(u0 >> 18) & 63u];
    wh[4] = sLUT[(u0 >> 24) & 63u];
    wh[5] = sLUT[u1 & 63u];
    wh[6] = sLUT[(u1 >> 6) & 63u];
    wh[7] = sLUT[(u1 >> 12) & 63u];
}

__device__ __forceinline__ void unpack16_u3_lut_hi(
    uint32_t u0, uint32_t u1, uint32_t u2, const __half2* __restrict__ sLUT, __half2 wh[8]
) {
    wh[0] = sLUT[(u1 >> 18) & 63u];
    wh[1] = sLUT[(u1 >> 24) & 63u];
    wh[2] = sLUT[u2 & 63u];
    wh[3] = sLUT[(u2 >> 6) & 63u];
    wh[4] = sLUT[(u2 >> 12) & 63u];
    wh[5] = sLUT[(u2 >> 18) & 63u];
    wh[6] = sLUT[(u2 >> 24) & 63u];
    const uint32_t q30 = (u0 >> 30) | ((u2 >> 28) & 4u);
    const uint32_t q31 = (u1 >> 30) | ((u2 >> 29) & 4u);
    wh[7] = sLUT[q30 | (q31 << 3)];
}

// ---- 1-Bit Sign Unpack directly to XOR-Swizzled FP16x2 SMEM ----

__device__ __forceinline__ uint32_t u1_pair_h2_u32(uint32_t w16, int shift) {
    const uint32_t b2 = (w16 >> shift);
    return 0x3C003C00u | ((b2 & 1u) << 15) | ((b2 & 2u) << 30);
}

__device__ __forceinline__ void store16_u1_sW(uint32_t w16, __half2* sW_row, int sw_lane) {
    reinterpret_cast<uint4*>(sW_row + sw_lane * 4)[0] = make_uint4(
        u1_pair_h2_u32(w16, 0), u1_pair_h2_u32(w16, 2),
        u1_pair_h2_u32(w16, 4), u1_pair_h2_u32(w16, 6));
    reinterpret_cast<uint4*>(sW_row + (sw_lane ^ 1) * 4)[0] = make_uint4(
        u1_pair_h2_u32(w16, 8),  u1_pair_h2_u32(w16, 10),
        u1_pair_h2_u32(w16, 12), u1_pair_h2_u32(w16, 14));
}

// ---- Cache-Streaming Loads & Native sm_110a Tensor Core PTX ----

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& b0, uint32_t& b1, const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(b0), "=r"(b1) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact TensorFold qmmf.packBf16 dot product for 8 columns per warp (bit-identical to flashnext_head2.cuh::exact8).
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a0), "r"(a2), "r"(a2), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void exact8_bf16(
    const uint32_t* __restrict__ h, const uint2* __restrict__ w, int K, int col,
    int lane, float& v0, float& v1
) {
    const int t = lane & 3;
    const int KG = K >> 6;
    const uint2* wc = w + static_cast<size_t>(col >> 6) * KG * 1024 + ((col & 63) >> 3) * 128 + (col & 7) * 4 + t;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 8
    for (int s = 0; s < (K >> 4); ++s) {
        const int g = s >> 2;
        const int kt = s & 3;
        const uint2 b = wc[static_cast<size_t>(g) * 1024 + kt * 32];
        const uint32_t a0 = h[s * 8 + t];
        const uint32_t a2 = h[s * 8 + 4 + t];
        mma_bf16(d, a0, a2, b.x, b.y);
    }
    v0 = d[0];
    v1 = d[1];
}

// ---- Descending Top-K Packing & Warp-Bitonic Merge Helpers ----

__device__ __forceinline__ uint64_t pack_max_val_id(float val, uint32_t id) {
    if (!isfinite(val)) return 0ULL;
    const uint32_t bits = __float_as_uint(val);
    const uint32_t ord = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | id;
}

__device__ __forceinline__ uint64_t warp_bitonic_desc32(uint64_t val, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t other = __shfl_xor_sync(0xffffffffu, val, j);
            const bool dir = ((lane & k) == 0);
            const bool lo = ((lane & j) == 0);
            const bool take_max = (dir == lo);
            val = take_max ? (val >= other ? val : other) : (val <= other ? val : other);
        }
    }
    return val;
}

__device__ __forceinline__ uint64_t warp_merge_top32_desc(uint64_t a, uint64_t b, int lane) {
    const uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t v = (a >= b_rev) ? a : b_rev;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        const bool lo = ((lane & j) == 0);
        v = lo ? (v >= o ? v : o) : (v <= o ? v : o);
    }
    return v;
}

__device__ __forceinline__ void warp_split_desc32(uint64_t& a, uint64_t& b, int lane) {
    const uint64_t b_rev = __shfl_sync(0xffffffffu, b, 31 - lane);
    uint64_t top32 = (a >= b_rev) ? a : b_rev;
    uint64_t bot32 = (a >= b_rev) ? b_rev : a;
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint64_t o_t = __shfl_xor_sync(0xffffffffu, top32, j);
        const uint64_t o_b = __shfl_xor_sync(0xffffffffu, bot32, j);
        const bool lo_lane = ((lane & j) == 0);
        top32 = lo_lane ? (top32 >= o_t ? top32 : o_t) : (top32 <= o_t ? top32 : o_t);
        bot32 = lo_lane ? (bot32 >= o_b ? bot32 : o_b) : (bot32 <= o_b ? bot32 : o_b);
    }
    a = top32;
    b = bot32;
}

__device__ __forceinline__ void warp_merge_top128_desc(
    uint64_t& r0, uint64_t& r1, uint64_t& r2, uint64_t& r3, uint64_t inc, int lane
) {
    warp_split_desc32(r0, inc, lane);
    warp_split_desc32(r1, inc, lane);
    warp_split_desc32(r2, inc, lane);
    r3 = warp_merge_top32_desc(r3, inc, lane);
}

// ---- Stage-1 Persistent Had-32 TC Scanner Template ----

template <int M_TILES>
__device__ __forceinline__ void stage1_impl(
    const __half2* __restrict__ X_had_h2,   // [M, 1024] pre-scaled Had-32 FP16x2
    const float* __restrict__ X_sc,         // [M] per-token scale
    const uint4* __restrict__ W_q3_hot,     // [hot_total/32, 16, 3, 32] uint4 (nullable)
    const uint32_t* __restrict__ W_s3_hot,  // [hot_total/32, 16, 32] uint32_t (nullable)
    const int32_t* __restrict__ W_hot_ids,  // [hot_total] interleaved global vocab IDs
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1,         // [cold_rows/32, 16, 32] uint4
    const __half* __restrict__ W_rs1,       // [cold_rows] __half unbiased per-row scale
    const int32_t* __restrict__ W_cold_ids, // [cold_rows] global vocab IDs
    uint64_t* __restrict__ cta_top32,       // [M, CTA_GRID, 32] per-CTA descending Top-32
    int M, int V_r
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + 3) >> 2;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + 3) >> 2;

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];            // 256 B
    __shared__ __half2 s_W[4][32][8];        // 4096 B XOR-swizzled, reused as float s_out[4][8][32]
    __shared__ __half2 s_X[SX_M][64];        // 2 KB (m8) or 4 KB (m16)
    __shared__ uint64_t s_cta_top[SX_M][32]; // 2 KB (m8) or 4 KB (m16)
    __shared__ uint64_t s_inc[4][32];        // 1024 B
    __shared__ uint64_t s_min_top[SX_M];     // 64 B / 128 B

    init_lm3_lut_h2(sLUT3, tid);
    for (int m = wid; m < SX_M; m += 4) s_cta_top[m][lane] = 0ULL;
    if (tid < SX_M) s_min_top[tid] = 0ULL;
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r = lane >> 2;
    const int t4 = lane & 3;
    float* my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto flush_top32 = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                           float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
#pragma unroll 1
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const float xsc = X_sc ? X_sc[m] : 1.0f;
            const uint64_t pkt = valid_w
                ? pack_max_val_id(my_out[ml * 32 + lane] * row_sc * xsc, vocab_gid)
                : 0ULL;
            if (!__syncthreads_or(pkt > s_min_top[m])) continue;
            s_inc[wid][lane] = warp_bitonic_desc32(pkt, lane);
            __syncthreads();
            if (wid == 0) {
                uint64_t top = s_cta_top[m][lane];
                top = warp_merge_top32_desc(top, s_inc[0][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[1][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[2][lane], lane);
                top = warp_merge_top32_desc(top, s_inc[3][lane], lane);
                s_cta_top[m][lane] = top;
                if (lane == 31) s_min_top[m] = top;
            }
            __syncthreads();
        }
    };

    // Tier 1: Hot Vocab (~33,280 rows) in 3-bit Gaussian Lloyd-Max Had-32
#pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * 4 + wid;
        const bool valid_w = (h_vblk < hot_total_vblk);
        const int64_t qb = static_cast<int64_t>(h_vblk) * N_SG128 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
            uint32_t sp = 0u;
            if (valid_w) {
                const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
                q0 = ld_cs_u4(W_q3_hot + qoff + 0 * 32);
                q1 = ld_cs_u4(W_q3_hot + qoff + 1 * 32);
                q2 = ld_cs_u4(W_q3_hot + qoff + 2 * 32);
                sp = ld_cs_u32(W_s3_hot + sb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                const int m = idx >> 4;
                const int g4 = (idx >> 2) & 3;
                const int c4 = idx & 3;
                const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                const uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                    else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                    else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                    else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                    const __half2 sc = __float2half2_rn(decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                        uint32_t b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                        uint32_t b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]) : 0u;
        flush_top32(vgid, valid_w, ws2_3b, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) {
                __syncthreads();
                flush_top32(vgid, valid_w, ws2_3b, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            }
        }
        if constexpr (M_TILES >= 4) {
            if (M > 16) {
                __syncthreads();
                flush_top32(vgid, valid_w, ws2_3b, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
            }
            if (M > 24) {
                __syncthreads();
                flush_top32(vgid, valid_w, ws2_3b, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
            }
        }
        __syncthreads();
    }

    // Tier 2: Cold Vocab (~215,040 rows) in Unbiased 1.008-Bit Had-32
    const int c_start = (blockIdx.x + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * 4 + wid;
        const bool valid_w = (c_vblk < cold_vblk);
        const int64_t qb = static_cast<int64_t>(c_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 q0 = make_uint4(0, 0, 0, 0);
            if (valid_w) {
                q0 = ld_cs_u4(W_q1 + qb + static_cast<int64_t>(sg) * 32 + lane);
            }
            for (int idx = tid; idx < SX_M * 16; idx += 128) {
                const int m = idx >> 4;
                const int g4 = (idx >> 2) & 3;
                const int c4 = idx & 3;
                const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
                const uint4 xv = (m < M)
                    ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                    : make_uint4(0, 0, 0, 0);
                reinterpret_cast<uint4*>(&s_X[m][g4 * 16])[dst_c4] = xv;
            }
            __syncthreads();

            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                    const int xoff = g4 * 16;
                    {
                        store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                        uint32_t b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                        uint32_t b0_2 = 0u, b1_2 = 0u, b0_3 = 0u, b1_3 = 0u;
                        ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                        if constexpr (M_TILES >= 4) ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        if constexpr (M_TILES >= 4) mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            __syncthreads();
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_cold_ids[c_row]) : 0u;
        const float row_sc = valid_w ? __half2float(W_rs1[c_row]) : 0.0f;
        flush_top32(vgid, valid_w, row_sc, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) {
                __syncthreads();
                flush_top32(vgid, valid_w, row_sc, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
            }
        }
        if constexpr (M_TILES >= 4) {
            if (M > 16) {
                __syncthreads();
                flush_top32(vgid, valid_w, row_sc, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
            }
            if (M > 24) {
                __syncthreads();
                flush_top32(vgid, valid_w, row_sc, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
            }
        }
        __syncthreads();
    }

    for (int m = wid; m < M; m += 4) {
        const int64_t dst = (static_cast<int64_t>(m) * CTA_GRID + blockIdx.x) * 32;
        cta_top32[dst + lane] = s_cta_top[m][lane];
    }
}

// ABI-exact match with cuda_batch_state.zig::RollJob (40 bytes).
struct RollJob {
    __nv_bfloat16* win;
    const __nv_bfloat16* hist;
    const __nv_bfloat16* rows;
    long long stride;
    int taps;
    int c;
};


// ============================================================================
// V24 Strike 3: Saturated Barrier-Free Preloaded-X & Prefetched Head1b Stage-1
//   (`TF_THOR_V24_HEAD1B_SAT=1`, default OFF, 100% bit-identical scores & ABI)
//   - Preloads full XOR-swizzled `s_X[M_CAP][1024]` ONCE for M <= 16 (ZERO K-loop
//     `__syncthreads()`, ZERO global X reloads across 1,940 tiles!).
//   - Double-buffered `s_X[2][32][64]` for M <= 32 (1 barrier/sg).
//   - Warp-private Top-32 merged ONCE at kernel exit (eliminates ALL per-tile
//     `flush_top32` CTA barriers & warp-0 serialization!).
//   - `sg+1` software-pipelined `L1::no_allocate + L2::evict_first` weight loads.
// ============================================================================
__device__ __forceinline__ uint64_t head1b_evict_first_pol() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 ld_ef_u4(const uint4* ptr, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr), "l"(pol));
    return v;
}

__device__ __forceinline__ uint32_t ld_ef_u32(const uint32_t* ptr, uint64_t pol) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
}

template <int M_CAP, int WARPS>
__device__ __forceinline__ void stage1_v24_preloaded_impl(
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
    static_assert(M_CAP == 4 || M_CAP == 8 || M_CAP == 16);
    static_assert(WARPS == 4 || WARPS == 8);
    constexpr int BLOCK = WARPS * 32;
    constexpr int M_TILES = (M_CAP <= 8) ? 1 : 2;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half2 (*s_X)[1024] = reinterpret_cast<__half2 (*)[1024]>(smem_raw);
    __half2 (*s_W)[32][8] = reinterpret_cast<__half2 (*)[32][8]>(smem_raw + static_cast<size_t>(M_CAP) * 1024u * 4u);
    uint64_t (*s_wtop)[M_CAP][32] = (M_CAP > 4)
        ? reinterpret_cast<uint64_t (*)[M_CAP][32]>(
              smem_raw + static_cast<size_t>(M_CAP) * 1024u * 4u + static_cast<size_t>(WARPS) * 32u * 8u * 4u)
        : nullptr;

    __shared__ __half2 sLUT3[64];
    __shared__ uint64_t s_wmin[WARPS][M_CAP];
    __shared__ float s_xsc[M_CAP];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + WARPS - 1) / WARPS;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + WARPS - 1) / WARPS;

    init_lm3_lut_h2(sLUT3, tid);
    if (tid < M_CAP) s_xsc[tid] = (tid < M && X_sc != nullptr) ? X_sc[tid] : 1.0f;
    if (lane < M_CAP) s_wmin[wid][lane] = 0ULL;
    if constexpr (M_CAP > 4) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) s_wtop[wid][m][lane] = 0ULL;
    }

    // Preload ALL M_CAP x 1024 FP16x2 of X_had_h2 ONCE with exact ldmatrix XOR-swizzle.
    for (int idx = tid; idx < M_CAP * 256; idx += BLOCK) {
        const int m = idx >> 8;
        const int sg = (idx >> 4) & 15;
        const int g4 = (idx >> 2) & 3;
        const int c4 = idx & 3;
        const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
        const uint4 xv = (m < M)
            ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(&s_X[m][sg * 64 + g4 * 16])[dst_c4] = xv;
    }
    __syncthreads();

    uint64_t reg_top[M_CAP == 4 ? 4 : 1];
    if constexpr (M_CAP == 4) {
        reg_top[0] = 0ULL; reg_top[1] = 0ULL; reg_top[2] = 0ULL; reg_top[3] = 0ULL;
    }

    const uint64_t pol = head1b_evict_first_pol();
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xr0 = (M_CAP == 4) ? (xb_r & 3) : xb_r;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r = lane >> 2;
    const int t4 = lane & 3;
    float* const my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto flush_warp_local = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                                float r0_0, float r0_1, float r0_2, float r0_3,
                                float r1_0, float r1_1, float r1_2, float r1_3) {
        if (!valid_w) return;
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const uint64_t pkt = pack_max_val_id(my_out[ml * 32 + lane] * row_sc * s_xsc[m], vocab_gid);
            if (!__any_sync(0xffffffffu, pkt > s_wmin[wid][m])) continue;
            const uint64_t inc = warp_bitonic_desc32(pkt, lane);
            if constexpr (M_CAP == 4) {
                uint64_t cur = (m == 0) ? reg_top[0] : ((m == 1) ? reg_top[1] : ((m == 2) ? reg_top[2] : reg_top[3]));
                cur = warp_merge_top32_desc(cur, inc, lane);
                if      (m == 0) reg_top[0] = cur;
                else if (m == 1) reg_top[1] = cur;
                else if (m == 2) reg_top[2] = cur;
                else             reg_top[3] = cur;
                if (lane == 31) s_wmin[wid][m] = cur;
            } else {
                const uint64_t cur = warp_merge_top32_desc(s_wtop[wid][m][lane], inc, lane);
                s_wtop[wid][m][lane] = cur;
                if (lane == 31) s_wmin[wid][m] = cur;
            }
            __syncwarp();
        }
    };

    // Tier 1: Hot Vocab (3-bit) — ZERO CTA barriers, 1-stage sg+1 evict-first weight prefetch
#pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * WARPS + wid;
        if (h_vblk >= hot_total_vblk) continue;
        const int64_t qb = static_cast<int64_t>(h_vblk) * N_SG128 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

        uint4 q0 = ld_ef_u4(W_q3_hot + qb + lane + 0 * 32, pol);
        uint4 q1 = ld_ef_u4(W_q3_hot + qb + lane + 1 * 32, pol);
        uint4 q2 = ld_ef_u4(W_q3_hot + qb + lane + 2 * 32, pol);
        uint32_t sp = ld_ef_u32(W_s3_hot + sb + lane, pol);

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 nq0, nq1, nq2;
            uint32_t nsp = 0u;
            if (sg + 1 < N_SG128) {
                const int64_t qoff = qb + static_cast<int64_t>(sg + 1) * 96 + lane;
                nq0 = ld_ef_u4(W_q3_hot + qoff + 0 * 32, pol);
                nq1 = ld_ef_u4(W_q3_hot + qoff + 1 * 32, pol);
                nq2 = ld_ef_u4(W_q3_hot + qoff + 2 * 32, pol);
                nsp = ld_ef_u32(W_s3_hot + sb + static_cast<int64_t>(sg + 1) * 32 + lane, pol);
            }
            const int sg_off = sg * 64;
#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                uint32_t u0, u1, u2;
                if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                const __half2 sc = __float2half2_rn(decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                const int xoff = sg_off + g4 * 16;
                {
                    __half2 wh[8];
                    unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ldmatrix_x2(b0, b1, &s_X[xr0][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                }
                {
                    __half2 wh[8];
                    unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ldmatrix_x2(b0, b1, &s_X[xr0][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                }
            }
            q0 = nq0; q1 = nq1; q2 = nq2; sp = nsp;
        }
        const uint32_t vgid = static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]);
        flush_warp_local(vgid, true, ws2_3b, 0, min(M_CAP < 8 ? M_CAP : 8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) flush_warp_local(vgid, true, ws2_3b, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }

    // Tier 2: Cold Vocab (1.008-bit) — ZERO CTA barriers, 1-stage sg+1 evict-first weight prefetch
    const int c_start = (blockIdx.x + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * WARPS + wid;
        if (c_vblk >= cold_vblk) continue;
        const int64_t qb = static_cast<int64_t>(c_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

        uint4 q0 = ld_ef_u4(W_q1 + qb + lane, pol);
#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint4 nq0;
            if (sg + 1 < N_SG128) nq0 = ld_ef_u4(W_q1 + qb + static_cast<int64_t>(sg + 1) * 32 + lane, pol);
            const int sg_off = sg * 64;
#pragma unroll 1
            for (int g4 = 0; g4 < 4; ++g4) {
                const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                const int xoff = sg_off + g4 * 16;
                {
                    store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ldmatrix_x2(b0, b1, &s_X[xr0][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                }
                {
                    store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u;
                    ldmatrix_x2(b0, b1, &s_X[xr0][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                }
            }
            q0 = nq0;
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = static_cast<uint32_t>(W_cold_ids[c_row]);
        const float row_sc = __half2float(W_rs1[c_row]);
        flush_warp_local(vgid, true, row_sc, 0, min(M_CAP < 8 ? M_CAP : 8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) {
            if (M > 8) flush_warp_local(vgid, true, row_sc, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        }
    }

    // Single final CTA merge across WARPS warp-private Top-32 lists -> cta_top32[m, blockIdx.x, 32]
    if constexpr (M_CAP == 4) {
        __syncthreads();
        uint64_t (*s_m4)[4][32] = reinterpret_cast<uint64_t (*)[4][32]>(&s_W[0][0][0]);
        s_m4[wid][0][lane] = reg_top[0];
        s_m4[wid][1][lane] = reg_top[1];
        s_m4[wid][2][lane] = reg_top[2];
        s_m4[wid][3][lane] = reg_top[3];
        __syncthreads();
        if (wid < M) {
            uint64_t top = s_m4[0][wid][lane];
            top = warp_merge_top32_desc(top, s_m4[1][wid][lane], lane);
            top = warp_merge_top32_desc(top, s_m4[2][wid][lane], lane);
            top = warp_merge_top32_desc(top, s_m4[3][wid][lane], lane);
            cta_top32[(static_cast<int64_t>(wid) * CTA_GRID + blockIdx.x) * 32 + lane] = top;
        }
    } else {
        __syncthreads();
        for (int m = wid; m < M; m += WARPS) {
            uint64_t top = s_wtop[0][m][lane];
#pragma unroll
            for (int w = 1; w < WARPS; ++w) {
                top = warp_merge_top32_desc(top, s_wtop[w][m][lane], lane);
            }
            cta_top32[(static_cast<int64_t>(m) * CTA_GRID + blockIdx.x) * 32 + lane] = top;
        }
    }
}


// ==============================================================================================================
// V24 Wave-2B (`TF_THOR_V24_HEAD1B_V2=1`, default OFF):
//   Direct-register, zero-s_W, zero-__syncwarp, zero-ldmatrix Stage-1 for M=1 and M<=4.
//   - Each lane owns 1 vocab row directly: eliminates s_W store + __syncwarp + ldmatrix + mma overhead (128x/vblk).
//   - 3-bit hot: register-only PRMT (__byte_perm) Lloyd-Max LUT (0 SMEM bank conflicts!) + native cvt.rn.f16x2.e4m3x2.
//   - 1-bit cold: direct XOR sign-flip + __hadd2 over uniform-broadcast s_X (0 bank conflicts!).
//   - Compact SMEM (5 KB for M=1, 20 KB for M<=4) & <= 48-64 regs -> high occupancy (6-8 CTAs/SM), 0 B spills.
// ==============================================================================================================
__device__ __forceinline__ __half2 unpack_u3_prmt(uint32_t code6, uint32_t m01, uint32_t m23) {
    const uint32_t i0 = code6 & 3u;
    const uint32_t i1 = (code6 >> 3) & 3u;
    const uint32_t sel = ((i0 << 5) | (i0 << 1)) | ((i1 << 13) | (i1 << 9)) | 0x1010u;
    const uint32_t sgn = ((code6 & 4u) << 13) | ((code6 & 32u) << 26);
    const uint32_t w = __byte_perm(m01, m23, sel) ^ sgn;
    return *reinterpret_cast<const __half2*>(&w);
}

__device__ __forceinline__ void decode_fp8x4_h2(uint32_t sp, __half2& sc01, __half2& sc23) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t r0, r1;
    asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %0, lo;\n\tcvt.rn.f16x2.e4m3x2 %1, hi;\n\t}\n"
        : "=r"(r0), "=r"(r1) : "r"(sp));
    sc01 = *reinterpret_cast<const __half2*>(&r0);
    sc23 = *reinterpret_cast<const __half2*>(&r1);
#else
    sc01 = __floats2half2_rn(decode_fp8_e4m3(sp & 0xFFu), decode_fp8_e4m3((sp >> 8) & 0xFFu));
    sc23 = __floats2half2_rn(decode_fp8_e4m3((sp >> 16) & 0xFFu), decode_fp8_e4m3((sp >> 24) & 0xFFu));
#endif
}

template <int M_CAP>
__device__ __forceinline__ void u1_accum4(uint32_t u8, uint4 xv, __half2& ha, __half2& hb) {
    (void)M_CAP;
    const uint32_t s0 = ((u8 & 0x01u) << 15) | ((u8 & 0x02u) << 30);
    const uint32_t s1 = ((u8 & 0x04u) << 13) | ((u8 & 0x08u) << 28);
    const uint32_t s2 = ((u8 & 0x10u) << 11) | ((u8 & 0x20u) << 26);
    const uint32_t s3 = ((u8 & 0x40u) <<  9) | ((u8 & 0x80u) << 24);
    const uint32_t x0 = xv.x ^ s0;
    const uint32_t x1 = xv.y ^ s1;
    const uint32_t x2 = xv.z ^ s2;
    const uint32_t x3 = xv.w ^ s3;
    ha = __hadd2(ha, *reinterpret_cast<const __half2*>(&x0));
    hb = __hadd2(hb, *reinterpret_cast<const __half2*>(&x1));
    ha = __hadd2(ha, *reinterpret_cast<const __half2*>(&x2));
    hb = __hadd2(hb, *reinterpret_cast<const __half2*>(&x3));
}

template <int M_CAP>
__device__ __forceinline__ void stage1_v24v2_reg_impl(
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

    // Linear preload of X_had_h2 (uniform broadcast across warp -> 0 bank conflicts, no swizzle).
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

    // Pack the 4 symmetric Lloyd-Max 3-bit FP16 magnitudes into 2 constant registers for PRMT lookup.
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
                const uint32_t codes[4] = {
                    (u0 & 0xFFFFFFu),
                    ((u0 >> 24) & 63u) | ((u1 & 0x3FFFFu) << 6),
                    ((u1 >> 18) & 0xFFFu) | ((u2 & 0xFFFu) << 12),
                    ((u2 >> 12) & 0x3FFFFu) | (p15 << 18)
                };
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ck = codes[k];
                    const __half2 w0 = unpack_u3_prmt(ck & 63u, m01, m23);
                    const __half2 w1 = unpack_u3_prmt((ck >> 6) & 63u, m01, m23);
                    const __half2 w2 = unpack_u3_prmt((ck >> 12) & 63u, m01, m23);
                    const __half2 w3 = unpack_u3_prmt((ck >> 18) & 63u, m01, m23);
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

    // Tier 2: Cold Vocab (1.008-bit) — direct XOR sign-flip + __hadd2, 1-stage sg+1 prefetch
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
                if constexpr (M_CAP == 1) {
                    __half2 ha = hzero, hb = hzero;
                    u1_accum4<1>(u & 0xFFu,         s_X[0][xc + 0], ha, hb);
                    u1_accum4<1>((u >> 8) & 0xFFu,  s_X[0][xc + 1], ha, hb);
                    u1_accum4<1>((u >> 16) & 0xFFu, s_X[0][xc + 2], ha, hb);
                    u1_accum4<1>((u >> 24) & 0xFFu, s_X[0][xc + 3], ha, hb);
                    const float2 gf = __half22float2(__hadd2(ha, hb));
                    acc[0] += gf.x + gf.y;
                } else {
                    __half2 ha0 = hzero, ha1 = hzero, ha2 = hzero, ha3 = hzero;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t u8 = (u >> (k * 8)) & 0xFFu;
                        const uint32_t s0 = ((u8 & 0x01u) << 15) | ((u8 & 0x02u) << 30);
                        const uint32_t s1 = ((u8 & 0x04u) << 13) | ((u8 & 0x08u) << 28);
                        const uint32_t s2 = ((u8 & 0x10u) << 11) | ((u8 & 0x20u) << 26);
                        const uint32_t s3 = ((u8 & 0x40u) <<  9) | ((u8 & 0x80u) << 24);
                        auto acc_m = [&](int m, __half2& ha) {
                            const uint4 xv = s_X[m][xc + k];
                            const uint32_t x0 = xv.x ^ s0, x1 = xv.y ^ s1, x2 = xv.z ^ s2, x3 = xv.w ^ s3;
                            ha = __hadd2(ha, __hadd2(*reinterpret_cast<const __half2*>(&x0), *reinterpret_cast<const __half2*>(&x1)));
                            ha = __hadd2(ha, __hadd2(*reinterpret_cast<const __half2*>(&x2), *reinterpret_cast<const __half2*>(&x3)));
                        };
                        acc_m(0, ha0); acc_m(1, ha1); acc_m(2, ha2); acc_m(3, ha3);
                    }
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

    // Final CTA merge across 4 warp-private Top-32 lists -> cta_top32[m, blockIdx.x, 32]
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

__device__ __forceinline__ void stage1_v24_m32_impl(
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
    extern __shared__ __align__(16) uint8_t smem_raw[];
    __half2 (*s_X)[32][64] = reinterpret_cast<__half2 (*)[32][64]>(smem_raw);
    __half2 (*s_W)[32][8] = reinterpret_cast<__half2 (*)[32][8]>(smem_raw + 16384u);
    uint64_t (*s_wtop)[32][32] = reinterpret_cast<uint64_t (*)[32][32]>(smem_raw + 20480u);

    __shared__ __half2 sLUT3[64];
    __shared__ uint64_t s_wmin[4][32];
    __shared__ float s_xsc[32];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hot_total_vblk = (W_q3_hot != nullptr) ? (hot_total >> 5) : 0;
    const int hot_total_tiles = (hot_total_vblk + 3) >> 2;
    const int cold_rows = V_r - ((W_q3_hot != nullptr) ? hot_total : 0);
    const int cold_vblk = cold_rows >> 5;
    const int cold_tiles = (cold_vblk + 3) >> 2;

    init_lm3_lut_h2(sLUT3, tid);
    if (tid < 32) s_xsc[tid] = (tid < M && X_sc != nullptr) ? X_sc[tid] : 1.0f;
    s_wmin[wid][lane] = 0ULL;
    for (int m = 0; m < 32; ++m) s_wtop[wid][m][lane] = 0ULL;
    __syncthreads();

    const uint64_t pol = head1b_evict_first_pol();
    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;
    const int gid_r = lane >> 2;
    const int t4 = lane & 3;
    float* const my_out = reinterpret_cast<float*>(&s_W[wid][0][0]);

    auto load_sx_stage = [&](int buf, int sg) {
        for (int idx = tid; idx < 32 * 16; idx += 128) {
            const int m = idx >> 4;
            const int g4 = (idx >> 2) & 3;
            const int c4 = idx & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            const uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_had_h2 + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(&s_X[buf][m][g4 * 16])[dst_c4] = xv;
        }
    };

    auto flush_warp_local = [&](uint32_t vocab_gid, bool valid_w, float row_sc, int m_base, int m_cnt,
                                float r0_0, float r0_1, float r0_2, float r0_3,
                                float r1_0, float r1_1, float r1_2, float r1_3) {
        if (!valid_w) return;
        my_out[(t4 * 2 + 0) * 32 + gid_r]      = r0_0; my_out[(t4 * 2 + 1) * 32 + gid_r]      = r0_1;
        my_out[(t4 * 2 + 0) * 32 + gid_r + 8]  = r0_2; my_out[(t4 * 2 + 1) * 32 + gid_r + 8]  = r0_3;
        my_out[(t4 * 2 + 0) * 32 + 16 + gid_r] = r1_0; my_out[(t4 * 2 + 1) * 32 + 16 + gid_r] = r1_1;
        my_out[(t4 * 2 + 0) * 32 + 24 + gid_r] = r1_2; my_out[(t4 * 2 + 1) * 32 + 24 + gid_r] = r1_3;
        __syncwarp();
        for (int ml = 0; ml < m_cnt; ++ml) {
            const int m = m_base + ml;
            const uint64_t pkt = pack_max_val_id(my_out[ml * 32 + lane] * row_sc * s_xsc[m], vocab_gid);
            if (!__any_sync(0xffffffffu, pkt > s_wmin[wid][m])) continue;
            const uint64_t cur = warp_merge_top32_desc(s_wtop[wid][m][lane], warp_bitonic_desc32(pkt, lane), lane);
            s_wtop[wid][m][lane] = cur;
            if (lane == 31) s_wmin[wid][m] = cur;
            __syncwarp();
        }
    };

#pragma unroll 1
    for (int t_idx = blockIdx.x; t_idx < hot_total_tiles; t_idx += CTA_GRID) {
        const int h_vblk = t_idx * 4 + wid;
        const bool valid_w = (h_vblk < hot_total_vblk);
        const int64_t qb = static_cast<int64_t>(h_vblk) * N_SG128 * 3 * 32;
        const int64_t sb = static_cast<int64_t>(h_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
        uint32_t sp = 0u;
        if (valid_w) {
            q0 = ld_ef_u4(W_q3_hot + qb + lane + 0 * 32, pol);
            q1 = ld_ef_u4(W_q3_hot + qb + lane + 1 * 32, pol);
            q2 = ld_ef_u4(W_q3_hot + qb + lane + 2 * 32, pol);
            sp = ld_ef_u32(W_s3_hot + sb + lane, pol);
        }
        load_sx_stage(0, 0);
        __syncthreads();

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            const int cur_b = sg & 1;
            const int nxt_b = cur_b ^ 1;
            uint4 nq0 = make_uint4(0, 0, 0, 0), nq1 = make_uint4(0, 0, 0, 0), nq2 = make_uint4(0, 0, 0, 0);
            uint32_t nsp = 0u;
            if (sg + 1 < N_SG128) {
                if (valid_w) {
                    const int64_t qoff = qb + static_cast<int64_t>(sg + 1) * 96 + lane;
                    nq0 = ld_ef_u4(W_q3_hot + qoff + 0 * 32, pol);
                    nq1 = ld_ef_u4(W_q3_hot + qoff + 1 * 32, pol);
                    nq2 = ld_ef_u4(W_q3_hot + qoff + 2 * 32, pol);
                    nsp = ld_ef_u32(W_s3_hot + sb + static_cast<int64_t>(sg + 1) * 32 + lane, pol);
                }
                load_sx_stage(nxt_b, sg + 1);
            }
            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    uint32_t u0, u1, u2;
                    if      (g4 == 0) { u0 = q0.x; u1 = q0.y; u2 = q0.z; }
                    else if (g4 == 1) { u0 = q0.w; u1 = q1.x; u2 = q1.y; }
                    else if (g4 == 2) { u0 = q1.z; u1 = q1.w; u2 = q2.x; }
                    else              { u0 = q2.y; u1 = q2.z; u2 = q2.w; }
                    const __half2 sc = __float2half2_rn(decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                    const int xoff = g4 * 16;
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi, b1_hi, b0_2, b1_2, b0_3, b1_3;
                        ldmatrix_x2(b0, b1, &s_X[cur_b][xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_hi, b1_hi, &s_X[cur_b][8 + xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_2, b1_2, &s_X[cur_b][16 + xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_3, b1_3, &s_X[cur_b][24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        __half2 wh[8];
                        unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
#pragma unroll
                        for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi, b1_hi, b0_2, b1_2, b0_3, b1_3;
                        ldmatrix_x2(b0, b1, &s_X[cur_b][xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_hi, b1_hi, &s_X[cur_b][8 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_2, b1_2, &s_X[cur_b][16 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_3, b1_3, &s_X[cur_b][24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            q0 = nq0; q1 = nq1; q2 = nq2; sp = nsp;
            __syncthreads();
        }
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_hot_ids[h_vblk * 32 + lane]) : 0u;
        flush_warp_local(vgid, valid_w, ws2_3b, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if (M > 8)  flush_warp_local(vgid, valid_w, ws2_3b, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if (M > 16) flush_warp_local(vgid, valid_w, ws2_3b, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        if (M > 24) flush_warp_local(vgid, valid_w, ws2_3b, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }

    const int c_start = (blockIdx.x + (hot_total_tiles % CTA_GRID)) % CTA_GRID;
#pragma unroll 1
    for (int t_idx = c_start; t_idx < cold_tiles; t_idx += CTA_GRID) {
        const int c_vblk = t_idx * 4 + wid;
        const bool valid_w = (c_vblk < cold_vblk);
        const int64_t qb = static_cast<int64_t>(c_vblk) * N_SG128 * 32;

        float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
        float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
        float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
        float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
        float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
        float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

        uint4 q0 = valid_w ? ld_ef_u4(W_q1 + qb + lane, pol) : make_uint4(0, 0, 0, 0);
        load_sx_stage(0, 0);
        __syncthreads();

#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            const int cur_b = sg & 1;
            const int nxt_b = cur_b ^ 1;
            uint4 nq0 = make_uint4(0, 0, 0, 0);
            if (sg + 1 < N_SG128) {
                if (valid_w) nq0 = ld_ef_u4(W_q1 + qb + static_cast<int64_t>(sg + 1) * 32 + lane, pol);
                load_sx_stage(nxt_b, sg + 1);
            }
            if (valid_w) {
#pragma unroll 1
                for (int g4 = 0; g4 < 4; ++g4) {
                    const uint32_t u = (g4 == 0) ? q0.x : ((g4 == 1) ? q0.y : ((g4 == 2) ? q0.z : q0.w));
                    const int xoff = g4 * 16;
                    {
                        store16_u1_sW(u & 0xFFFFu, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi, b1_hi, b0_2, b1_2, b0_3, b1_3;
                        ldmatrix_x2(b0, b1, &s_X[cur_b][xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_hi, b1_hi, &s_X[cur_b][8 + xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_2, b1_2, &s_X[cur_b][16 + xb_r][xoff + xb_c0]);
                        ldmatrix_x2(b0_3, b1_3, &s_X[cur_b][24 + xb_r][xoff + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                    {
                        store16_u1_sW(u >> 16, &s_W[wid][lane][0], sw_lane);
                        __syncwarp();
                        uint32_t a0, a1, a2, a3, b0, b1, b0_hi, b1_hi, b0_2, b1_2, b0_3, b1_3;
                        ldmatrix_x2(b0, b1, &s_X[cur_b][xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_hi, b1_hi, &s_X[cur_b][8 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_2, b1_2, &s_X[cur_b][16 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x2(b0_3, b1_3, &s_X[cur_b][24 + xb_r][xoff + 8 + xb_c0]);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                        ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                        mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                        mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                        mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                    }
                }
            }
            q0 = nq0;
            __syncthreads();
        }
        const int c_row = c_vblk * 32 + lane;
        const uint32_t vgid = valid_w ? static_cast<uint32_t>(W_cold_ids[c_row]) : 0u;
        const float row_sc = valid_w ? __half2float(W_rs1[c_row]) : 0.0f;
        flush_warp_local(vgid, valid_w, row_sc, 0, min(8, M), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if (M > 8)  flush_warp_local(vgid, valid_w, row_sc, 8, min(8, M - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if (M > 16) flush_warp_local(vgid, valid_w, row_sc, 16, min(8, M - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        if (M > 24) flush_warp_local(vgid, valid_w, row_sc, 24, min(8, M - 24), f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }

    __syncthreads();
    for (int m = wid; m < M; m += 4) {
        uint64_t top = s_wtop[0][m][lane];
        top = warp_merge_top32_desc(top, s_wtop[1][m][lane], lane);
        top = warp_merge_top32_desc(top, s_wtop[2][m][lane], lane);
        top = warp_merge_top32_desc(top, s_wtop[3][m][lane], lane);
        cta_top32[(static_cast<int64_t>(m) * CTA_GRID + blockIdx.x) * 32 + lane] = top;
    }
}

}  // namespace thor_head1b

// ============================================================================
// 1. Load-Time GPU Quantizers (< 10 ms total on Thor from BF16 lm_head)
// ============================================================================

// Pass 1 (streamed in chunks of chunk_rows from BF16 lm_head):
//   - Cold rows (row_slot >= 0): Had-32 -> 1.008-bit sign bits + unbiased FP16 scale directly into W_q1/W_rs1.
//   - Hot rows  (row_slot <  0): Had-32 -> float hot_had[h_slot, 2048] + global hot_amax_u32 atomicMax.
// Grid: ((chunk_rows + 3) / 4), Block: 128 (4 warps/CTA, 1 warp/row).
extern "C" __global__ void __launch_bounds__(128) tf_thor_head1b_quant_pass1_k(
    const __nv_bfloat16* __restrict__ src_bf16,
    const int32_t* __restrict__ row_slot,
    int row0,
    int chunk_rows,
    uint4* __restrict__ W_q1,
    __half* __restrict__ W_rs1,
    float* __restrict__ hot_had,
    unsigned int* __restrict__ hot_amax_u32
) {
    using namespace thor_head1b;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r_local = blockIdx.x * 4 + wid;
    if (r_local >= chunk_rows) return;

    const int gid = row0 + r_local;
    const int slot = row_slot[gid];
    const __nv_bfloat16* src_row = src_bf16 + static_cast<size_t>(r_local) * K_DIM;

    if (slot >= 0) {
        const int n_blk = slot >> 5;
        const int r_lane = slot & 31;
        float sum_sq = 0.0f;
        float sum_abs = 0.0f;
#pragma unroll 1
        for (int sg = 0; sg < N_SG128; ++sg) {
            uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
            {
                const float h = had32_warp(__bfloat162float(src_row[(sg * 4 + 0) * 32 + lane]), lane);
                sum_sq = fmaf(h, h, sum_sq);
                sum_abs += fabsf(h);
                w0 = __ballot_sync(0xffffffffu, h < 0.0f);
            }
            {
                const float h = had32_warp(__bfloat162float(src_row[(sg * 4 + 1) * 32 + lane]), lane);
                sum_sq = fmaf(h, h, sum_sq);
                sum_abs += fabsf(h);
                w1 = __ballot_sync(0xffffffffu, h < 0.0f);
            }
            {
                const float h = had32_warp(__bfloat162float(src_row[(sg * 4 + 2) * 32 + lane]), lane);
                sum_sq = fmaf(h, h, sum_sq);
                sum_abs += fabsf(h);
                w2 = __ballot_sync(0xffffffffu, h < 0.0f);
            }
            {
                const float h = had32_warp(__bfloat162float(src_row[(sg * 4 + 3) * 32 + lane]), lane);
                sum_sq = fmaf(h, h, sum_sq);
                sum_abs += fabsf(h);
                w3 = __ballot_sync(0xffffffffu, h < 0.0f);
            }
            if (lane == 0) {
                W_q1[(static_cast<size_t>(n_blk) * N_SG128 + sg) * 32 + r_lane] = make_uint4(w0, w1, w2, w3);
            }
        }
        sum_sq = warp_sum(sum_sq);
        sum_abs = warp_sum(sum_abs);
        if (lane == 0) {
            const float rs = (sum_abs > 1e-12f) ? (sum_sq / sum_abs) : 0.0f;
            W_rs1[slot] = __float2half_rn(rs);
        }
    } else {
        const int h_slot = -slot - 1;
        float* dst = hot_had + static_cast<size_t>(h_slot) * K_DIM;
        float am = 0.0f;
#pragma unroll 1
        for (int g = 0; g < N_GRP32; ++g) {
            const float h = had32_warp(__bfloat162float(src_row[g * 32 + lane]), lane);
            dst[g * 32 + lane] = h;
            am = fmaxf(am, fabsf(h));
        }
        am = warp_max(am);
        if (lane == 0 && am > 0.0f) {
            atomicMax(hot_amax_u32, __float_as_uint(am));
        }
    }
}

namespace thor_head1b {

__device__ __forceinline__ float lm3_mult(int mi) {
    switch (mi) {
        case 0: return 0.55f;
        case 1: return 0.65f;
        case 2: return 0.74f;
        case 3: return 0.82f;
        case 4: return 0.90f;
        case 5: return 0.96f;
        case 6: return 1.02f;
        case 7: return 1.10f;
        default: return 1.20f;
    }
}

__device__ __forceinline__ void quant_g32_hot3b(
    const float* __restrict__ row, int g_idx, int lane, float ws2,
    uint32_t& wa, uint32_t& wb, uint32_t& wc, uint8_t& out_sfp8
) {
    const float v = row[g_idx * 32 + lane];
    const float g_amax = warp_max(fabsf(v));
    uint32_t best_q = 0u;
    uint8_t best_sfp8 = 0u;
    if (g_amax > 1e-20f) {
        const float base_s = g_amax / (2.15195f * ws2);
        float best_err = 1e30f;
        best_sfp8 = encode_fp8_e4m3(base_s);
        uint8_t prev_sfp8 = 255u;
#pragma unroll
        for (int mi = 0; mi < 9; ++mi) {
            const uint8_t s_fp8 = encode_fp8_e4m3(base_s * lm3_mult(mi));
            if (mi > 0 && s_fp8 == prev_sfp8) continue;
            prev_sfp8 = s_fp8;
            const float eff_s = decode_fp8_e4m3(s_fp8) * ws2;
            if (eff_s <= 1e-20f) continue;
            float dq = 0.0f;
            const uint32_t q = f32_to_u3_lm(v / eff_s, dq);
            const float diff = v - dq * eff_s;
            const float err = warp_sum(diff * diff);
            if (err < best_err) {
                best_err = err;
                best_sfp8 = s_fp8;
                best_q = q;
            }
        }
    }
    uint32_t my_a = 0u, my_b = 0u, my_c = 0u;
    if (lane < 10)       { my_a = (best_q & 7u) << (3 * lane); }
    else if (lane < 20)  { my_b = (best_q & 7u) << (3 * (lane - 10)); }
    else if (lane < 30)  { my_c = (best_q & 7u) << (3 * (lane - 20)); }
    else if (lane == 30) { my_a = (best_q & 3u) << 30; my_c = ((best_q >> 2) & 1u) << 30; }
    else                 { my_b = (best_q & 3u) << 30; my_c = ((best_q >> 2) & 1u) << 31; }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        my_a |= __shfl_xor_sync(0xffffffffu, my_a, o);
        my_b |= __shfl_xor_sync(0xffffffffu, my_b, o);
        my_c |= __shfl_xor_sync(0xffffffffu, my_c, o);
    }
    wa = my_a; wb = my_b; wc = my_c;
    out_sfp8 = best_sfp8;
}

}  // namespace thor_head1b

// Pass 2 (all hot rows on GPU): 9-multiplier MSE-32 Gaussian Lloyd-Max 3-bit packing into W_q3_hot / W_s3_hot.
// Grid: ((hot_total + 3) / 4), Block: 128 (4 warps/CTA, 1 warp/row).
extern "C" __global__ void __launch_bounds__(128) tf_thor_head1b_quant_hot3b_k(
    const float* __restrict__ hot_had,
    int hot_total,
    const unsigned int* __restrict__ hot_amax_u32,
    uint4* __restrict__ W_q3_hot,
    uint32_t* __restrict__ W_s3_hot,
    float* __restrict__ out_ws2
) {
    using namespace thor_head1b;
    const float amax = __uint_as_float(*hot_amax_u32);
    const float ws2 = fmaxf(amax / (2.15195f * 448.0f), 1e-12f);
    if (blockIdx.x == 0 && threadIdx.x == 0 && out_ws2) *out_ws2 = ws2;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + wid;
    if (r >= hot_total) return;

    const int n_blk = r >> 5;
    const int r_lane = r & 31;
    const float* row = hot_had + static_cast<size_t>(r) * K_DIM;

#pragma unroll 1
    for (int sg = 0; sg < N_SG128; ++sg) {
        uint32_t a0, b0, c0, a1, b1, c1, a2, b2, c2, a3, b3, c3;
        uint8_t s0, s1, s2, s3;
        quant_g32_hot3b(row, sg * 4 + 0, lane, ws2, a0, b0, c0, s0);
        quant_g32_hot3b(row, sg * 4 + 1, lane, ws2, a1, b1, c1, s1);
        quant_g32_hot3b(row, sg * 4 + 2, lane, ws2, a2, b2, c2, s2);
        quant_g32_hot3b(row, sg * 4 + 3, lane, ws2, a3, b3, c3, s3);
        if (lane == 0) {
            const size_t q_base = (static_cast<size_t>(n_blk) * N_SG128 + sg) * 3 * 32;
            W_q3_hot[q_base + 0 * 32 + r_lane] = make_uint4(a0, b0, c0, a1);
            W_q3_hot[q_base + 1 * 32 + r_lane] = make_uint4(b1, c1, a2, b2);
            W_q3_hot[q_base + 2 * 32 + r_lane] = make_uint4(c2, a3, b3, c3);
            W_s3_hot[(static_cast<size_t>(n_blk) * N_SG128 + sg) * 32 + r_lane] =
                static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8) |
                (static_cast<uint32_t>(s2) << 16) | (static_cast<uint32_t>(s3) << 24);
        }
    }
}

// ============================================================================
// 2. Runtime Stage-0 / Stage-1 / Stage-2 Tiered Had-32 lm_head Kernels
// ============================================================================

// Overflow-proof Had-32 pre-rotation (K = 2048): 1 CTA/token -> L2-resident FP16x2 + per-token scale.
// Grid: (M), Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) tf_thor_head1b_prerot_k(
    const __nv_bfloat16* __restrict__ X,
    __half2* __restrict__ X_had_h2,
    float* __restrict__ X_sc,
    int M
) {
    using namespace thor_head1b;
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* row = X + static_cast<int64_t>(m) * K_DIM;

    float hv[8];
    float am = 0.0f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float h = had32_warp(__bfloat162float(row[g * 32 + lane]), lane);
        hv[p] = h;
        am = fmaxf(am, fabsf(h));
    }
    am = warp_max(am);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) {
            const float sc = fmaxf(v * (1.0f / 512.0f), 1e-6f);
            sw[0] = sc;
            if (X_sc) X_sc[m] = sc;
        }
    }
    __syncthreads();
    const float inv = X_sc ? (1.0f / sw[0]) : 1.0f;
    __half2* dst = X_had_h2 + static_cast<int64_t>(m) * (K_DIM >> 1);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g = wid * 8 + p;
        const float vs = hv[p] * inv;
        const float partner = __shfl_xor_sync(0xffffffffu, vs, 1);
        if ((lane & 1) == 0) {
            dst[g * 16 + (lane >> 1)] = __floats2half2_rn(vs, partner);
        }
    }
}

// Stage-1 Persistent Had-32 TC Top-32/CTA Scanner: M <= 8 (M_TILES = 1, 6 CTAs/SM -> 2 exact waves on Thor 20 SMs).
// Grid: (240), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 6) tf_thor_head1b_stage1_m8_k(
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
    thor_head1b::stage1_impl<1>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

// Stage-1 Persistent Had-32 TC Top-32/CTA Scanner: 9 <= M <= 16 (M_TILES = 2, 6 CTAs/SM -> 2 exact waves on Thor 20 SMs).
// Grid: (240), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 6) tf_thor_head1b_stage1_m16_k(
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
    thor_head1b::stage1_impl<2>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

// V20 Stage-1 Persistent Had-32 TC Top-32/CTA Scanner: 17 <= M <= 32 (M_TILES = 4, 4 CTAs/SM -> 3 exact waves on Thor 20 SMs).
// Reads 46 MB tiered head ONCE for M = 17..32 (Slot-SAM copy ramps, DSpark-24 M=17..24) instead of falling back to 524 MB MX8!
// Grid: (240), Block: 128.
extern "C" __global__ void __launch_bounds__(128, 4) tf_thor_head1b_stage1_m32_k(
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
    thor_head1b::stage1_impl<4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b,
        W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}


// V24 Strike 3 Saturated Stage-1 Exports (`TF_THOR_V24_HEAD1B_SAT=1`, default OFF)
extern "C" __global__ void __launch_bounds__(128, 6) tf_thor_head1b_stage1_m4_v24_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot, const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1, const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24_preloaded_impl<4, 4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(128, 5) tf_thor_head1b_stage1_m8_v24_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot, const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1, const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24_preloaded_impl<8, 4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(256, 2) tf_thor_head1b_stage1_m16_v24_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot, const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1, const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24_preloaded_impl<16, 8>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_thor_head1b_stage1_m32_v24_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot, const int32_t* __restrict__ W_hot_ids,
    int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1, const int32_t* __restrict__ W_cold_ids,
    uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24_m32_impl(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

// Fast vectorized -inf fill for out_logits [M, V] bf16 (only launched when full-row scatter is needed, e.g. k > 1 or best_out == 0).
// Grid: min(240, (total_elems/8 + 255)/256), Block: 256.

#include "thor_head1b_v25_lut.cuh"
#include "thor_head1b_v25_lut2.cuh"

extern "C" __global__ void __launch_bounds__(128, 8) tf_thor_head1b_stage1_m1_v24v2_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24v2_reg_impl<1>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(128, 6) tf_thor_head1b_stage1_m4_v24v2_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b::stage1_v24v2_reg_impl<4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(256) tf_thor_head1b_fill_ninf_k(
    __nv_bfloat16* __restrict__ y,
    int total_elems
) {
    const int total_u4 = total_elems >> 3;
    uint4* dst = reinterpret_cast<uint4*>(y);
    const uint4 ninf = make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < total_u4; i += stride) {
        dst[i] = ninf;
    }
}

// Fused Stage-2: Exact 1-CTA Top-128 Merge (240 x 32 -> 128) + Exact BF16 qmmf.packBf16 Refinement
// + optional scatter to out_logits [M, V] bf16 and/or direct [M, 4] fp32 best_out ([top, lse, idx_bits, 0]).
// Grid: (M), Block: 256 (8 warps, ~9.5 KB SMEM, 0 spills, 100% CUDA-graph safe!).
extern "C" __global__ void __launch_bounds__(256, 4) tf_thor_head1b_merge_refine_k(
    const uint64_t* __restrict__ cta_top32,     // [M, 240, 32]
    const __nv_bfloat16* __restrict__ X,        // [M, K]
    int ldx,
    const unsigned char* __restrict__ W_packed, // qmmf.packBf16 layout
    int K,
    float scale,
    int V,
    __nv_bfloat16* __restrict__ out_logits,     // [M, V] bf16 (nullable when direct_best)
    float* __restrict__ best_out                // [M, 4] fp32 (nullable when out_logits only)
) {
    using namespace thor_head1b;
    static_assert(CTA_GRID % 8 == 0, "CTA_GRID must be divisible by 8 warps");
    constexpr int B_PER_W = CTA_GRID / 8;

    const int m = blockIdx.x;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t base = static_cast<int64_t>(m) * CTA_GRID * 32;

    __shared__ uint64_t s_w[8][4][32];  // 8192 B
    __shared__ int32_t s_cids[REFINE_CANDS];
    __shared__ unsigned short s_bf16[REFINE_CANDS];

    // Step 1: 8-warp parallel merge of 240 x 32 -> exact global Top-128
    uint64_t r0 = cta_top32[base + (wid * B_PER_W + 0) * 32 + lane];
    uint64_t r1 = 0ULL, r2 = 0ULL, r3 = 0ULL;
#pragma unroll 1
    for (int blk = 1; blk < B_PER_W; ++blk) {
        warp_merge_top128_desc(r0, r1, r2, r3, cta_top32[base + (wid * B_PER_W + blk) * 32 + lane], lane);
    }
    s_w[wid][0][lane] = r0;
    s_w[wid][1][lane] = r1;
    s_w[wid][2][lane] = r2;
    s_w[wid][3][lane] = r3;
    __syncthreads();

    if (wid < 4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 4][k][lane], lane);
        s_w[wid][0][lane] = r0;
        s_w[wid][1][lane] = r1;
        s_w[wid][2][lane] = r2;
        s_w[wid][3][lane] = r3;
    }
    __syncthreads();

    if (wid < 2) {
#pragma unroll
        for (int k = 0; k < 4; ++k) warp_merge_top128_desc(r0, r1, r2, r3, s_w[wid + 2][k][lane], lane);
        s_w[wid][0][lane] = r0;
        s_w[wid][1][lane] = r1;
        s_w[wid][2][lane] = r2;
        s_w[wid][3][lane] = r3;
    }
    __syncthreads();

    if (wid == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) warp_merge_top128_desc(r0, r1, r2, r3, s_w[1][k][lane], lane);
        auto extract_id = [V](uint64_t pkt) -> int32_t {
            if (pkt == 0ULL) return -1;
            const uint32_t id = static_cast<uint32_t>(pkt & 0xFFFFFFFFull);
            return (id < static_cast<uint32_t>(V)) ? static_cast<int32_t>(id) : -1;
        };
        s_cids[0 + lane]  = extract_id(r0);
        s_cids[32 + lane] = extract_id(r1);
        s_cids[64 + lane] = extract_id(r2);
        s_cids[96 + lane] = extract_id(r3);
        if (lane == 0 && s_cids[0] < 0) s_cids[0] = 0;
    }
    __syncthreads();

    // Step 2: Exact BF16 scoring over all 128 candidates (8 warps x 2 groups of 8 = 128)
    const uint32_t* xr = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(m) * ldx);
    const uint2* wp = reinterpret_cast<const uint2*>(W_packed);
    const int g = lane >> 2;
    const int t = lane & 3;
#pragma unroll 1
    for (int it = 0; it < 2; ++it) {
        const int base_c = (wid * 2 + it) * 8;
        const int32_t raw_col = s_cids[base_c + g];
        const int col = (raw_col >= 0) ? raw_col : 0;
        float v0, v1;
        exact8_bf16(xr, wp, K, col, lane, v0, v1);
        if (lane < 4) {
            const int j0 = base_c + 2 * t;
            const int j1 = j0 + 1;
            const unsigned short b0 = (s_cids[j0] >= 0) ? __bfloat16_as_ushort(__float2bfloat16_rn(v0 * scale)) : 0xFF80u;
            const unsigned short b1 = (s_cids[j1] >= 0) ? __bfloat16_as_ushort(__float2bfloat16_rn(v1 * scale)) : 0xFF80u;
            s_bf16[j0] = b0;
            s_bf16[j1] = b1;
        }
    }
    __syncthreads();

    // Step 3: Scatter exact BF16 refined logits into out_logits (when requested)
    if (out_logits != nullptr && tid < REFINE_CANDS) {
        const int32_t cid = s_cids[tid];
        if (cid >= 0) {
            out_logits[static_cast<size_t>(m) * V + cid] = __ushort_as_bfloat16(s_bf16[tid]);
        }
    }

    // Step 4: Direct [top_val, lse, top_idx_bits, 0] reduction (when requested)
    if (best_out != nullptr && wid == 0) {
        float mv = -CUDART_INF_F;
        int mi = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + j * 32;
            const int32_t cid = s_cids[idx];
            if (cid >= 0) {
                const float v = __bfloat162float(__ushort_as_bfloat16(s_bf16[idx]));
                if (v > mv || (v == mv && cid < mi)) {
                    mv = v;
                    mi = cid;
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, mv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, mi, o);
            if (ov > mv || (ov == mv && oi < mi)) {
                mv = ov;
                mi = oi;
            }
        }
        const float top = mv;
        const int top_i = mi;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + j * 32;
            if (s_cids[idx] >= 0) {
                const float v = __bfloat162float(__ushort_as_bfloat16(s_bf16[idx]));
                sum += expf(v - top);
            }
        }
        sum = warp_sum(sum);
        if (lane == 0) {
            best_out[m * 4 + 0] = top;
            best_out[m * 4 + 1] = top + logf(sum);
            best_out[m * 4 + 2] = __int_as_float(top_i);
            best_out[m * 4 + 3] = 0.0f;
        }
    }
}

// ============================================================================
// 3. Zero-Bubble Graph-Safe Device-Argument Rollback & Control Kernels
// ============================================================================

namespace thor_head1b {

__device__ __forceinline__ void late_roll_job_body(const RollJob& j, int keep) {
    const int ch8 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const bool aligned =
        ((reinterpret_cast<uintptr_t>(j.win) | reinterpret_cast<uintptr_t>(j.hist) |
          reinterpret_cast<uintptr_t>(j.rows)) & 15u) == 0u &&
        ((j.c & 7) == 0) && ((j.stride & 7) == 0);
    if (aligned) {
        const int c8 = j.c >> 3;
        if (ch8 >= c8) return;
        const long long s8 = j.stride >> 3;
        uint4* __restrict__ win4 = reinterpret_cast<uint4*>(j.win);
        const uint4* __restrict__ hist4 = reinterpret_cast<const uint4*>(j.hist);
        const uint4* __restrict__ rows4 = reinterpret_cast<const uint4*>(j.rows);
        for (int r = 0; r < j.taps; ++r) {
            const int src = r + keep;
            win4[static_cast<long long>(r) * c8 + ch8] = (src < j.taps)
                ? hist4[static_cast<long long>(src) * c8 + ch8]
                : rows4[static_cast<long long>(src - j.taps) * s8 + ch8];
        }
    } else {
        const int ch0 = ch8 * 8;
        if (ch0 >= j.c) return;
        const int end = min(j.c, ch0 + 8);
        for (int r = 0; r < j.taps; ++r) {
            const int src = r + keep;
            for (int ch = ch0; ch < end; ++ch) {
                j.win[static_cast<long long>(r) * j.c + ch] = (src < j.taps)
                    ? j.hist[static_cast<long long>(src) * j.c + ch]
                    : j.rows[static_cast<long long>(src - j.taps) * j.stride + ch];
            }
        }
    }
}

__device__ __forceinline__ void late_ctl_advance_body(
    unsigned int* __restrict__ dst_ctl, int keep, int late_rows, int store_above
) {
    if (keep <= 0) return;
    const unsigned int w = *dst_ctl;
    unsigned int first = w & 0xffffu;
    unsigned int np = w >> 16;
    if (static_cast<int>(np) > store_above) {
        first = (first + np) % static_cast<unsigned int>(late_rows);
        np = static_cast<unsigned int>(keep);
    } else {
        np += static_cast<unsigned int>(keep);
    }
    *dst_ctl = first | (np << 16);
}

}  // namespace thor_head1b

// Graph-safe device-scalar rollback: reads *kept_n_dev on GPU (no-op if keep <= 0 || keep >= max_rows).
// Grid: ((widest + 2047) / 2048, n_jobs), Block: 256 (vectorized uint4 = 8 BF16/thread).
extern "C" __global__ void __launch_bounds__(256) tf_thor_late_roll_dev_k(
    const thor_head1b::RollJob* __restrict__ jobs,
    int n_jobs,
    const int* __restrict__ kept_n_dev,
    int max_rows
) {
    const int keep = *kept_n_dev;
    if (keep <= 0 || keep >= max_rows) return;
    const int ji = static_cast<int>(blockIdx.y);
    if (ji >= n_jobs) return;
    thor_head1b::late_roll_job_body(jobs[ji], keep);
}

// Graph-safe 1-thread device copy for RecoverSSM journal control word (replaces ungraphed cuMemsetD32Async).
// Grid: 1, Block: 1.
extern "C" __global__ void __launch_bounds__(32) tf_thor_late_ctl_dev_k(
    unsigned int* __restrict__ dst_ctl,
    const unsigned int* __restrict__ src_ctl_dev
) {
    if (threadIdx.x == 0) *dst_ctl = *src_ctl_dev;
}

// Graph-safe 1-thread on-GPU RecoverSSM ring journal advance from *kept_n_dev (for fully device-chained verify->roll->absorb).
// Grid: 1, Block: 1.
extern "C" __global__ void __launch_bounds__(32) tf_thor_late_ctl_advance_dev_k(
    unsigned int* __restrict__ dst_ctl,
    const int* __restrict__ kept_n_dev,
    int late_rows,
    int store_above
) {
    if (threadIdx.x == 0) {
        thor_head1b::late_ctl_advance_body(dst_ctl, *kept_n_dev, late_rows, store_above);
    }
}

// Fused device-scalar rollback + RecoverSSM ring journal advance in 1 graph-safe launch.
// Grid: ((widest + 2047) / 2048, n_jobs), Block: 256.
extern "C" __global__ void __launch_bounds__(256) tf_thor_late_roll_and_ctl_dev_k(
    const thor_head1b::RollJob* __restrict__ jobs,
    int n_jobs,
    const int* __restrict__ kept_n_dev,
    int max_rows,
    unsigned int* __restrict__ dst_ctl,
    int late_rows,
    int store_above
) {
    const int keep = *kept_n_dev;
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && dst_ctl != nullptr) {
        thor_head1b::late_ctl_advance_body(dst_ctl, keep, late_rows, store_above);
    }
    if (keep <= 0 || keep >= max_rows) return;
    const int ji = static_cast<int>(blockIdx.y);
    if (ji >= n_jobs) return;
    thor_head1b::late_roll_job_body(jobs[ji], keep);
}


// ============================================================================
// V19 Lever C: Certified Cauchy-Schwarz + Rank-32 Residual PCA LM-Head Stage-1
//   Attributed to ALDRISE (@robertjala, Apache-2.0: q4_lm_cert_pca32_format.h &
//   q4_weight_loader.cpp). Replaces Mx8Stage1 (524 MB) at M = 17..64 with a single-pass
//   NVFP4 + BF16 Rank-32 residual Stage-1 (302 MB, 1.73x lower DRAM traffic, 0-miss
//   mathematically certified argmax & top-k via Head2's existing Stage-2 pick_ex/exact_ex).
//   100% native sm_110a (cvt.rn.f16x2.e2m1x2 + mma.sync.aligned.m16n8k16, 0 spills).
// ============================================================================

namespace thor_pca32 {

__device__ __forceinline__ uint32_t f32_to_fp4_e2m1_nibble(float x) {
    const uint32_t s = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint32_t code;
    if      (a <= 0.25f) code = 0u;
    else if (a <  0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a <  1.75f) code = 3u;
    else if (a <= 2.50f) code = 4u;
    else if (a <  3.50f) code = 5u;
    else if (a <= 5.00f) code = 6u;
    else                 code = 7u;
    return s | code;
}

__device__ __forceinline__ float uint4_bf16_amax(uint4 v) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    return m;
}

__device__ __forceinline__ uint32_t pack8_bf16_to_fp4(uint4 v, float inv) {
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint32_t w = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(b2[i]);
        w |= f32_to_fp4_e2m1_nibble(f.x * inv) << (i * 8);
        w |= f32_to_fp4_e2m1_nibble(f.y * inv) << (i * 8 + 4);
    }
    return w;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t ld_cs_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void decode_fp8x2_h2(uint16_t sp, __half2& sc0, __half2& sc1) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sp), __NV_E4M3);
    __half2 h;
    memcpy(&h, &r, 4);
    sc0 = __low2half2(h);
    sc1 = __high2half2(h);
}

__device__ __forceinline__ void unpack16_fp4_h2(uint2 w, __half2 h[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2_raw r0 = __nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((w.x >> (i * 8)) & 0xFFu), __NV_E2M1);
        const __half2_raw r1 = __nv_cvt_fp4x2_to_halfraw2(
            static_cast<__nv_fp4x2_storage_t>((w.y >> (i * 8)) & 0xFFu), __NV_E2M1);
        memcpy(&h[i],     &r0, 4);
        memcpy(&h[4 + i], &r1, 4);
    }
}

__device__ __forceinline__ void unpack16_bf16_to_h2(uint4 v0, uint4 v1, __half2 h[8]) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(b0[i]);
        const float2 f1 = __bfloat1622float2(b1[i]);
        h[i]     = __floats2half2_rn(f0.x, f0.y);
        h[4 + i] = __floats2half2_rn(f1.x, f1.y);
    }
}

template <int M_TILES>
__device__ __forceinline__ void pca32_stage1_m32_body(
    const __half2* __restrict__ X_h2,      // [M, 1024]
    const float* __restrict__ X_sc,        // [M]
    const __half2* __restrict__ U_h2,      // [M, 16]
    const float* __restrict__ U_sc,        // [M]
    const uint4* __restrict__ W_q,         // [V/32, 64, 32]
    const uint16_t* __restrict__ W_s,      // [V/32, 64, 32]
    const __nv_bfloat16* __restrict__ C,   // [V, 32] BF16 row-major
    __nv_bfloat16* __restrict__ Out,       // [M, V] BF16
    float ws2,
    int M,
    int V
) {
    constexpr int M_CAP = M_TILES * 8;
    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int cta_row0 = static_cast<int>(blockIdx.x) * 128;
    const int n_blk = static_cast<int>(blockIdx.x) * 4 + wid;
    const int w_row0 = n_blk * 32;
    const bool valid_w = (w_row0 < V);
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;

    __shared__ alignas(16) __half2 s_X[M_CAP][36];
    __shared__ alignas(16) __half2 s_W[4][32][8];
    __shared__ float s_z[M_CAP][129];
    __shared__ float s_xsc[M_CAP];
    __shared__ float s_usc[M_CAP];

    if (tid < M_CAP) {
        s_xsc[tid] = (tid < M) ? (ws2 * X_sc[tid]) : 0.0f;
        s_usc[tid] = (tid < M) ? U_sc[tid] : 0.0f;
    }

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    // Phase 1: NVFP4 Pass-1 GEMM (W_hat * h) -> registers
#pragma unroll 1
    for (int gp = 0; gp < 64; gp += 2) {
        const int64_t off0 = w_base + gp * 32 + lane;
        const uint4 wq0 = valid_w ? ld_cs_u4(W_q + off0) : make_uint4(0, 0, 0, 0);
        const uint4 wq1 = valid_w ? ld_cs_u4(W_q + off0 + 32) : make_uint4(0, 0, 0, 0);
        const uint16_t sp0 = valid_w ? ld_cs_u16(W_s + off0) : 0u;
        const uint16_t sp1 = valid_w ? ld_cs_u16(W_s + off0 + 32) : 0u;

        for (int idx = tid; idx < M_CAP * 8; idx += 128) {
            const int m = idx >> 3;
            const int c4 = idx & 7;
            const uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * 1024 + gp * 16)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
        }
        __syncthreads();

        if (valid_w) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint4 wq = (p == 0) ? wq0 : wq1;
                const uint16_t sp = (p == 0) ? sp0 : sp1;
                const int xoff = p * 16;
                __half2 sc0, sc1;
                decode_fp8x2_h2(sp, sc0, sc1);
                {
                    __half2 wh[8];
                    unpack16_fp4_h2(make_uint2(wq.x, wq.y), wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    thor_head1b::ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 2) thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 3) thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
                    if constexpr (M_TILES >= 4) thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
                {
                    __half2 wh[8];
                    unpack16_fp4_h2(make_uint2(wq.z, wq.w), wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
                    thor_head1b::ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 2) thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 3) thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c]);
                    if constexpr (M_TILES >= 4) thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + 8 + xb_c]);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
        }
        __syncthreads();
    }

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int col0 = wid * 32 + gid;
    auto write_zhat = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        const int m0 = m_base + t4 * 2 + 0;
        const int m1 = m_base + t4 * 2 + 1;
        const float s0 = s_xsc[m0];
        const float s1 = s_xsc[m1];
        s_z[m0][col0 +  0] = r0_0 * s0; s_z[m1][col0 +  0] = r0_1 * s1;
        s_z[m0][col0 +  8] = r0_2 * s0; s_z[m1][col0 +  8] = r0_3 * s1;
        s_z[m0][col0 + 16] = r1_0 * s0; s_z[m1][col0 + 16] = r1_1 * s1;
        s_z[m0][col0 + 24] = r1_2 * s0; s_z[m1][col0 + 24] = r1_3 * s1;
    };
    write_zhat(0, c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) write_zhat(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    if constexpr (M_TILES >= 3) write_zhat(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    if constexpr (M_TILES >= 4) write_zhat(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);

    // Phase 2: Rank-32 BF16 Residual PCA Correction (C * u) in Tensor Cores -> s_z += C * u
    for (int idx = tid; idx < M_CAP * 4; idx += 128) {
        const int m = idx >> 2;
        const int c4 = idx & 3;
        const uint4 uv = (m < M)
            ? reinterpret_cast<const uint4*>(U_h2 + static_cast<int64_t>(m) * 16)[c4]
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X[m])[c4] = uv;
    }
    __syncthreads();

    if (valid_w) {
        c0_0 = c0_1 = c0_2 = c0_3 = 0.0f; c1_0 = c1_1 = c1_2 = c1_3 = 0.0f;
        d0_0 = d0_1 = d0_2 = d0_3 = 0.0f; d1_0 = d1_1 = d1_2 = d1_3 = 0.0f;
        e0_0 = e0_1 = e0_2 = e0_3 = 0.0f; e1_0 = e1_1 = e1_2 = e1_3 = 0.0f;
        f0_0 = f0_1 = f0_2 = f0_3 = 0.0f; f1_0 = f1_1 = f1_2 = f1_3 = 0.0f;
        const int crow = w_row0 + lane;
        const uint4* c_ptr = (crow < V) ? reinterpret_cast<const uint4*>(C + static_cast<int64_t>(crow) * 32) : nullptr;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const uint4 cv0 = c_ptr ? ld_cs_u4(c_ptr + s * 2 + 0) : make_uint4(0, 0, 0, 0);
            const uint4 cv1 = c_ptr ? ld_cs_u4(c_ptr + s * 2 + 1) : make_uint4(0, 0, 0, 0);
            __half2 ch[8];
            unpack16_bf16_to_h2(cv0, cv1, ch);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&ch[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&ch[4]);
            __syncwarp();
            const int xoff = s * 8;
            uint32_t a0, a1, a2, a3, b0, b1, b0_1 = 0, b1_1 = 0, b0_2 = 0, b1_2 = 0, b0_3 = 0, b1_3 = 0;
            thor_head1b::ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 2) thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[8 + xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 3) thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c]);
            if constexpr (M_TILES >= 4) thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[24 + xb_r][xoff + xb_c]);
            thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
            thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
            thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
            if constexpr (M_TILES >= 2) thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            if constexpr (M_TILES >= 3) thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            if constexpr (M_TILES >= 4) thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
            __syncwarp();
        }
        auto add_pca = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            const int m0 = m_base + t4 * 2 + 0;
            const int m1 = m_base + t4 * 2 + 1;
            const float u0 = s_usc[m0];
            const float u1 = s_usc[m1];
            s_z[m0][col0 +  0] += r0_0 * u0; s_z[m1][col0 +  0] += r0_1 * u1;
            s_z[m0][col0 +  8] += r0_2 * u0; s_z[m1][col0 +  8] += r0_3 * u1;
            s_z[m0][col0 + 16] += r1_0 * u0; s_z[m1][col0 + 16] += r1_1 * u1;
            s_z[m0][col0 + 24] += r1_2 * u0; s_z[m1][col0 + 24] += r1_3 * u1;
        };
        add_pca(0, c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        if constexpr (M_TILES >= 2) add_pca(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        if constexpr (M_TILES >= 3) add_pca(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        if constexpr (M_TILES >= 4) add_pca(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
    __syncthreads();

    // Phase 3: Coalesced BF16 store of corrected proxy logits z_tilde = W_hat*h + C*u
    const int row = cta_row0 + tid;
    if (row < V) {
        for (int m = 0; m < M; ++m) {
            Out[static_cast<int64_t>(m) * V + row] = __float2bfloat16(s_z[m][tid]);
        }
    }
}

}  // namespace thor_pca32

// Load-time GPU exact warp-32 NVFP4 quantization of lm_head.weight BF16 matching q4_weight_loader.cpp bit-for-bit.
// Grid: (V + 127) / 128, Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_thor_pca32_quant_nvfp4_k(
    const __nv_bfloat16* __restrict__ W_bf16,  // [V, 2048]
    uint4* __restrict__ W_q,                   // [V/32, 64, 32]
    uint16_t* __restrict__ W_s,                // [V/32, 64, 32]
    int V,
    float ws2
) {
    const int r = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
    if (r >= V) return;
    const int n_blk = r >> 5;
    const int lane = r & 31;
    const uint4* row4 = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(r) * 2048);
    const float inv_6ws2 = 1.0f / (6.0f * ws2);

    for (int gp = 0; gp < 64; ++gp) {
        uint32_t words[4];
        uint8_t sc[2];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const uint4 v0 = row4[gp * 4 + sub * 2 + 0];
            const uint4 v1 = row4[gp * 4 + sub * 2 + 1];
            const float amax = fmaxf(thor_pca32::uint4_bf16_amax(v0), thor_pca32::uint4_bf16_amax(v1));
            const uint8_t s_fp8 = thor_head1b::encode_fp8_e4m3(amax * inv_6ws2);
            sc[sub] = s_fp8;
            const float eff_s = thor_head1b::decode_fp8_e4m3(s_fp8) * ws2;
            const float inv = (eff_s > 1e-20f) ? (1.0f / eff_s) : 0.0f;
            words[sub * 2 + 0] = thor_pca32::pack8_bf16_to_fp4(v0, inv);
            words[sub * 2 + 1] = thor_pca32::pack8_bf16_to_fp4(v1, inv);
        }
        const int64_t dst_idx = (static_cast<int64_t>(n_blk) * 64 + gp) * 32 + lane;
        W_q[dst_idx] = make_uint4(words[0], words[1], words[2], words[3]);
        W_s[dst_idx] = static_cast<uint16_t>(sc[0]) | (static_cast<uint16_t>(sc[1]) << 8);
    }
}

// Per-call prep kernel: quantizes X[M, 2048] -> scaled FP16 X_h2, projects U = V^T X -> scaled FP16 U_h2,
// computes outward-nudged ||h||_2 into H_norm, and zeros count_buf / flag_buf for Head2 Stage-2.
// Grid: M, Block: 256.
extern "C" __global__ void __launch_bounds__(256) tf_thor_pca32_proj_prep_k(
    const __nv_bfloat16* __restrict__ X,       // [M, 2048]
    const __nv_bfloat16* __restrict__ V_bf16,  // [2048, 32]
    __half2* __restrict__ X_h2,                // [M, 1024]
    float* __restrict__ X_sc,                  // [M]
    __half2* __restrict__ U_h2,                // [M, 16]
    float* __restrict__ U_sc,                  // [M]
    float* __restrict__ H_norm,                // [M]
    uint32_t* __restrict__ count_buf,          // [M]
    uint32_t* __restrict__ flag_buf,           // [M]
    int M
) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 5;     // 0..7
    const int lane = tid & 31;

    __shared__ float s_x[2048];
    __shared__ float s_wmax[8];
    __shared__ float s_wsq[8];
    __shared__ float s_u[8][32];
    __shared__ float s_uvec[32];

    const uint4 xv = reinterpret_cast<const uint4*>(X + static_cast<int64_t>(m) * 2048)[tid];
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float loc_max = 0.0f;
    float loc_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(xb[i]);
        s_x[tid * 8 + i * 2 + 0] = f.x;
        s_x[tid * 8 + i * 2 + 1] = f.y;
        loc_max = fmaxf(loc_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        loc_sq = fmaf(f.x, f.x, fmaf(f.y, f.y, loc_sq));
    }
    const float wm = thor_head1b::warp_max(loc_max);
    const float wq = thor_head1b::warp_sum(loc_sq);
    if (lane == 0) {
        s_wmax[wid] = wm;
        s_wsq[wid] = wq;
    }
    __syncthreads();

    if (wid == 0) {
        float bm = (lane < 8) ? s_wmax[lane] : 0.0f;
        float bq = (lane < 8) ? s_wsq[lane] : 0.0f;
        bm = thor_head1b::warp_max(bm);
        bq = thor_head1b::warp_sum(bq);
        if (lane == 0) {
            const float xsc = fmaxf(bm * (1.0f / 16384.0f), 1e-12f);
            s_wmax[0] = xsc;
            X_sc[m] = xsc;
            // Tiny 0.1% outward nudge on ||h||_2 on top of r_j's 1.005x safety_mult & pick_ex |v|/256 slack.
            H_norm[m] = sqrtf(bq) * 1.001f;
            count_buf[m] = 0u;
            flag_buf[m] = 0u;
        }
    }
    __syncthreads();

    const float inv_x = 1.0f / s_wmax[0];
    __half2 xh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xh[i] = __floats2half2_rn(s_x[tid * 8 + i * 2 + 0] * inv_x, s_x[tid * 8 + i * 2 + 1] * inv_x);
    }
    reinterpret_cast<uint4*>(X_h2 + static_cast<int64_t>(m) * 1024)[tid] = *reinterpret_cast<const uint4*>(xh);

    // Project u[lane] = sum_k s_x[k] * V_bf16[k, lane] across 8 warps (256 k per warp).
    float u_acc = 0.0f;
    const int k0 = wid * 256;
    const __nv_bfloat16* v_col = V_bf16 + lane;
#pragma unroll 4
    for (int dk = 0; dk < 256; ++dk) {
        const int k = k0 + dk;
        u_acc = fmaf(s_x[k], __bfloat162float(v_col[k * 32]), u_acc);
    }
    s_u[wid][lane] = u_acc;
    __syncthreads();

    if (wid == 0) {
        float uv = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) uv += s_u[w][lane];
        s_uvec[lane] = uv;
        const float umax = thor_head1b::warp_max(fabsf(uv));
        const float usc = fmaxf(umax * (1.0f / 16384.0f), 1e-12f);
        const float inv_u = 1.0f / usc;
        if (lane == 0) U_sc[m] = usc;
        __syncwarp();
        if (lane < 16) {
            U_h2[static_cast<int64_t>(m) * 16 + lane] =
                __floats2half2_rn(s_uvec[lane * 2 + 0] * inv_u, s_uvec[lane * 2 + 1] * inv_u);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4) tf_thor_pca32_stage1_m16_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const __half2* __restrict__ U_h2,
    const float* __restrict__ U_sc,
    const uint4* __restrict__ W_q,
    const uint16_t* __restrict__ W_s,
    const __nv_bfloat16* __restrict__ C,
    __nv_bfloat16* __restrict__ Out,
    float ws2,
    int M,
    int V
) {
    thor_pca32::pca32_stage1_m32_body<2>(X_h2, X_sc, U_h2, U_sc, W_q, W_s, C, Out, ws2, M, V);
}

extern "C" __global__ void __launch_bounds__(128, 3) tf_thor_pca32_stage1_m32_k(
    const __half2* __restrict__ X_h2,
    const float* __restrict__ X_sc,
    const __half2* __restrict__ U_h2,
    const float* __restrict__ U_sc,
    const uint4* __restrict__ W_q,
    const uint16_t* __restrict__ W_s,
    const __nv_bfloat16* __restrict__ C,
    __nv_bfloat16* __restrict__ Out,
    float ws2,
    int M,
    int V
) {
    thor_pca32::pca32_stage1_m32_body<4>(X_h2, X_sc, U_h2, U_sc, W_q, W_s, C, Out, ws2, M, V);
}

// Single-pass M = 33..64 Stage-1 kernel: 1.00x DRAM read of W_q/W_s/C (302 MB total, vs Mx8Stage1 524 MB)!
// 4 warps = 2 vocab-pairs x 2 M-halves (m=0..31 and m=32..63), sharing unpacked s_W tiles -> same 32 acc regs, 0 spills!
// Grid: (V + 63) / 64, Block: 128.
extern "C" __global__ void __launch_bounds__(128, 3) tf_thor_pca32_stage1_m64_k(
    const __half2* __restrict__ X_h2,      // [M, 1024]
    const float* __restrict__ X_sc,        // [M]
    const __half2* __restrict__ U_h2,      // [M, 16]
    const float* __restrict__ U_sc,        // [M]
    const uint4* __restrict__ W_q,         // [V/32, 64, 32]
    const uint16_t* __restrict__ W_s,      // [V/32, 64, 32]
    const __nv_bfloat16* __restrict__ C,   // [V, 32] BF16 row-major
    __nv_bfloat16* __restrict__ Out,       // [M, V] BF16
    float ws2,
    int M,
    int V
) {
    const int tid = threadIdx.x;  // 0..127
    const int wid = tid >> 5;     // 0..3
    const int pair = wid >> 1;    // 0..1 (selects 32-row block)
    const int m_half = wid & 1;   // 0: m=0..31, 1: m=32..63
    const int lane = tid & 31;
    const int cta_row0 = static_cast<int>(blockIdx.x) * 64;
    const int n_blk = static_cast<int>(blockIdx.x) * 2 + pair;
    const int w_row0 = n_blk * 32;
    const bool valid_w = (w_row0 < V);
    const int64_t w_base = static_cast<int64_t>(n_blk) * 64 * 32;
    const int m_off = m_half * 32;

    __shared__ alignas(16) __half2 s_X[64][36];
    __shared__ alignas(16) __half2 s_W[4][32][8];  // [pair*2 + gp_sub]
    __shared__ float s_z[64][65];
    __shared__ float s_xsc[64];
    __shared__ float s_usc[64];

    if (tid < 64) {
        s_xsc[tid] = (tid < M) ? (ws2 * X_sc[tid]) : 0.0f;
        s_usc[tid] = (tid < M) ? U_sc[tid] : 0.0f;
    }

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;
    float f0_0 = 0.0f, f0_1 = 0.0f, f0_2 = 0.0f, f0_3 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f, f1_2 = 0.0f, f1_3 = 0.0f;

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c = ((lane >> 3) & 1) * 4;

    // Phase 1: NVFP4 Pass-1 GEMM (1.00x DRAM load: m_half=0 loads gp+0, m_half=1 loads gp+1!)
#pragma unroll 1
    for (int gp = 0; gp < 64; gp += 2) {
        const int64_t off = w_base + (gp + m_half) * 32 + lane;
        const uint4 wq = valid_w ? thor_pca32::ld_cs_u4(W_q + off) : make_uint4(0, 0, 0, 0);
        const uint16_t sp = valid_w ? thor_pca32::ld_cs_u16(W_s + off) : 0u;
        __half2 sc0, sc1;
        thor_pca32::decode_fp8x2_h2(sp, sc0, sc1);

        for (int idx = tid; idx < 64 * 8; idx += 128) {
            const int m = idx >> 3;
            const int c4 = idx & 7;
            const uint4 xv = (m < M)
                ? reinterpret_cast<const uint4*>(X_h2 + static_cast<int64_t>(m) * 1024 + gp * 16)[c4]
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_X[m])[c4] = xv;
        }

        // Sub-group 0 (k0..k15 of gp+0 and gp+1 unpacked in parallel into s_W[pair*2+0] & s_W[pair*2+1])
        {
            __half2 wh[8];
            thor_pca32::unpack16_fp4_h2(make_uint2(wq.x, wq.y), wh);
#pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc0);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncthreads();
            if (valid_w) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int wslot = pair * 2 + p;
                    const int xoff = p * 16;
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                    thor_head1b::ldmatrix_x2(b0,   b1,   &s_X[m_off +  0 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[m_off +  8 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[m_off + 16 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[m_off + 24 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0,   b1);
                    thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][16 + ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0,   b1);
                    thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
            __syncthreads();
        }
        // Sub-group 1 (k16..k31 of gp+0 and gp+1)
        {
            __half2 wh[8];
            thor_pca32::unpack16_fp4_h2(make_uint2(wq.z, wq.w), wh);
#pragma unroll
            for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc1);
            reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&wh[0]);
            reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
            __syncthreads();
            if (valid_w) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int wslot = pair * 2 + p;
                    const int xoff = p * 16 + 8;
                    uint32_t a0, a1, a2, a3, b0, b1, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
                    thor_head1b::ldmatrix_x2(b0,   b1,   &s_X[m_off +  0 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[m_off +  8 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[m_off + 16 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[m_off + 24 + xb_r][xoff + xb_c]);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0,   b1);
                    thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
                    thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
                    thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][16 + ld_r][ld_c]);
                    thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0,   b1);
                    thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
                    thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                    thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
                }
            }
            __syncthreads();
        }
    }

    const int gid = lane >> 2;
    const int t4 = lane & 3;
    const int col0 = pair * 32 + gid;
    auto write_zhat = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                          float r1_0, float r1_1, float r1_2, float r1_3) {
        const int m0 = m_off + m_base + t4 * 2 + 0;
        const int m1 = m_off + m_base + t4 * 2 + 1;
        const float s0 = s_xsc[m0];
        const float s1 = s_xsc[m1];
        s_z[m0][col0 +  0] = r0_0 * s0; s_z[m1][col0 +  0] = r0_1 * s1;
        s_z[m0][col0 +  8] = r0_2 * s0; s_z[m1][col0 +  8] = r0_3 * s1;
        s_z[m0][col0 + 16] = r1_0 * s0; s_z[m1][col0 + 16] = r1_1 * s1;
        s_z[m0][col0 + 24] = r1_2 * s0; s_z[m1][col0 + 24] = r1_3 * s1;
    };
    write_zhat(0,  c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    write_zhat(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    write_zhat(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    write_zhat(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);

    // Phase 2: Rank-32 C * u (m_half=0 loads slice 0 [0..15], m_half=1 loads slice 1 [16..31] -> 1.00x read!)
    for (int idx = tid; idx < 64 * 4; idx += 128) {
        const int m = idx >> 2;
        const int c4 = idx & 3;
        const uint4 uv = (m < M)
            ? reinterpret_cast<const uint4*>(U_h2 + static_cast<int64_t>(m) * 16)[c4]
            : make_uint4(0, 0, 0, 0);
        reinterpret_cast<uint4*>(s_X[m])[c4] = uv;
    }
    {
        const int crow = w_row0 + lane;
        const uint4* c_ptr = (crow < V) ? reinterpret_cast<const uint4*>(C + static_cast<int64_t>(crow) * 32) : nullptr;
        const uint4 cv0 = c_ptr ? thor_pca32::ld_cs_u4(c_ptr + m_half * 2 + 0) : make_uint4(0, 0, 0, 0);
        const uint4 cv1 = c_ptr ? thor_pca32::ld_cs_u4(c_ptr + m_half * 2 + 1) : make_uint4(0, 0, 0, 0);
        __half2 ch[8];
        thor_pca32::unpack16_bf16_to_h2(cv0, cv1, ch);
        reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0] = *reinterpret_cast<const uint4*>(&ch[0]);
        reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&ch[4]);
    }
    __syncthreads();

    if (valid_w) {
        c0_0 = c0_1 = c0_2 = c0_3 = 0.0f; c1_0 = c1_1 = c1_2 = c1_3 = 0.0f;
        d0_0 = d0_1 = d0_2 = d0_3 = 0.0f; d1_0 = d1_1 = d1_2 = d1_3 = 0.0f;
        e0_0 = e0_1 = e0_2 = e0_3 = 0.0f; e1_0 = e1_1 = e1_2 = e1_3 = 0.0f;
        f0_0 = f0_1 = f0_2 = f0_3 = 0.0f; f1_0 = f1_1 = f1_2 = f1_3 = 0.0f;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int wslot = pair * 2 + s;
            const int xoff = s * 8;
            uint32_t a0, a1, a2, a3, b0, b1, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            thor_head1b::ldmatrix_x2(b0,   b1,   &s_X[m_off +  0 + xb_r][xoff + xb_c]);
            thor_head1b::ldmatrix_x2(b0_1, b1_1, &s_X[m_off +  8 + xb_r][xoff + xb_c]);
            thor_head1b::ldmatrix_x2(b0_2, b1_2, &s_X[m_off + 16 + xb_r][xoff + xb_c]);
            thor_head1b::ldmatrix_x2(b0_3, b1_3, &s_X[m_off + 24 + xb_r][xoff + xb_c]);
            thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][ld_r][ld_c]);
            thor_head1b::mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0,   b1);
            thor_head1b::mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_1, b1_1);
            thor_head1b::mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
            thor_head1b::mma_m16n8k16_f32_f16(f0_0, f0_1, f0_2, f0_3, a0, a1, a2, a3, b0_3, b1_3);
            thor_head1b::ldmatrix_x4(a0, a1, a2, a3, &s_W[wslot][16 + ld_r][ld_c]);
            thor_head1b::mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0,   b1);
            thor_head1b::mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_1, b1_1);
            thor_head1b::mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
            thor_head1b::mma_m16n8k16_f32_f16(f1_0, f1_1, f1_2, f1_3, a0, a1, a2, a3, b0_3, b1_3);
        }
        auto add_pca = [&](int m_base, float r0_0, float r0_1, float r0_2, float r0_3,
                           float r1_0, float r1_1, float r1_2, float r1_3) {
            const int m0 = m_off + m_base + t4 * 2 + 0;
            const int m1 = m_off + m_base + t4 * 2 + 1;
            const float u0 = s_usc[m0];
            const float u1 = s_usc[m1];
            s_z[m0][col0 +  0] += r0_0 * u0; s_z[m1][col0 +  0] += r0_1 * u1;
            s_z[m0][col0 +  8] += r0_2 * u0; s_z[m1][col0 +  8] += r0_3 * u1;
            s_z[m0][col0 + 16] += r1_0 * u0; s_z[m1][col0 + 16] += r1_1 * u1;
            s_z[m0][col0 + 24] += r1_2 * u0; s_z[m1][col0 + 24] += r1_3 * u1;
        };
        add_pca(0,  c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
        add_pca(8,  d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
        add_pca(16, e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
        add_pca(24, f0_0, f0_1, f0_2, f0_3, f1_0, f1_1, f1_2, f1_3);
    }
    __syncthreads();

    // Phase 3: Coalesced 64-col BF16 store into Out[M, V] (2 half-CTAs = 2 rows/iter, 128B full cache line!)
    const int col64 = tid & 63;
    const int grp = tid >> 6;
    const int row = cta_row0 + col64;
    if (row < V) {
        for (int m = grp; m < M; m += 2) {
            Out[static_cast<int64_t>(m) * V + row] = __float2bfloat16(s_z[m][col64]);
        }
    }
}


// ============================================================================
// 5. V21 Strike 4C: 0-ULP 16-Segment SoA __half2 lm_head Bounds (15.89 MiB in L2)
//    Adapted from ALDRISE V8.2 wave9_lm.cuh / wave13_lm.cuh / w19_lm_wide.cuh
//    (Apache-2.0, credit: ALDRISE @robertjala & @Blackwellboy).
//
//    - Zero external sidecar required: quantizes BF16 lm_head -> NVFP4 [V/32,64,32]
//      + outward-rounded 16-segment SoA __half2 bounds wr16[16 * V] (15.16 MiB / 15.89 MB)
//      directly on GPU at load time (<80 ms), fitting inside half of Thor's 32 MiB L2!
//    - M=1 solo: lean __dp4a kernel; M=2..32: Blackwell INT8 mma.m16n8k16 TC kernel.
//    - Strict 0-ULP bit-exact greedy (k==1, zero DRAM logits write) & top-k (k>1) invariance.
// ============================================================================

namespace thor_soa16 {

constexpr int K = 2048;
constexpr int GROUPS = K / 16;  // 128
constexpr int SEGS = 16;        // 16 x 128 channels
constexpr int MAX_M = 32;

struct alignas(16) Workspace {
    int xq[GROUPS][MAX_M][4];
    float xs[GROUPS][MAX_M];
    float2 hx16[MAX_M][SEGS];
};

// Four little-endian E2M1 nibbles -> four signed int8 bytes holding 2*value ({0,1,2,3,4,6,8,12}).
__device__ __forceinline__ unsigned unpack_e2m1_2x(unsigned n) {
    const unsigned idx = n & 0x7777u;
    const unsigned pos = __byte_perm(0x03020100u, 0x0c080604u, idx);
    const unsigned neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, idx);
    const unsigned mask = __byte_perm(0u, ~0u, (n >> 1) & 0x4444u);
    return (neg & mask) | (pos & ~mask);
}

// Decode packed E4M3x2 scales and divide by 2 (exact exponent decrement) to cancel 2x in unpack_e2m1_2x.
__device__ __forceinline__ float2 decode_half_scales(uint16_t sp) {
    const __half2_raw r = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(sp), __NV_E4M3);
    __half2 h;
    memcpy(&h, &r, 4);
    const float2 f = __half22float2(h);
    return make_float2(f.x * 0.5f, f.y * 0.5f);
}

// Outward-rounded norms with 2^-96 floor per component (dominates FTZ losses even under fast-math).
__device__ __forceinline__ float err_outward(float a, float q, float scale) {
    return fmaxf(fabsf(__fmaf_rd(-q, scale, a)), fabsf(__fmaf_ru(-q, scale, a)));
}

__device__ __forceinline__ float sq_outward(float a, float prev) {
    return __fadd_ru(prev, fmaxf(__fmul_ru(a, a), 0x1p-96f));
}

__device__ __forceinline__ __half2 pack_ru_h2(float x, float y, bool ok) {
    const __half hx = ok ? __float2half_ru(x) : __float2half_ru(CUDART_INF_F);
    const __half hy = ok ? __float2half_ru(y) : __float2half_ru(CUDART_INF_F);
    return __halves2half2(hx, hy);
}

__device__ __forceinline__ uint32_t f32_to_ord_u32(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_f32(uint32_t o) {
    const uint32_t b = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(b);
}

// Pack (val, id) so uint64 atomicMax selects max val, breaking exact ties in favor of SMALLER id!
__device__ __forceinline__ unsigned long long pack_max_tie_low(float v, uint32_t id) {
    if (!isfinite(v)) return 0ULL;
    return (static_cast<unsigned long long>(f32_to_ord_u32(v)) << 32) | static_cast<unsigned long long>(~id);
}

__device__ __forceinline__ uint16_t upper16_seg16(
    float z,
    float abs_head_scale,
    const float2* __restrict__ wr16,
    const float2* __restrict__ hx16
) {
    if (!isfinite(z) || !isfinite(abs_head_scale)) return 0xffffu;
    float d = 0x1p-48f;
#pragma unroll
    for (int sg = 0; sg < SEGS; ++sg) {
        const float2 wv = wr16[sg];
        const float2 hv = hx16[sg];
        d = __fmaf_ru(wv.x, hv.x, __fmaf_ru(wv.y, hv.y, d));
    }
    const float d_sc = __fmaf_ru(0x1p-7f, fabsf(z), __fmul_ru(d, abs_head_scale));
    const float ub = __fadd_ru(z, d_sc);
    return (isfinite(d_sc) && isfinite(ub)) ? static_cast<uint16_t>(f32_to_ord_u32(ub) >> 16) : 0xffffu;
}

__device__ __forceinline__ int dot16_dp4a(uint2 a, const int* x) {
    int v = __dp4a(static_cast<int>(unpack_e2m1_2x(a.x)), x[0], 0);
    v = __dp4a(static_cast<int>(unpack_e2m1_2x(a.x >> 16)), x[1], v);
    v = __dp4a(static_cast<int>(unpack_e2m1_2x(a.y)), x[2], v);
    return __dp4a(static_cast<int>(unpack_e2m1_2x(a.y >> 16)), x[3], v);
}

__device__ __forceinline__ int4 dot16_mma_s8(unsigned a, unsigned b, int x) {
    int4 d = make_int4(0, 0, 0, 0);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
        : "r"(a), "r"(b), "r"(x));
    return d;
}

template <int NT>
__device__ __forceinline__ void screen_tc_body(
    const Workspace* __restrict__ tmp,
    const uint4* __restrict__ q,
    const uint16_t* __restrict__ s,
    float ws2,
    float head_scale,
    const __half2* __restrict__ radius,
    uint16_t* __restrict__ upper,
    unsigned long long* __restrict__ proxy_best,
    __nv_bfloat16* __restrict__ out_logits,
    int M,
    int V
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int row = tile * 32 + lane;
    const bool valid = (row < V);

    float accum[NT][4][2];
#pragma unroll
    for (int t = 0; t < NT; ++t)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            accum[t][j][0] = 0.0f;
            accum[t][j][1] = 0.0f;
        }

    if (tile * 32 < V) {
#pragma unroll 1
        for (int gp = 0; gp < 64; ++gp) {
            const int64_t base = (static_cast<int64_t>(tile) * 64 + gp) * 32;
            unsigned raw[4];
            float2 sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                raw[j] = reinterpret_cast<const unsigned*>(q + base)[lane + 32 * j];
                sc[j] = decode_half_scales(s[base + r + j * 8]);
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                unsigned a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned v = __shfl_sync(0xffffffffu, raw[j], 2 * p + (c >> 1), 4);
                    a[j] = unpack_e2m1_2x(v >> (16 * (c & 1)));
                }
                const int g = 2 * gp + p;
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int x = (8 * t + r < M) ? tmp->xq[g][8 * t + r][c] : 0;
                    const float s0 = (8 * t + 2 * c < M) ? tmp->xs[g][8 * t + 2 * c] : 0.0f;
                    const float s1 = (8 * t + 2 * c + 1 < M) ? tmp->xs[g][8 * t + 2 * c + 1] : 0.0f;
#pragma unroll
                    for (int k = 0; k < 4; k += 2) {
                        const int4 d = dot16_mma_s8(a[k], a[k + 1], x);
                        const float w0 = p ? sc[k].y : sc[k].x;
                        const float w1 = p ? sc[k + 1].y : sc[k + 1].x;
                        accum[t][k][0]     = __fmaf_rn(static_cast<float>(d.x) * w0, s0, accum[t][k][0]);
                        accum[t][k][1]     = __fmaf_rn(static_cast<float>(d.y) * w0, s1, accum[t][k][1]);
                        accum[t][k + 1][0] = __fmaf_rn(static_cast<float>(d.z) * w1, s0, accum[t][k + 1][0]);
                        accum[t][k + 1][1] = __fmaf_rn(static_cast<float>(d.w) * w1, s1, accum[t][k + 1][1]);
                    }
                }
            }
        }
    }

    __shared__ float s_logits[4][8][33];
    __shared__ unsigned long long s_local[4][NT * 8];
    __shared__ float2 s_hx16[NT * 8][SEGS];
    for (int idx = tid; idx < M * SEGS; idx += 128) {
        s_hx16[idx >> 4][idx & 15] = tmp->hx16[idx >> 4][idx & 15];
    }
    __syncthreads();

    float2 wr16[SEGS];
    if (valid) {
#pragma unroll
        for (int sg = 0; sg < SEGS; ++sg) {
            wr16[sg] = __half22float2(radius[static_cast<size_t>(sg) * V + row]);
        }
    }

    const float eff_scale = ws2 * head_scale;
    const float abs_hs = fabsf(head_scale);

#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_logits[warp][2 * c][r + 8 * j]     = __fmul_rn(accum[t][j][0], eff_scale);
            s_logits[warp][2 * c + 1][r + 8 * j] = __fmul_rn(accum[t][j][1], eff_scale);
        }
        __syncwarp();
#pragma unroll 1
        for (int i = 0; i < 8 && 8 * t + i < M; ++i) {
            const int m = 8 * t + i;
            const float z = valid ? s_logits[warp][i][lane] : -CUDART_INF_F;
            if (valid) {
                upper[static_cast<size_t>(m) * V + row] = upper16_seg16(z, abs_hs, wr16, s_hx16[m]);
                if (out_logits != nullptr) {
                    out_logits[static_cast<size_t>(m) * V + row] = __float2bfloat16_rn(z);
                }
            }
            const unsigned score = valid ? f32_to_ord_u32(isfinite(z) ? z : -CUDART_INF_F) : 0u;
            const unsigned max_sc = __reduce_max_sync(0xffffffffu, score);
            const unsigned inv_id = (valid && score == max_sc) ? ~static_cast<unsigned>(row) : 0u;
            const unsigned best_inv = __reduce_max_sync(0xffffffffu, inv_id);
            if (lane == 0) {
                s_local[warp][m] = (static_cast<unsigned long long>(max_sc) << 32) | static_cast<unsigned long long>(best_inv);
            }
        }
    }
    __syncthreads();
    if (tid < M) {
        unsigned long long b = s_local[0][tid];
#pragma unroll
        for (int w = 1; w < 4; ++w) {
            if (s_local[w][tid] > b) b = s_local[w][tid];
        }
        if (b != 0ULL) atomicMax(&proxy_best[tid], b);
    }
}

}  // namespace thor_soa16

// Load-time 16-segment outward-rounded SoA __half2 radius builder (15.89 MiB total -> half of Thor 32 MiB L2).
// Streams chunk of `cn` rows starting at `row0` into full [16, V_total] SoA buffer.
// Grid: (cn + 3) / 4, Block: 128 (4 warps = 4 rows/CTA).
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_radius_k(
    const __nv_bfloat16* __restrict__ W_bf16,  // [cn, 2048]
    const uint4* __restrict__ W_q,             // [(cn/32), 64, 32]
    const uint16_t* __restrict__ W_s,          // [(cn/32), 64, 32]
    float ws2,
    __half2* __restrict__ wr16,                // [16, V_total] SoA
    int cn,
    int row0,
    int V_total
) {
    using namespace thor_soa16;
    const int lane = threadIdx.x & 31;
    const int local_row = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (local_row >= cn) return;
    const int global_row = row0 + local_row;
    if (global_row >= V_total) return;

    float2 seg_sum[2] = { make_float2(0.0f, 0.0f), make_float2(0.0f, 0.0f) };
    bool valid = (ws2 >= 0x1p-40f && ws2 <= 1.0f);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int g = it * 32 + lane;
        const int64_t off = (static_cast<int64_t>(local_row >> 5) * 64 + g) * 32 + (local_row & 31);
        const float2 sp = decode_half_scales(W_s[off]);
        const uint4 words = W_q[off];
        valid &= isfinite(sp.x) && isfinite(sp.y);
        float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned word = reinterpret_cast<const unsigned*>(&words)[j >> 1];
            const unsigned bytes = unpack_e2m1_2x(word >> (16 * (j & 1)));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = __bfloat162float(W_bf16[static_cast<size_t>(local_row) * K + 32 * g + 4 * j + i]);
                const int qi = static_cast<int>(static_cast<int8_t>(bytes >> (8 * i)));
                const float b = static_cast<float>(qi) * (j < 4 ? sp.x : sp.y);
                valid &= fabsf(a) <= 0x1p10f;
                sum.x = sq_outward(err_outward(a, b, ws2), sum.x);
                sum.y = sq_outward(__fmul_ru(fabsf(b), ws2), sum.y);
            }
        }
#pragma unroll
        for (int d = 2; d > 0; d >>= 1) {
            sum.x = __fadd_ru(sum.x, __shfl_xor_sync(0xffffffffu, sum.x, d));
            sum.y = __fadd_ru(sum.y, __shfl_xor_sync(0xffffffffu, sum.y, d));
        }
        seg_sum[it] = sum;
    }
    const bool ok = __all_sync(0xffffffffu, valid);
    if ((lane & 3) == 0) {
        const int s0 = lane >> 2;
        wr16[static_cast<size_t>(s0) * V_total + global_row] =
            pack_ru_h2(__fsqrt_ru(seg_sum[0].x), __fsqrt_ru(seg_sum[0].y), ok);
        wr16[static_cast<size_t>(8 + s0) * V_total + global_row] =
            pack_ru_h2(__fsqrt_ru(seg_sum[1].x), __fsqrt_ru(seg_sum[1].y), ok);
    }
}

// Per-call activation INT8 quantization + 16-segment outward Cauchy-Schwarz coefficients + counter reset.
// Grid: (M), Block: 128 (1 thread per 16-channel group).
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_quant_k(
    const __nv_bfloat16* __restrict__ X,
    thor_soa16::Workspace* __restrict__ tmp,
    unsigned long long* __restrict__ proxy_best,
    unsigned long long* __restrict__ exact_best,
    uint32_t* __restrict__ count_buf,
    uint32_t* __restrict__ flag_buf,
    float* __restrict__ hn_buf
) {
    using namespace thor_soa16;
    const int m = static_cast<int>(blockIdx.x);
    const int g = static_cast<int>(threadIdx.x);  // 0..127
    const __nv_bfloat16* src = X + static_cast<size_t>(m) * K + g * 16;

    float amax = 0.0f;
    bool valid = true;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float a = __bfloat162float(src[i]);
        amax = fmaxf(amax, fabsf(a));
        valid &= fabsf(a) <= 0x1p16f;
    }
    const float scale = valid ? fmaxf(amax * (1.0f / 127.0f), 0x1p-20f) : 1.0f;
    tmp->xs[g][m] = scale;

    float2 sum = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned bytes = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = valid ? __bfloat162float(src[4 * j + i]) : 0.0f;
            const int qi = max(-127, min(127, __float2int_rn(a / scale)));
            bytes |= static_cast<unsigned>(static_cast<uint8_t>(qi)) << (8 * i);
            sum.x = sq_outward(a, sum.x);
            sum.y = sq_outward(err_outward(a, static_cast<float>(qi), scale), sum.y);
        }
        tmp->xq[g][m][j] = static_cast<int>(bytes);
    }
    if (!valid) sum.x = CUDART_INF_F;

    // 8 threads per 128-channel segment (g >> 3 = 0..15).
    float2 seg = sum;
#pragma unroll
    for (int d = 4; d > 0; d >>= 1) {
        seg.x = __fadd_ru(seg.x, __shfl_xor_sync(0xffffffffu, seg.x, d));
        seg.y = __fadd_ru(seg.y, __shfl_xor_sync(0xffffffffu, seg.y, d));
    }
    if ((g & 7) == 0) {
        const float hs = __fsqrt_ru(seg.x);
        const float es = __fsqrt_ru(seg.y);
        const float r_coeff = __fmaf_ru(0x1p-16f, hs, hs);
        const float p_coeff = __fmaf_ru(0x1p-15f, __fadd_ru(hs, es), es);
        tmp->hx16[m][g >> 3] = make_float2(r_coeff, p_coeff);
    }

    // Also compute total ||h||_2 for Head2 top-k compatibility (hn_buf may be null).
    __shared__ float s_tot[4];
    float tsum = sum.x;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        tsum = __fadd_ru(tsum, __shfl_xor_sync(0xffffffffu, tsum, d));
    }
    if ((g & 31) == 0) s_tot[g >> 5] = tsum;
    __syncthreads();
    if (g == 0) {
        float tot = __fadd_ru(__fadd_ru(s_tot[0], s_tot[1]), __fadd_ru(s_tot[2], s_tot[3]));
        const float norm = __fsqrt_ru(tot);
        if (hn_buf) hn_buf[m] = isfinite(norm) ? norm : 0.0f;
        proxy_best[m] = 0ULL;
        if (exact_best) exact_best[m] = 0ULL;
        count_buf[m] = 0u;
        if (flag_buf) flag_buf[m] = 0u;
    }
}

// Solo M=1 ultra-lean __dp4a + L2-hot 16-segment SoA screen (0 spills, 2.7 KB SMEM).
// Grid: (V + 127) / 128, Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_screen_m1_k(
    const thor_soa16::Workspace* __restrict__ tmp,
    const uint4* __restrict__ q,
    const uint16_t* __restrict__ s,
    float ws2,
    float head_scale,
    const __half2* __restrict__ radius,
    uint16_t* __restrict__ upper,
    unsigned long long* __restrict__ proxy_best,
    __nv_bfloat16* __restrict__ out_logits,
    int V
) {
    using namespace thor_soa16;
    const int t = static_cast<int>(threadIdx.x);
    const int row = static_cast<int>(blockIdx.x) * 128 + t;
    const bool valid = (row < V);

    __shared__ int sx[128][4];
    __shared__ float gs[128];
    __shared__ float2 s_hx16[SEGS];
    *reinterpret_cast<int4*>(sx[t]) = *reinterpret_cast<const int4*>(tmp->xq[t][0]);
    gs[t] = tmp->xs[t][0];
    if (t < SEGS) s_hx16[t] = tmp->hx16[0][t];
    __syncthreads();

    float z = -CUDART_INF_F;
    if (valid) {
        float acc = 0.0f;
        const int64_t tile_base = static_cast<int64_t>(row >> 5) * 64 * 32 + (row & 31);
#pragma unroll 4
        for (int g = 0; g < 64; ++g) {
            const int64_t off = tile_base + g * 32;
            const uint4 pack = q[off];
            const float2 sp = decode_half_scales(s[off]);
            const int lo = dot16_dp4a(make_uint2(pack.x, pack.y), sx[2 * g]);
            const int hi = dot16_dp4a(make_uint2(pack.z, pack.w), sx[2 * g + 1]);
            acc = __fmaf_rn(static_cast<float>(lo) * sp.x, gs[2 * g], acc);
            acc = __fmaf_rn(static_cast<float>(hi) * sp.y, gs[2 * g + 1], acc);
        }
        z = __fmul_rn(acc, ws2 * head_scale);

        float2 wr16[SEGS];
#pragma unroll
        for (int sg = 0; sg < SEGS; ++sg) {
            wr16[sg] = __half22float2(radius[static_cast<size_t>(sg) * V + row]);
        }
        upper[row] = upper16_seg16(z, fabsf(head_scale), wr16, s_hx16);
        if (out_logits != nullptr) {
            out_logits[row] = __float2bfloat16_rn(z);
        }
    }

    const unsigned score = valid ? f32_to_ord_u32(isfinite(z) ? z : -CUDART_INF_F) : 0u;
    const unsigned max_sc = __reduce_max_sync(0xffffffffu, score);
    const unsigned inv_id = (valid && score == max_sc) ? ~static_cast<unsigned>(row) : 0u;
    const unsigned best_inv = __reduce_max_sync(0xffffffffu, inv_id);
    if ((t & 31) == 0 && max_sc != 0u) {
        atomicMax(&proxy_best[0], (static_cast<unsigned long long>(max_sc) << 32) | static_cast<unsigned long long>(best_inv));
    }
}

// Batched M=2..8 INT8 TC + L2-hot 16-segment SoA screen. Grid: (V + 127) / 128, Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_screen_m8_k(
    const thor_soa16::Workspace* __restrict__ tmp,
    const uint4* __restrict__ q,
    const uint16_t* __restrict__ s,
    float ws2,
    float head_scale,
    const __half2* __restrict__ radius,
    uint16_t* __restrict__ upper,
    unsigned long long* __restrict__ proxy_best,
    __nv_bfloat16* __restrict__ out_logits,
    int M,
    int V
) {
    thor_soa16::screen_tc_body<1>(tmp, q, s, ws2, head_scale, radius, upper, proxy_best, out_logits, M, V);
}

// Batched M=9..16 INT8 TC + L2-hot 16-segment SoA screen. Grid: (V + 127) / 128, Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_screen_m16_k(
    const thor_soa16::Workspace* __restrict__ tmp,
    const uint4* __restrict__ q,
    const uint16_t* __restrict__ s,
    float ws2,
    float head_scale,
    const __half2* __restrict__ radius,
    uint16_t* __restrict__ upper,
    unsigned long long* __restrict__ proxy_best,
    __nv_bfloat16* __restrict__ out_logits,
    int M,
    int V
) {
    thor_soa16::screen_tc_body<2>(tmp, q, s, ws2, head_scale, radius, upper, proxy_best, out_logits, M, V);
}

// Batched M=17..32 INT8 TC + L2-hot 16-segment SoA screen (1x NVFP4 read across up to 32 rows!).
// Grid: (V + 127) / 128, Block: 128.
extern "C" __global__ void __launch_bounds__(128) tf_thor_soa16_screen_m32_k(
    const thor_soa16::Workspace* __restrict__ tmp,
    const uint4* __restrict__ q,
    const uint16_t* __restrict__ s,
    float ws2,
    float head_scale,
    const __half2* __restrict__ radius,
    uint16_t* __restrict__ upper,
    unsigned long long* __restrict__ proxy_best,
    __nv_bfloat16* __restrict__ out_logits,
    int M,
    int V
) {
    thor_soa16::screen_tc_body<4>(tmp, q, s, ws2, head_scale, radius, upper, proxy_best, out_logits, M, V);
}

// Exact BF16 seed evaluation of proxy argmax (1 warp per batch row m). Grid: (M), Block: 32.
extern "C" __global__ void __launch_bounds__(32) tf_thor_soa16_seed_k(
    const __nv_bfloat16* __restrict__ X,
    int ldx,
    const unsigned char* __restrict__ W_packed,
    int K,
    float scale,
    const unsigned long long* __restrict__ proxy_best,
    unsigned long long* __restrict__ exact_best,
    uint32_t* __restrict__ thr_ord,
    __nv_bfloat16* __restrict__ out_logits,
    int V
) {
    using namespace thor_soa16;
    const int m = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const unsigned long long pk = proxy_best[m];
    uint32_t cid = (pk == 0ULL) ? 0u : (~static_cast<uint32_t>(pk & 0xFFFFFFFFull));
    if (cid >= static_cast<uint32_t>(V)) cid = 0u;

    const uint32_t* xr = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(m) * ldx);
    const uint2* wp = reinterpret_cast<const uint2*>(W_packed);
    float v0, v1;
    thor_head1b::exact8_bf16(xr, wp, K, static_cast<int>(cid), lane, v0, v1);
    if (lane == 0) {
        const __nv_bfloat16 zb = __float2bfloat16_rn(v0 * scale);
        const float zf = __bfloat162float(zb);
        exact_best[m] = pack_max_tie_low(zf, cid);
        thr_ord[m] = f32_to_ord_u32(zf);
        if (out_logits != nullptr) {
            out_logits[static_cast<size_t>(m) * V + cid] = zb;
        }
    }
}

// Greedy (k==1) L2-hot uint16 upper-bound ballot filter: emits warp-packed (row0, mask) pairs.
// Grid: ((V + 255) / 256, M), Block: 256.
extern "C" __global__ void __launch_bounds__(256) tf_thor_soa16_filter_k(
    const uint16_t* __restrict__ upper,
    const uint32_t* __restrict__ thr_ord,
    const unsigned long long* __restrict__ exact_best,
    uint32_t* __restrict__ count_buf,
    uint2* __restrict__ pairs,
    int V
) {
    const int m = static_cast<int>(blockIdx.y);
    const int row = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const uint16_t thr16 = static_cast<uint16_t>(thr_ord[m] >> 16);
    const uint32_t seed_id = ~static_cast<uint32_t>(exact_best[m] & 0xFFFFFFFFull);
    const bool keep = (row < V) && (static_cast<uint32_t>(row) != seed_id) &&
                      (upper[static_cast<size_t>(m) * V + row] >= thr16);
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (mask && lane == 0) {
        const uint32_t idx = atomicAdd(&count_buf[m], 1u);
        pairs[static_cast<size_t>(m) * (static_cast<size_t>(V) / 32) + idx] = make_uint2(static_cast<uint32_t>(row), mask);
    }
}

// Greedy (k==1) exact BF16 refinement over ONLY surviving warp pairs (8 warps/row, 8 cands/warp via exact8_bf16).
// Writes certified 0-ULP [top, top, idx_bits, 0] to best_out and/or exact BF16 logits to out_logits.
// Grid: (M), Block: 256.
extern "C" __global__ void __launch_bounds__(256) tf_thor_soa16_refine_k(
    const __nv_bfloat16* __restrict__ X,
    int ldx,
    const unsigned char* __restrict__ W_packed,
    int K,
    float scale,
    const uint2* __restrict__ pairs,
    const uint32_t* __restrict__ count_buf,
    const unsigned long long* __restrict__ exact_best,
    __nv_bfloat16* __restrict__ out_logits,
    float* __restrict__ best_out,
    int V
) {
    using namespace thor_soa16;
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const uint32_t* xr = reinterpret_cast<const uint32_t*>(X + static_cast<size_t>(m) * ldx);
    const uint2* wp = reinterpret_cast<const uint2*>(W_packed);
    const uint32_t cnt = count_buf[m];
    const size_t pair_base = static_cast<size_t>(m) * (static_cast<size_t>(V) / 32);

    __shared__ int32_t s_cids[8][8];
    __shared__ unsigned long long s_best[8];

    unsigned long long w_best = (wid == 0) ? exact_best[m] : 0ULL;
    int pending = 0;

    auto flush_batch = [&]() {
        if (pending == 0) return;
        const int32_t raw_col = (g < pending) ? s_cids[wid][g] : s_cids[wid][0];
        float v0, v1;
        thor_head1b::exact8_bf16(xr, wp, K, raw_col, lane, v0, v1);
        if (lane < 4) {
            const int j0 = 2 * t;
            const int j1 = j0 + 1;
            if (j0 < pending) {
                const uint32_t cid0 = static_cast<uint32_t>(s_cids[wid][j0]);
                const __nv_bfloat16 zb0 = __float2bfloat16_rn(v0 * scale);
                if (out_logits != nullptr) out_logits[static_cast<size_t>(m) * V + cid0] = zb0;
                const unsigned long long pk0 = pack_max_tie_low(__bfloat162float(zb0), cid0);
                if (pk0 > w_best) w_best = pk0;
            }
            if (j1 < pending) {
                const uint32_t cid1 = static_cast<uint32_t>(s_cids[wid][j1]);
                const __nv_bfloat16 zb1 = __float2bfloat16_rn(v1 * scale);
                if (out_logits != nullptr) out_logits[static_cast<size_t>(m) * V + cid1] = zb1;
                const unsigned long long pk1 = pack_max_tie_low(__bfloat162float(zb1), cid1);
                if (pk1 > w_best) w_best = pk1;
            }
        }
        pending = 0;
    };

    for (uint32_t p = static_cast<uint32_t>(wid); p < cnt; p += 8u) {
        const uint2 pr = pairs[pair_base + p];
        unsigned mask = pr.y;
        while (mask) {
            const int bit = __ffs(static_cast<int>(mask)) - 1;
            mask &= mask - 1u;
            if (lane == 0) s_cids[wid][pending] = static_cast<int32_t>(pr.x + static_cast<uint32_t>(bit));
            pending += 1;
            if (pending == 8) {
                __syncwarp();
                flush_batch();
                __syncwarp();
            }
        }
    }
    if (pending > 0) {
        __syncwarp();
        flush_batch();
    }

    // Reduce w_best across lane 0..3 inside each warp, then across 8 warps.
    if (lane < 4) {
        unsigned long long o = __shfl_xor_sync(0xfu, w_best, 2);
        if (o > w_best) w_best = o;
        o = __shfl_xor_sync(0xfu, w_best, 1);
        if (o > w_best) w_best = o;
        if (lane == 0) s_best[wid] = w_best;
    }
    __syncthreads();

    if (tid == 0 && best_out != nullptr) {
        unsigned long long gb = s_best[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_best[w] > gb) gb = s_best[w];
        }
        const float top = ord_u32_to_f32(static_cast<uint32_t>(gb >> 32));
        const int top_id = static_cast<int>(~static_cast<uint32_t>(gb & 0xFFFFFFFFull));
        best_out[m * 4 + 0] = top;
        best_out[m * 4 + 1] = top;
        best_out[m * 4 + 2] = __int_as_float(top_id);
        best_out[m * 4 + 3] = 0.0f;
    }
}

// Top-K (k > 1) L2-hot uint16 upper-bound candidate picker feeding Head2's exact_ex_fn + full_ex_fn!
// Grid: (gx, M), Block: 256.
extern "C" __global__ void __launch_bounds__(256) tf_thor_soa16_pick_topk_k(
    __nv_bfloat16* __restrict__ out_logits,
    const uint16_t* __restrict__ upper,
    const float* __restrict__ thr_f32,
    int32_t* __restrict__ cand,
    int cap,
    uint32_t* __restrict__ count_buf,
    uint32_t* __restrict__ flag_buf,
    int clear_y,
    int V
) {
    using namespace thor_soa16;
    const int m = static_cast<int>(blockIdx.y);
    const float thr = thr_f32[m];
    const uint16_t thr16 = isfinite(thr) ? static_cast<uint16_t>(f32_to_ord_u32(thr) >> 16) : 0u;
    const __nv_bfloat16 ninf = __ushort_as_bfloat16(0xFF80u);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    const uint16_t* up_m = upper + static_cast<size_t>(m) * V;
    __nv_bfloat16* out_m = out_logits + static_cast<size_t>(m) * V;
    int32_t* cand_m = cand + static_cast<size_t>(m) * cap;

    for (int col = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); col < V; col += stride) {
        if (up_m[col] >= thr16) {
            const uint32_t pos = atomicAdd(&count_buf[m], 1u);
            if (pos < static_cast<uint32_t>(cap)) {
                cand_m[pos] = col;
            } else {
                atomicOr(&flag_buf[m], 1u);
            }
        } else if (clear_y) {
            out_m[col] = ninf;
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 10) tf_thor_head1b_stage1_m1_v25_lut_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b_v25::stage1_v25_lut_impl<1>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}

extern "C" __global__ void __launch_bounds__(128, 8) tf_thor_head1b_stage1_m4_v25_lut_k(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3_hot, const uint32_t* __restrict__ W_s3_hot,
    const int32_t* __restrict__ W_hot_ids, int hot_total, float ws2_3b,
    const uint4* __restrict__ W_q1, const __half* __restrict__ W_rs1,
    const int32_t* __restrict__ W_cold_ids, uint64_t* __restrict__ cta_top32, int M, int V_r
) {
    thor_head1b_v25::stage1_v25_lut_impl<4>(
        X_had_h2, X_sc, W_q3_hot, W_s3_hot, W_hot_ids, hot_total, ws2_3b, W_q1, W_rs1, W_cold_ids, cta_top32, M, V_r);
}
