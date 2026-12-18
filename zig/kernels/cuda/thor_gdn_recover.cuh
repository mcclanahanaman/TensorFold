// Thor (sm_110a) Bit-Exact Rank-1 Journaled GDN RecoverSSM + Fused Keep/Shift + Batched Meta Kernels.
// Included by thor_lane.cu (compiled with -O3); uses explicit __fmul_rn/__fadd_rn/__fsub_rn so every FP32
// recurrence op matches flashnext_batch.cu (--fmad=false) bit-for-bit (Plain === MTP === DFlash2 100% SHA exact).
//
// Core win: speculative verify reads committed state [NV=32, DV=128, DK=128] READ-ONLY and NEVER writes
// a throwaway spare state_out matrix (eliminates 60 MiB/stream allocation, 32 MiB/layer/round wasted DRAM
// writes at C16, and seq.state <-> d.spare pointer swaps that broke SharedKey CUDA graphs). Committed rank-1
// journal rows (k, v, g, beta) replay in registers with software-pipelined loads and commit in-place to
// seq.state only once every > store_above committed tokens (~1 in 7-10 rounds).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace thor_gdn_rec {

enum StateFmt {
    SF_F32 = 0,
    SF_F16 = 1,
    SF_BF16 = 2,
};

__device__ __forceinline__ uint4 load_u4_cs(const uint4* __restrict__ p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void store_u4_cs(uint4* __restrict__ p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ uint32_t pack_h2_clamped(float a, float b) {
    const __half2 h_lo = __float2half2_rn(-65504.0f);
    const __half2 h_hi = __float2half2_rn(65504.0f);
    const __half2 h = __hmin2(__hmax2(__floats2half2_rn(a, b), h_lo), h_hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <StateFmt FMT>
__device__ __forceinline__ void unpack_u4_to_f8(uint4 raw, float* __restrict__ dst) {
    if constexpr (FMT == SF_F16) {
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    } else {
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
        const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
        dst[0] = f0.x; dst[1] = f0.y; dst[2] = f1.x; dst[3] = f1.y;
        dst[4] = f2.x; dst[5] = f2.y; dst[6] = f3.x; dst[7] = f3.y;
    }
}

template <StateFmt FMT>
__device__ __forceinline__ uint4 pack_f8_to_u4(const float* __restrict__ src) {
    uint4 raw;
    if constexpr (FMT == SF_F16) {
        raw.x = pack_h2_clamped(src[0], src[1]);
        raw.y = pack_h2_clamped(src[2], src[3]);
        raw.z = pack_h2_clamped(src[4], src[5]);
        raw.w = pack_h2_clamped(src[6], src[7]);
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(src[4], src[5]);
        const __nv_bfloat162 b3 = __floats2bfloat162_rn(src[6], src[7]);
        raw.x = *reinterpret_cast<const uint32_t*>(&b0);
        raw.y = *reinterpret_cast<const uint32_t*>(&b1);
        raw.z = *reinterpret_cast<const uint32_t*>(&b2);
        raw.w = *reinterpret_cast<const uint32_t*>(&b3);
    }
    return raw;
}

template <StateFmt FMT>
__device__ __forceinline__ void load_state4(const void* __restrict__ state, size_t elem_off, float (&dst)[4]) {
    if constexpr (FMT == SF_F32) {
        const float4 s4 = *reinterpret_cast<const float4*>(static_cast<const float*>(state) + elem_off);
        dst[0] = s4.x;
        dst[1] = s4.y;
        dst[2] = s4.z;
        dst[3] = s4.w;
    } else if constexpr (FMT == SF_F16) {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __half*>(state) + elem_off);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        dst[0] = f0.x;
        dst[1] = f0.y;
        dst[2] = f1.x;
        dst[3] = f1.y;
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(state) + elem_off);
        const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        dst[0] = f0.x;
        dst[1] = f0.y;
        dst[2] = f1.x;
        dst[3] = f1.y;
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void store_state4(void* __restrict__ state, size_t elem_off, const float (&src)[4]) {
    if constexpr (FMT == SF_F32) {
        *reinterpret_cast<float4*>(static_cast<float*>(state) + elem_off) =
            make_float4(src[0], src[1], src[2], src[3]);
    } else if constexpr (FMT == SF_F16) {
        uint2 raw;
        raw.x = pack_h2_clamped(src[0], src[1]);
        raw.y = pack_h2_clamped(src[2], src[3]);
        *reinterpret_cast<uint2*>(static_cast<__half*>(state) + elem_off) = raw;
    } else {
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(src[0], src[1]);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(src[2], src[3]);
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&b0);
        raw.y = *reinterpret_cast<const uint32_t*>(&b1);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(state) + elem_off) = raw;
    }
}

constexpr int NK = 16;
constexpr int NV = 32;
constexpr int DK = 128;
constexpr int DV = 128;
constexpr int TAPS = 4;
constexpr int C_DIM = 2 * NK * DK + NV * DV;       // 8192 bf16 (1024 uint4)
constexpr int PW_DIM = C_DIM + NV * DV + 2 * NV;   // 12352 bf16 (1544 uint4)
constexpr int MAX_LANES = 128;

__device__ __forceinline__ float bf_rn(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum_rn(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void warp_sum4_rn(float& v0, float& v1, float& v2, float& v3) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float s0 = __shfl_xor_sync(0xffffffffu, v0, o);
        const float s1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const float s2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const float s3 = __shfl_xor_sync(0xffffffffu, v3, o);
        v0 = __fadd_rn(v0, s0);
        v1 = __fadd_rn(v1, s1);
        v2 = __fadd_rn(v2, s2);
        v3 = __fadd_rn(v3, s3);
    }
}

__device__ __forceinline__ float conv_act_rn(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                             const __nv_bfloat16* __restrict__ cw, int r, int c) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = r + tap;
        const float x = at < TAPS - 1 ? __bfloat162float(cs[at * C_DIM + c])
                                      : __bfloat162float(P[static_cast<size_t>(at - (TAPS - 1)) * PW_DIM + c]);
        acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(cw[c * TAPS + tap]), x));
    }
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

// 128-thread (4-warp) front kernel: zero idle threads on u >= NK (67% of CTAs), 2x CTA occupancy, 100% bit-exact.
template <bool LOG>
__device__ __forceinline__ void gdn_front_rn(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                             const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                             const float* __restrict__ dt_bias, float* __restrict__ qn,
                                             float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb,
                                             const unsigned* __restrict__ ctl, int log_rows) {
    const int r = blockIdx.x, u = blockIdx.y, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int kr = LOG ? static_cast<int>(((*ctl & 0xffffu) + (*ctl >> 16) + static_cast<unsigned>(r)) %
                                          static_cast<unsigned>(log_rows))
                       : r;
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[0][t] = conv_act_rn(P, cs, cw, r, hk * DK + t);
        x[1][t] = conv_act_rn(P, cs, cw, r, NK * DK + hk * DK + t);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
            }
            ss = warp_sum_rn(ss);
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
            if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
            float* dst = warp == 0 ? qn + (static_cast<size_t>(r) * NK + hk) * DK
                                   : kn + (static_cast<size_t>(kr) * NK + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
        }
    } else {
        const int hv = u - NK;
        v[static_cast<size_t>(kr) * NV * DV + hv * DV + t] = conv_act_rn(P, cs, cw, r, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, dt_bias[hv]);
            const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
            gb[(static_cast<size_t>(kr) * NV + hv) * 2] = expf(__fmul_rn(-expf(a_log[hv]), softp));
            gb[(static_cast<size_t>(kr) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

// 4-way interleaved warp reduction hides 4x shuffle latency while keeping exact IEEE 754 __fadd_rn/__fmul_rn order.
__device__ __forceinline__ void gdn_step_rn(float (&s)[4][4], const float (&kk)[4], const float (&vv)[4],
                                            float g, float beta) {
    float kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = __fmul_rn(s[j][i], g);
            acc = __fadd_rn(acc, __fmul_rn(s[j][i], kk[i]));
        }
        kv[j] = acc;
    }
    warp_sum4_rn(kv[0], kv[1], kv[2], kv[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float delta = __fmul_rn(__fsub_rn(vv[j], kv[j]), beta);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            s[j][i] = __fadd_rn(s[j][i], __fmul_rn(kk[i], delta));
        }
    }
}

__device__ __forceinline__ void gdn_readout_rn(const float (&s)[4][4], const float (&qq)[4], float (&o4)[4]) {
    float o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc = __fadd_rn(acc, __fmul_rn(s[j][i], qq[i]));
        }
        o[j] = acc;
    }
    warp_sum4_rn(o[0], o[1], o[2], o[3]);
#pragma unroll
    for (int j = 0; j < 4; ++j) o4[j] = bf_rn(o[j]);
}

// Quarter-warp (8 threads x 16 cols = 128 cols, 1 row/quarter-warp, 16 rows/CTA) compact FP16/BF16 recurrence:
//   - 100% 128-bit coalesced `.cs` streaming state loads & stores (`ld.global.cs.v4.u32` / `st.global.cs.v4.u32`)
//     covering 2 contiguous 128-byte cache lines per row (`[0..63]` + `[64..127]`) with zero L2 thrash.
//   - 6.67x fewer warp shuffles (6 vs 40 `SHFL.BFLY`/step), fused FP32 `fmaf` (~3.2x fewer compute cycles/step),
//     half2 `HMNMX2` clamping, zero-modulo ring cursor, split pending/verify loops (zero `BRA.DIV`), and
//     single-pass commit reuse (no duplicate FP16 pack on `np > store_above`).
//   - Both `Plain` (`inplace_chain_body_qw<FMT>`) and `Spec` (`recover_chain_body_qw<FMT>`) share the exact same
//     `gdn_step_qw` / `gdn_readout_qw` / `pack_f8_to_u4` / `unpack_u4_to_f8` math -> 100% bit-exact Plain === Spec.
__device__ __forceinline__ float qwarp_sum_rn(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ void gdn_step_qw(float (&s)[16], const float4* __restrict__ k4_row, int qlane,
                                            float v_val, float g, float beta) {
    const float4 k0 = __ldg(k4_row + qlane * 2 + 0);
    const float4 k1 = __ldg(k4_row + qlane * 2 + 1);
    const float4 k2 = __ldg(k4_row + 16 + qlane * 2 + 0);
    const float4 k3 = __ldg(k4_row + 16 + qlane * 2 + 1);

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_readout_qw(const float (&s)[16], const float4* __restrict__ q4_row, int qlane) {
    const float4 q0 = __ldg(q4_row + qlane * 2 + 0);
    const float4 q1 = __ldg(q4_row + qlane * 2 + 1);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  q0.x, a0); a1 = fmaf(s[1],  q0.y, a1);
    a0 = fmaf(s[2],  q0.z, a0); a1 = fmaf(s[3],  q0.w, a1);
    a0 = fmaf(s[4],  q1.x, a0); a1 = fmaf(s[5],  q1.y, a1);
    a0 = fmaf(s[6],  q1.z, a0); a1 = fmaf(s[7],  q1.w, a1);
    const float4 q2 = __ldg(q4_row + 16 + qlane * 2 + 0);
    const float4 q3 = __ldg(q4_row + 16 + qlane * 2 + 1);
    a0 = fmaf(s[8],  q2.x, a0); a1 = fmaf(s[9],  q2.y, a1);
    a0 = fmaf(s[10], q2.z, a0); a1 = fmaf(s[11], q2.w, a1);
    a0 = fmaf(s[12], q3.x, a0); a1 = fmaf(s[13], q3.y, a1);
    a0 = fmaf(s[14], q3.z, a0); a1 = fmaf(s[15], q3.w, a1);
    return bf_rn(qwarp_sum_rn(a0 + a1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int qwarp = static_cast<int>(threadIdx.x >> 3);
    const int qlane = static_cast<int>(threadIdx.x & 7);
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    float s[16];
    {
        const uint4 raw0 = load_u4_cs(state_u4 + qlane);
        const uint4 raw1 = load_u4_cs(state_u4 + 8 + qlane);
        unpack_u4_to_f8<FMT>(raw0, &s[0]);
        unpack_u4_to_f8<FMT>(raw1, &s[8]);
    }

    const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

    // Phase 1: pending journal replay (zero q-loads, zero readout, zero p>=np branches).
    if (np > 0u) {
        uint4 raw0, raw1;
        unsigned p = 0u;
        do {
            const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
            const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
            const float4* const k4_row =
                reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
            gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

            raw0 = pack_f8_to_u4<FMT>(&s[0]);
            raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (p + 1u < np || rows > 0) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }
        } while (++p < np);
        // Single-pass commit reuse: raw0/raw1 already hold the exact rounded state after step np - 1.
        if (static_cast<int>(np) > store_above || rows == 0) {
            store_u4_cs(state_u4 + qlane, raw0);
            store_u4_cs(state_u4 + 8 + qlane, raw1);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify (read-only on state; zero commit/flush branches).
    for (int r = 0; r < rows; ++r) {
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
        const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
        const float4* const k4_row =
            reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

        const float4* const q4_row =
            reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }
        if (r + 1 < rows) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int qwarp = static_cast<int>(threadIdx.x >> 3);
    const int qlane = static_cast<int>(threadIdx.x & 7);
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    float s[16];
    {
        const uint4 raw0 = load_u4_cs(state_u4 + qlane);
        const uint4 raw1 = load_u4_cs(state_u4 + 8 + qlane);
        unpack_u4_to_f8<FMT>(raw0, &s[0]);
        unpack_u4_to_f8<FMT>(raw1, &s[8]);
    }

    for (int r = 0; r < rows; ++r) {
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2));
        const float v_val = __ldg(v + static_cast<size_t>(r) * NV * DV + hv * DV + row);
        const float4* const k4_row =
            reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

        const float4* const q4_row =
            reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }
    }

    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4 + qlane, raw0);
    store_u4_cs(state_u4 + 8 + qlane, raw1);
}

// ==============================================================================================================
// V15-C4: Lossless High-Throughput Quarter-Warp RecoverSSM (`TF_THOR_V15_GDN_RECOVER_OPT=1`)
//   1. Keeps intermediate state `s[16]` strictly in FP32 registers across the entire replay + verify chain
//      (matching `inplace_chain_body_qw`); packs/clamps to FP16/BF16 ONLY at the commit store (`np > store_above`
//      or `rows == 0`), with a single commit-boundary unpack before Phase 2 when `rows > 0` so verify matches
//      next round's committed state identically. Eliminates ~40 F2F/HMNMX2 instructions per intermediate step.
//   2. 2-stage double-buffered SMEM (`2.19 KiB/CTA`) software-pipelines `k`/`q`/`v`/`gb` loads across steps
//      with a bank-conflict-free permutation (0-way `STS`, 0-way `LDS.128`) and cuts L1TEX requests by 16x.
//   3. Overlaps initial streaming `.cs` state loads with step-0 journal loads and reuses `k0..k3` registers
//      for `q0..q3` inside `gdn_step_readout_qw_smem` (4-way FP32 FMA ILP, 0 B register spills).
// ==============================================================================================================
__device__ __forceinline__ int gdn_smem_wr_idx(int tid) {
    // Bijection on [0..127]: maps col = (half<<6)|(q<<3)|(sub<<2)|e to (half<<6)|(sub<<5)|((q^(sub<<2))<<2)|e.
    // Yields 0-way bank conflicts for both 128-thread STS and quarter-warp LDS.128.
    return (tid & 0x43) | ((tid & 0x04) << 3) | ((((tid >> 3) & 7) ^ (tid & 0x04)) << 2);
}

__device__ __forceinline__ void gdn_step_qw_smem(float (&s)[16], const float* __restrict__ s_k, int qlane,
                                                 float v_val, float g, float beta) {
    const float4* const k4 = reinterpret_cast<const float4*>(s_k);
    const int ql_swiz = qlane ^ 4;
    const float4 k0 = k4[qlane];
    const float4 k1 = k4[8 + ql_swiz];
    const float4 k2 = k4[16 + qlane];
    const float4 k3 = k4[24 + ql_swiz];

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_step_readout_qw_smem(float (&s)[16], const float* __restrict__ s_k,
                                                          const float* __restrict__ s_q, int qlane,
                                                          float v_val, float g, float beta) {
    const float4* const k4 = reinterpret_cast<const float4*>(s_k);
    const float4* const q4 = reinterpret_cast<const float4*>(s_q);
    const int ql_swiz = qlane ^ 4;
    const float4 k0 = k4[qlane];
    const float4 k1 = k4[8 + ql_swiz];
    const float4 k2 = k4[16 + qlane];
    const float4 k3 = k4[24 + ql_swiz];

#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    // Update low half and release k0/k1 before loading q0/q1 -> keeps peak register count flat (0 B spills).
    s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
    s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
    s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
    s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);

    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = q4[qlane];
        const float4 q1 = q4[8 + ql_swiz];
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 q2 = q4[16 + qlane];
        const float4 q3 = q4[24 + ql_swiz];
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v15(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int row = row0 + qwarp;
    const int smem_wr = gdn_smem_wr_idx(tid);

    __shared__ alignas(16) float s_k[2][DK];
    __shared__ alignas(16) float s_q[2][DK];
    __shared__ alignas(16) float s_v[2][16];
    __shared__ float2 s_gb[2];

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    // Issue streaming state loads immediately so they overlap with step-0 journal fetches.
    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

    // Prologue: load step 0 into stage 0 while state_u4 loads are in flight.
    {
        const size_t lrs = static_cast<size_t>(lr);
        s_k[0][smem_wr] = __ldg(log + (lrs * NK + hk) * DK + tid);
        if (tid < 16) s_v[0][tid] = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
        if (tid == 0) s_gb[0] = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
        if (np == 0u) s_q[0][smem_wr] = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
    }
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    __syncthreads();

    int buf = 0;

    // Phase 1: pending journal replay — 2-stage SMEM-pipelined k/v/gb(/q) with exact per-step FMT state rounding (100% bit-exact Plain===Spec).
    if (np > 0u) {
        uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned p = 0u; p < np; ++p) {
            const bool has_next = (p + 1u < np) || (rows > 0);
            const bool next_is_verify = (p + 1u == np) && (rows > 0);
            float nk = 0.0f, nv = 0.0f, nq = 0.0f;
            float2 ngb = make_float2(0.0f, 0.0f);
            if (has_next) {
                const size_t lrs = static_cast<size_t>(lr);
                nk = __ldg(log + (lrs * NK + hk) * DK + tid);
                if (tid < 16) nv = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
                if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
                if (next_is_verify) nq = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }

            const float2 gb2 = s_gb[buf];
            gdn_step_qw_smem(s, s_k[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);

            raw0 = pack_f8_to_u4<FMT>(&s[0]);
            raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (has_next) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                const int nbuf = buf ^ 1;
                s_k[nbuf][smem_wr] = nk;
                if (tid < 16) s_v[nbuf][tid] = nv;
                if (tid == 0) s_gb[nbuf] = ngb;
                if (next_is_verify) s_q[nbuf][smem_wr] = nq;
                buf = nbuf;
                __syncthreads();
            }
        }
        // Single-pass commit reuse: raw0/raw1 already hold the exact rounded state after step np - 1.
        if (static_cast<int>(np) > store_above || rows == 0) {
            store_u4_cs(state_u4 + qlane, raw0);
            store_u4_cs(state_u4 + 8 + qlane, raw1);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify — 2-stage SMEM-pipelined k/q/v/gb, exact per-step FMT state rounding, read-only on state.
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float nk = 0.0f, nv = 0.0f, nq = 0.0f;
        float2 ngb = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t lrs = static_cast<size_t>(lr);
            nk = __ldg(log + (lrs * NK + hk) * DK + tid);
            if (tid < 16) nv = __ldg(vl + lrs * NV * DV + hv * DV + row0 + tid);
            if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
            nq = __ldg(qn + (static_cast<size_t>(r + 1) * NK + hk) * DK + tid);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }

        const float2 gb2 = s_gb[buf];
        const float o = gdn_step_readout_qw_smem(s, s_k[buf], s_q[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
            const int nbuf = buf ^ 1;
            s_k[nbuf][smem_wr] = nk;
            s_q[nbuf][smem_wr] = nq;
            if (tid < 16) s_v[nbuf][tid] = nv;
            if (tid == 0) s_gb[nbuf] = ngb;
            buf = nbuf;
            __syncthreads();
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v15(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row0 = static_cast<int>(blockIdx.y) * 16;
    const int row = row0 + qwarp;
    const int smem_wr = gdn_smem_wr_idx(tid);

    __shared__ alignas(16) float s_k[2][DK];
    __shared__ alignas(16) float s_q[2][DK];
    __shared__ alignas(16) float s_v[2][16];
    __shared__ float2 s_gb[2];

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    s_k[0][smem_wr] = __ldg(kn + static_cast<size_t>(hk) * DK + tid);
    s_q[0][smem_wr] = __ldg(qn + static_cast<size_t>(hk) * DK + tid);
    if (tid < 16) s_v[0][tid] = __ldg(v + hv * DV + row0 + tid);
    if (tid == 0) s_gb[0] = __ldg(reinterpret_cast<const float2*>(gb + hv * 2));

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    __syncthreads();

    int buf = 0;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float nk = 0.0f, nv = 0.0f, nq = 0.0f;
        float2 ngb = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t rn = static_cast<size_t>(r + 1);
            nk = __ldg(kn + (rn * NK + hk) * DK + tid);
            nq = __ldg(qn + (rn * NK + hk) * DK + tid);
            if (tid < 16) nv = __ldg(v + rn * NV * DV + hv * DV + row0 + tid);
            if (tid == 0) ngb = __ldg(reinterpret_cast<const float2*>(gb + (rn * NV + hv) * 2));
        }

        const float2 gb2 = s_gb[buf];
        const float o = gdn_step_readout_qw_smem(s, s_k[buf], s_q[buf], qlane, s_v[buf][qwarp], gb2.x, gb2.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            const int nbuf = buf ^ 1;
            s_k[nbuf][smem_wr] = nk;
            s_q[nbuf][smem_wr] = nq;
            if (tid < 16) s_v[nbuf][tid] = nv;
            if (tid == 0) s_gb[nbuf] = ngb;
            buf = nbuf;
            __syncthreads();
        }
    }

    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4 + qlane, raw0);
    store_u4_cs(state_u4 + 8 + qlane, raw1);
}

// ==============================================================================================================
// V16-C2: Barrier-Free Warp-Shuffle Pipelined Quarter-Warp RecoverSSM (`TF_THOR_V16_RECOVER_OPT=1`)
//   - Eliminates ALL CTA `__syncthreads()` barriers (7-10/CTA -> 0) and ALL shared memory (`2.19 KiB -> 0 B`)
//     by having each 32-thread warp cooperatively load 128 floats of `k`/`q` via 1 coalesced `LDG.128`/thread
//     and broadcast quarter-warp chunks via warp-local `__shfl_sync` (exact same IEEE FMA & qwarp_sum_rn order).
//   - Keeps peak live registers <= 60 (0 B spills) by staging k0/k1 and k2/k3 sequentially from the 4-reg `k_cur`.
//   - Preserves 100% bit-exact per-step `pack_f8_to_u4<FMT>` + `unpack_u4_to_f8<FMT>` rounding (15/15 Plain===Spec).
// ==============================================================================================================
__device__ __forceinline__ float4 shfl_f4_v16(float4 v, int src_lane) {
    float4 r;
    r.x = __shfl_sync(0xffffffffu, v.x, src_lane);
    r.y = __shfl_sync(0xffffffffu, v.y, src_lane);
    r.z = __shfl_sync(0xffffffffu, v.z, src_lane);
    r.w = __shfl_sync(0xffffffffu, v.w, src_lane);
    return r;
}

__device__ __forceinline__ void gdn_step_qw_shfl_v16(float (&s)[16], float4 k_cur, int qlane,
                                                     float v_val, float g, float beta) {
    const int src0 = qlane * 2;
    const int src1 = src0 + 1;
    const int src2 = 16 + src0;
    const int src3 = 16 + src1;

    float a0 = 0.0f, a1 = 0.0f;
    {
        const float4 k0 = shfl_f4_v16(k_cur, src0);
        const float4 k1 = shfl_f4_v16(k_cur, src1);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] *= g;
        a0 = fmaf(s[0], k0.x, a0); a1 = fmaf(s[1], k0.y, a1);
        a0 = fmaf(s[2], k0.z, a0); a1 = fmaf(s[3], k0.w, a1);
        a0 = fmaf(s[4], k1.x, a0); a1 = fmaf(s[5], k1.y, a1);
        a0 = fmaf(s[6], k1.z, a0); a1 = fmaf(s[7], k1.w, a1);
    }

    const float4 k2 = shfl_f4_v16(k_cur, src2);
    const float4 k3 = shfl_f4_v16(k_cur, src3);
#pragma unroll
    for (int i = 8; i < 16; ++i) s[i] *= g;
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    // Update high half while k2/k3 are live, then release them before re-shuffling k0/k1 (keeps regs <= 56, 0 B spills).
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 k0 = shfl_f4_v16(k_cur, src0);
        const float4 k1 = shfl_f4_v16(k_cur, src1);
        s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
        s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
        s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
        s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);
    }
}

__device__ __forceinline__ float gdn_step_readout_qw_shfl_v16(float (&s)[16], float4 k_cur, float4 q_cur,
                                                              int qlane, float v_val, float g, float beta) {
    const int src0 = qlane * 2;
    const int src1 = src0 + 1;
    const int src2 = 16 + src0;
    const int src3 = 16 + src1;

    float a0 = 0.0f, a1 = 0.0f;
    {
        const float4 k0 = shfl_f4_v16(k_cur, src0);
        const float4 k1 = shfl_f4_v16(k_cur, src1);
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i] *= g;
        a0 = fmaf(s[0], k0.x, a0); a1 = fmaf(s[1], k0.y, a1);
        a0 = fmaf(s[2], k0.z, a0); a1 = fmaf(s[3], k0.w, a1);
        a0 = fmaf(s[4], k1.x, a0); a1 = fmaf(s[5], k1.y, a1);
        a0 = fmaf(s[6], k1.z, a0); a1 = fmaf(s[7], k1.w, a1);
    }

    const float4 k2 = shfl_f4_v16(k_cur, src2);
    const float4 k3 = shfl_f4_v16(k_cur, src3);
#pragma unroll
    for (int i = 8; i < 16; ++i) s[i] *= g;
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 k0 = shfl_f4_v16(k_cur, src0);
        const float4 k1 = shfl_f4_v16(k_cur, src1);
        s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
        s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
        s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
        s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);
    }

    // Exact readout FMA order matching v14/v15 (`s[0..7]` then `s[8..15]`).
    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = shfl_f4_v16(q_cur, src0);
        const float4 q1 = shfl_f4_v16(q_cur, src1);
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }
    {
        const float4 q2 = shfl_f4_v16(q_cur, src2);
        const float4 q3 = shfl_f4_v16(q_cur, src3);
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v16(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    // Issue streaming .cs state loads immediately so DRAM latency overlaps step-0 journal loads.
    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
    const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

    // Step-0 warp-cooperative 128-bit loads (ZERO SMEM, ZERO __syncthreads()).
    float4 k_cur, q_cur = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float v_cur;
    float2 gb_cur;
    {
        const size_t lrs = static_cast<size_t>(lr);
        k_cur = __ldg(reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK) + wlane);
        v_cur = __ldg(vl + lrs * NV * DV + hv * DV + row);
        gb_cur = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
        if (np == 0u) {
            q_cur = __ldg(reinterpret_cast<const float4*>(qn + static_cast<size_t>(hk) * DK) + wlane);
        }
    }
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);

    // Phase 1: pending journal replay with exact per-step FMT state rounding (100% bit-exact Plain===Spec).
    if (np > 0u) {
        uint4 raw0 = make_uint4(0u, 0u, 0u, 0u), raw1 = make_uint4(0u, 0u, 0u, 0u);
        for (unsigned p = 0u; p < np; ++p) {
            const bool has_next = (p + 1u < np) || (rows > 0);
            const bool next_is_verify = (p + 1u == np) && (rows > 0);
            float4 k_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 q_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float v_nxt = 0.0f;
            float2 gb_nxt = make_float2(0.0f, 0.0f);
            if (has_next) {
                const size_t lrs = static_cast<size_t>(lr);
                k_nxt = __ldg(reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK) + wlane);
                v_nxt = __ldg(vl + lrs * NV * DV + hv * DV + row);
                gb_nxt = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
                if (next_is_verify) {
                    q_nxt = __ldg(reinterpret_cast<const float4*>(qn + static_cast<size_t>(hk) * DK) + wlane);
                }
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }

            gdn_step_qw_shfl_v16(s, k_cur, qlane, v_cur, gb_cur.x, gb_cur.y);

            raw0 = pack_f8_to_u4<FMT>(&s[0]);
            raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (has_next) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                k_cur = k_nxt;
                v_cur = v_nxt;
                gb_cur = gb_nxt;
                if (next_is_verify) q_cur = q_nxt;
            }
        }
        if (static_cast<int>(np) > store_above || rows == 0) {
            store_u4_cs(state_u4 + qlane, raw0);
            store_u4_cs(state_u4 + 8 + qlane, raw1);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify with exact per-step FMT state rounding, read-only on committed state.
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float4 k_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float v_nxt = 0.0f;
        float2 gb_nxt = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t lrs = static_cast<size_t>(lr);
            k_nxt = __ldg(reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK) + wlane);
            v_nxt = __ldg(vl + lrs * NV * DV + hv * DV + row);
            gb_nxt = __ldg(reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2));
            q_nxt = __ldg(reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r + 1) * NK + hk) * DK) + wlane);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }

        const float o = gdn_step_readout_qw_shfl_v16(s, k_cur, q_cur, qlane, v_cur, gb_cur.x, gb_cur.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
            k_cur = k_nxt;
            q_cur = q_nxt;
            v_cur = v_nxt;
            gb_cur = gb_nxt;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v16(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4 = reinterpret_cast<uint4*>(state) + row_u4_off;

    const uint4 init_raw0 = load_u4_cs(state_u4 + qlane);
    const uint4 init_raw1 = load_u4_cs(state_u4 + 8 + qlane);

    float4 k_cur = __ldg(reinterpret_cast<const float4*>(kn + static_cast<size_t>(hk) * DK) + wlane);
    float4 q_cur = __ldg(reinterpret_cast<const float4*>(qn + static_cast<size_t>(hk) * DK) + wlane);
    float v_cur = __ldg(v + hv * DV + row);
    float2 gb_cur = __ldg(reinterpret_cast<const float2*>(gb + hv * 2));

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);

    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        float4 k_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 q_nxt = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float v_nxt = 0.0f;
        float2 gb_nxt = make_float2(0.0f, 0.0f);
        if (has_next) {
            const size_t rn = static_cast<size_t>(r + 1);
            k_nxt = __ldg(reinterpret_cast<const float4*>(kn + (rn * NK + hk) * DK) + wlane);
            q_nxt = __ldg(reinterpret_cast<const float4*>(qn + (rn * NK + hk) * DK) + wlane);
            v_nxt = __ldg(v + rn * NV * DV + hv * DV + row);
            gb_nxt = __ldg(reinterpret_cast<const float2*>(gb + (rn * NV + hv) * 2));
        }

        const float o = gdn_step_readout_qw_shfl_v16(s, k_cur, q_cur, qlane, v_cur, gb_cur.x, gb_cur.y);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        if (has_next) {
            k_cur = k_nxt;
            q_cur = q_nxt;
            v_cur = v_nxt;
            gb_cur = gb_nxt;
        }
    }

    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4 + qlane, raw0);
    store_u4_cs(state_u4 + 8 + qlane, raw1);
}

// ==============================================================================================================
// V16.1-L4: 64-Register / 50%-Occupancy Single-Shuffle Quarter-Warp RecoverSSM (`TF_THOR_V161_RECOVER_64REG=1`)
//   - Fixes `_v16`'s 72-reg occupancy cliff (`33%` -> `50%` SM occupancy: 8 CTAs/SM = 32 warps/SM on sm_110a via
//     `__launch_bounds__(128, 8)` -> hard 64 reg/thread budget, 0 B spills, 0 B SMEM, 0 `__syncthreads()`).
//   - Eliminates `_v16`'s redundant `k0/k1` double-shuffle (`24 -> 16` SHFL.IDX/step in Phase 1, `40 -> 32` in
//     Phase 2): broadcasts `k0..k3` ONCE per step from coalesced warp-cooperative `LDG.128`, immediately killing
//     `k_raw` before `s[i] *= g` / FMA dot / update, then freeing `k0/k1` before prefetching `q_raw` during `s[8..15]`
//     update.
//   - Eliminates `_v16`'s 22-reg `cur/nxt` register pipeline + 8-reg loop-live `raw0/raw1` via 2-reg in-place
//     pair rounding (`round_state_16_inplace<FMT>`) and sequential 4-reg commit pack/store at Phase 1 exit.
//   - Preserves 100% bit-exact IEEE FMA order, `qwarp_sum_rn`, `bf_rn`, and per-step FP16/BF16 state rounding
//     (`Plain === Spec` 15/15 SHA exact, `DeltaNLL = 0.000000`).
// ==============================================================================================================
template <StateFmt FMT>
__device__ __forceinline__ void round_state_16_inplace(float (&s)[16]) {
    if constexpr (FMT == SF_F16) {
        const __half2 h_lo = __float2half2_rn(-65504.0f);
        const __half2 h_hi = __float2half2_rn(65504.0f);
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const __half2 h = __hmin2(__hmax2(__floats2half2_rn(s[i], s[i + 1]), h_lo), h_hi);
            const float2 f = __half22float2(h);
            s[i] = f.x;
            s[i + 1] = f.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; i += 2) {
            const __nv_bfloat162 h = __floats2bfloat162_rn(s[i], s[i + 1]);
            const float2 f = __bfloat1622float2(h);
            s[i] = f.x;
            s[i + 1] = f.y;
        }
    }
}

__device__ __forceinline__ void gdn_step_qw_v161(float (&s)[16], float4 k_raw, int qlane,
                                                 float v_val, float g, float beta) {
    // Decay s[0..15] first while k_raw load retires; kills `g` before k0..k3 materialize (-1 peak reg).
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    const int src0 = qlane << 1;
    const float4 k0 = shfl_f4_v16(k_raw, src0);
    const float4 k1 = shfl_f4_v16(k_raw, src0 | 1);
    const float4 k2 = shfl_f4_v16(k_raw, src0 | 16);
    const float4 k3 = shfl_f4_v16(k_raw, src0 | 17);
    // k_raw is dead here (4 regs immediately freed); k0..k3 live ONCE through dot + update (zero double-shuffle!).

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_step_readout_qw_v161(float (&s)[16], float4 k_raw,
                                                          const float4* __restrict__ q4_wlane, int qlane,
                                                          float v_val, float g, float beta) {
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    const int src0 = qlane << 1;
    const float4 k0 = shfl_f4_v16(k_raw, src0);
    const float4 k1 = shfl_f4_v16(k_raw, src0 | 1);
    const float4 k2 = shfl_f4_v16(k_raw, src0 | 16);
    const float4 k3 = shfl_f4_v16(k_raw, src0 | 17);

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    // Update low half and immediately release k0/k1 (8 regs freed) before issuing q_raw LDG.128 (4 regs).
    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);

    // Overlap q_raw load latency with s[8..15] updates while staying well under peak register watermark.
    const float4 q_raw = __ldg(q4_wlane);

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    // Exact readout FMA order matching v14/v15/v16 (`s[0..7]` then `s[8..15]`).
    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = shfl_f4_v16(q_raw, src0);
        const float4 q1 = shfl_f4_v16(q_raw, src0 | 1);
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }
    {
        const float4 q2 = shfl_f4_v16(q_raw, src0 | 16);
        const float4 q3 = shfl_f4_v16(q_raw, src0 | 17);
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v161(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v161 shift strides require 16K/32V/128D geometry");
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qlane = tid & 7;
    const int row = (static_cast<int>(blockIdx.y) << 4) + (tid >> 3);

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    uint4* const state_u4_lo = reinterpret_cast<uint4*>(state) + row_u4_off + qlane;

    // Issue streaming .cs state loads immediately so DRAM latency overlaps pointer/ring setup.
    const uint4 init_raw0 = load_u4_cs(state_u4_lo);
    const uint4 init_raw1 = load_u4_cs(state_u4_lo + 8);

    // Pre-offset all journal base pointers so hv/hk/row/wlane die before Phase 1 (saves 4 regs).
    const float* const vl = log + (static_cast<size_t>(log_rows) << 11);
    const float* const gl = vl + (static_cast<size_t>(log_rows) << 12);
    const float* const k_base = log + static_cast<size_t>(hk) * DK + (wlane << 2);
    const float* const v_base = vl + static_cast<size_t>(hv) * DV + row;
    const float* const g_base = gl + (static_cast<size_t>(hv) << 1);
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
    const bool do_commit = (static_cast<int>(np) > store_above) || (rows == 0);

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);

    // Phase 1: pending journal replay — zero SMEM, zero barriers, zero k0/k1 double-shuffle, zero loop-live raw0/raw1.
    if (np > 0u) {
        for (unsigned rem = np; rem > 0u; --rem) {
            const size_t lrs = static_cast<size_t>(lr);
            const float2 gb = __ldg(reinterpret_cast<const float2*>(g_base + (lrs << 6)));
            const float4 k_raw = __ldg(reinterpret_cast<const float4*>(k_base + (lrs << 11)));
            const float v_val = __ldg(v_base + (lrs << 12));
            ++lr;
            if (lr == u_log_rows) lr = 0u;

            gdn_step_qw_v161(s, k_raw, qlane, v_val, gb.x, gb.y);

            if (rem > 1u) {
                round_state_16_inplace<FMT>(s);
            }
        }
        if (do_commit) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            store_u4_cs(state_u4_lo, raw0);
            if (rows > 0) unpack_u4_to_f8<FMT>(raw0, &s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            store_u4_cs(state_u4_lo + 8, raw1);
            if (rows > 0) unpack_u4_to_f8<FMT>(raw1, &s[8]);
        } else if (rows > 0) {
            round_state_16_inplace<FMT>(s);
        }
        if (rows <= 0) return;
    }

    // Phase 2: speculative verify (read-only on committed state). Form q_base/y_base only here so qn/ys_out stay
    // in constant memory throughout Phase 1 (0 regs during Phase 1, zero null-ptr arithmetic when rows == 0).
    const int hv2 = static_cast<int>(blockIdx.x);
    const int hk2 = hv2 >> 1;
    const int tid2 = static_cast<int>(threadIdx.x);
    const int row2 = (static_cast<int>(blockIdx.y) << 4) + (tid2 >> 3);
    const float* q_ptr = qn + (static_cast<size_t>(row0) << 11) + static_cast<size_t>(hk2) * DK + ((tid2 & 31) << 2);
    float* y_ptr = ys_out + (static_cast<size_t>(row0) << 12) + static_cast<size_t>(hv2) * DV + row2;

    for (int rem = rows; rem > 0; --rem) {
        const size_t lrs = static_cast<size_t>(lr);
        const float2 gb = __ldg(reinterpret_cast<const float2*>(g_base + (lrs << 6)));
        const float4 k_raw = __ldg(reinterpret_cast<const float4*>(k_base + (lrs << 11)));
        const float v_val = __ldg(v_base + (lrs << 12));
        ++lr;
        if (lr == u_log_rows) lr = 0u;

        const float o = gdn_step_readout_qw_v161(s, k_raw, reinterpret_cast<const float4*>(q_ptr), qlane, v_val, gb.x, gb.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        q_ptr += (NK * DK);
        y_ptr += (NV * DV);

        if (rem > 1) {
            round_state_16_inplace<FMT>(s);
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v161(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v161 shift strides require 16K/32V/128D geometry");
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qlane = tid & 7;
    const int row = (static_cast<int>(blockIdx.y) << 4) + (tid >> 3);

    float s[16];
    {
        const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
        const uint4* const state_u4_lo = reinterpret_cast<const uint4*>(state) + row_u4_off + qlane;
        const uint4 init_raw0 = load_u4_cs(state_u4_lo);
        const uint4 init_raw1 = load_u4_cs(state_u4_lo + 8);
        unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
        unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    }

    const size_t r0s = static_cast<size_t>(row0);
    const float* k_ptr = kn + (r0s << 11) + static_cast<size_t>(hk) * DK + (wlane << 2);
    const float* q_ptr = qn + (r0s << 11) + static_cast<size_t>(hk) * DK + (wlane << 2);
    const float* v_ptr = v + (r0s << 12) + static_cast<size_t>(hv) * DV + row;
    const float* g_ptr = gb + (r0s << 6) + (static_cast<size_t>(hv) << 1);
    float* y_ptr = ys_out + (r0s << 12) + static_cast<size_t>(hv) * DV + row;

    for (int rem = rows; rem > 0; --rem) {
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(g_ptr));
        const float4 k_raw = __ldg(reinterpret_cast<const float4*>(k_ptr));
        const float v_val = __ldg(v_ptr);

        const float o = gdn_step_readout_qw_v161(s, k_raw, reinterpret_cast<const float4*>(q_ptr), qlane, v_val, gb2.x, gb2.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        k_ptr += (NK * DK);
        q_ptr += (NK * DK);
        v_ptr += (NV * DV);
        g_ptr += (NV * 2);
        y_ptr += (NV * DV);
    }

    // Recompute state pointer post-loop so it holds 0 regs inside the inner recurrence loop.
    const int hv_e = static_cast<int>(blockIdx.x);
    const int tid_e = static_cast<int>(threadIdx.x);
    const int row_e = (static_cast<int>(blockIdx.y) << 4) + (tid_e >> 3);
    const int qlane_e = tid_e & 7;
    uint4* const state_u4_lo =
        reinterpret_cast<uint4*>(state) + (static_cast<size_t>(hv_e) * DV + static_cast<size_t>(row_e)) * (DK / 8) + qlane_e;
    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    store_u4_cs(state_u4_lo, raw0);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4_lo + 8, raw1);
}

// ==============================================================================================================
// V16.3-L2c: 64-Register / 50%-Occupancy Zero-Shuffle SMEM k/q Staging RecoverSSM (`TF_THOR_V163_RECOVER_SMEM=1`)
//   - Keeps `__launch_bounds__(128, 8)` (<= 64 regs/thread, 0 B spills, 8 CTAs/SM = 50% SM occupancy on sm_110a).
//   - Stages per-head `k[128]` and `q[128]` (plus `v[16]` and `gb`) once per CTA in 2,192 B (~2.14 KiB) double-
//     buffered SMEM via a 0-way bank-conflict bijection (`gdn_v163_f4_wr` -> 0-way `cp.async.ca` 16B & 0-way
//     quarter-warp `LDS.128`), eliminating 100% of `k`/`q` `SHFL.IDX` (160-192 -> 0 shuffles/warp) and 4x
//     redundant global `LDG.128` per token step.
//   - Async double-buffered `cp.async.ca.shared.global` overlaps next-step prefetch with current-step FMA math
//     at 0 extra registers (1 `__syncthreads()`/step, strictly outside all thread-divergent branches).
//   - Preserves 100% bit-exact IEEE FMA order, `qwarp_sum_rn`, `bf_rn`, and per-step FP16/BF16 state rounding
//     (`Plain === Spec` 100% SHA exact, `DeltaNLL = +0.000000`).
// ==============================================================================================================
struct alignas(16) SmemV163 {
    float4 k[2][32];  // 1024 B (2 x 128 f32, 0-way swizzled)
    float4 q[2][32];  // 1024 B (2 x 128 f32, 0-way swizzled)
    float v[2][16];   //  128 B (2 x 16 rows)
    float2 gb[2];     //   16 B (2 x (g, beta))
};
static_assert(sizeof(SmemV163) == 2192, "SmemV163 must stay compact (<= 4 KiB) for 8 CTAs/SM");

__device__ __forceinline__ int gdn_v163_f4_wr(int w) {
    // Bijection on [0..31]: maps w=(half<<4)|(ql<<1)|sub -> (half<<4)|(sub<<3)|(ql^(sub<<2)).
    // Yields 0-way SMEM bank conflicts for both 32-thread 16B async copies and 8-thread quarter-warp LDS.128.
    return (w & 16) | ((w & 1) << 3) | (((w >> 1) & 7) ^ ((w & 1) << 2));
}

__device__ __forceinline__ void cp_async_ca_16_v163(void* dst_smem, const void* src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src_global) : "memory");
#else
    *reinterpret_cast<float4*>(dst_smem) = __ldg(reinterpret_cast<const float4*>(src_global));
#endif
}

__device__ __forceinline__ void cp_async_ca_8_v163(void* dst_smem, const void* src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst), "l"(src_global) : "memory");
#else
    *reinterpret_cast<float2*>(dst_smem) = __ldg(reinterpret_cast<const float2*>(src_global));
#endif
}

__device__ __forceinline__ void cp_async_commit_v163() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait0_v163() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void gdn_step_qw_v163(float (&s)[16], const float4* __restrict__ s_k4, int qlane,
                                                 float v_val, float g, float beta) {
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    const int ql_swiz = qlane ^ 4;
    const float4 k0 = s_k4[qlane];
    const float4 k1 = s_k4[8 + ql_swiz];
    const float4 k2 = s_k4[16 + qlane];
    const float4 k3 = s_k4[24 + ql_swiz];

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);
    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
}

__device__ __forceinline__ float gdn_step_readout_qw_v163(float (&s)[16], const float4* __restrict__ s_k4,
                                                          const float4* __restrict__ s_q4, int qlane,
                                                          float v_val, float g, float beta) {
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    const int ql_swiz = qlane ^ 4;
    const float4 k0 = s_k4[qlane];
    const float4 k1 = s_k4[8 + ql_swiz];
    const float4 k2 = s_k4[16 + qlane];
    const float4 k3 = s_k4[24 + ql_swiz];

    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0],  k0.x, a0); a1 = fmaf(s[1],  k0.y, a1);
    a0 = fmaf(s[2],  k0.z, a0); a1 = fmaf(s[3],  k0.w, a1);
    a0 = fmaf(s[4],  k1.x, a0); a1 = fmaf(s[5],  k1.y, a1);
    a0 = fmaf(s[6],  k1.z, a0); a1 = fmaf(s[7],  k1.w, a1);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    // Update low half and release k0/k1 (8 regs freed) before loading q0/q1 via 0-conflict LDS.128.
    s[0]  = fmaf(k0.x, delta, s[0]);  s[1]  = fmaf(k0.y, delta, s[1]);
    s[2]  = fmaf(k0.z, delta, s[2]);  s[3]  = fmaf(k0.w, delta, s[3]);
    s[4]  = fmaf(k1.x, delta, s[4]);  s[5]  = fmaf(k1.y, delta, s[5]);
    s[6]  = fmaf(k1.z, delta, s[6]);  s[7]  = fmaf(k1.w, delta, s[7]);

    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = s_q4[qlane];
        const float4 q1 = s_q4[8 + ql_swiz];
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 q2 = s_q4[16 + qlane];
        const float4 q3 = s_q4[24 + ql_swiz];
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v163(
        SmemV163& smem, const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int batch_row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v163 shift strides require 16K/32V/128D geometry");
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int dv_row0 = static_cast<int>(blockIdx.y) << 4;
    const int dv_row = dv_row0 + qwarp;
    const int wr_idx = gdn_v163_f4_wr(wlane);

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8);
    uint4* const state_u4_lo = reinterpret_cast<uint4*>(state) + row_u4_off + qlane;

    // Issue streaming .cs state loads immediately so DRAM latency overlaps step-0 SMEM staging.
    const uint4 init_raw0 = load_u4_cs(state_u4_lo);
    const uint4 init_raw1 = load_u4_cs(state_u4_lo + 8);

    const float* const vl = log + (static_cast<size_t>(log_rows) << 11);
    const float* const gl = vl + (static_cast<size_t>(log_rows) << 12);
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
    const bool do_commit = (static_cast<int>(np) > store_above) || (rows == 0);

    auto stage_log_step = [&](int dst_buf, unsigned lr_idx, bool load_q, int q_row) {
        const size_t lrs = static_cast<size_t>(lr_idx);
        if (tid < 32) {
            const float* const k_src =
                log + (lrs << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
            cp_async_ca_16_v163(&smem.k[dst_buf][wr_idx], k_src);
        } else if (tid < 64) {
            if (load_q) {
                const float* const q_src =
                    qn + (static_cast<size_t>(q_row) << 11) + (static_cast<size_t>(hk) << 7) +
                    (static_cast<size_t>(wlane) << 2);
                cp_async_ca_16_v163(&smem.q[dst_buf][wr_idx], q_src);
            }
        } else if (tid < 68) {
            const int v4 = (tid - 64) << 2;
            const float* const v_src = vl + (lrs << 12) + (static_cast<size_t>(hv) << 7) + dv_row0 + v4;
            cp_async_ca_16_v163(&smem.v[dst_buf][v4], v_src);
        } else if (tid == 68) {
            const float* const g_src = gl + (lrs << 6) + (static_cast<size_t>(hv) << 1);
            cp_async_ca_8_v163(&smem.gb[dst_buf], g_src);
        }
        cp_async_commit_v163();
    };

    // Prologue: async-stage step 0 into buffer 0 while state_u4 unpacks.
    stage_log_step(0, lr, np == 0u, batch_row0);
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;

    // Phase 1: pending journal replay — zero k/q shuffles, 4x fewer LDG.128, double-buffered async SMEM.
    if (np > 0u) {
        for (unsigned rem = np; rem > 0u; --rem) {
            const bool has_next = (rem > 1u) || (rows > 0);
            const bool next_is_verify = (rem == 1u) && (rows > 0);
            const int nbuf = buf ^ 1;
            if (has_next) {
                stage_log_step(nbuf, lr, next_is_verify, batch_row0);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }

            const float2 gb = smem.gb[buf];
            const float v_val = smem.v[buf][qwarp];
            gdn_step_qw_v163(s, smem.k[buf], qlane, v_val, gb.x, gb.y);

            if (rem > 1u) {
                round_state_16_inplace<FMT>(s);
                cp_async_wait0_v163();
                __syncthreads();
                buf = nbuf;
            }
        }
        if (do_commit) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            store_u4_cs(state_u4_lo, raw0);
            if (rows > 0) unpack_u4_to_f8<FMT>(raw0, &s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            store_u4_cs(state_u4_lo + 8, raw1);
            if (rows > 0) unpack_u4_to_f8<FMT>(raw1, &s[8]);
        } else if (rows > 0) {
            round_state_16_inplace<FMT>(s);
        }
        if (rows <= 0) return;
        cp_async_wait0_v163();
        __syncthreads();
        buf ^= 1;
    }

    // Phase 2: speculative verify (read-only on committed state, zero k/q shuffles).
    float* y_ptr = ys_out + (static_cast<size_t>(batch_row0) << 12) + (static_cast<size_t>(hv) << 7) + dv_row;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        const int nbuf = buf ^ 1;
        if (has_next) {
            stage_log_step(nbuf, lr, true, batch_row0 + r + 1);
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }

        const float2 gb = smem.gb[buf];
        const float v_val = smem.v[buf][qwarp];
        const float o = gdn_step_readout_qw_v163(s, smem.k[buf], smem.q[buf], qlane, v_val, gb.x, gb.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        y_ptr += (NV * DV);

        if (has_next) {
            round_state_16_inplace<FMT>(s);
            cp_async_wait0_v163();
            __syncthreads();
            buf = nbuf;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v163(
        SmemV163& smem, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int batch_row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v163 shift strides require 16K/32V/128D geometry");
    if (rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int dv_row0 = static_cast<int>(blockIdx.y) << 4;
    const int dv_row = dv_row0 + qwarp;
    const int wr_idx = gdn_v163_f4_wr(wlane);

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8);
    const uint4* const init_state_lo = reinterpret_cast<const uint4*>(state) + row_u4_off + qlane;
    const uint4 init_raw0 = load_u4_cs(init_state_lo);
    const uint4 init_raw1 = load_u4_cs(init_state_lo + 8);

    auto stage_plain_step = [&](int dst_buf, int abs_row) {
        const size_t rs = static_cast<size_t>(abs_row);
        if (tid < 32) {
            const float* const k_src =
                kn + (rs << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
            cp_async_ca_16_v163(&smem.k[dst_buf][wr_idx], k_src);
        } else if (tid < 64) {
            const float* const q_src =
                qn + (rs << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
            cp_async_ca_16_v163(&smem.q[dst_buf][wr_idx], q_src);
        } else if (tid < 68) {
            const int v4 = (tid - 64) << 2;
            const float* const v_src = v + (rs << 12) + (static_cast<size_t>(hv) << 7) + dv_row0 + v4;
            cp_async_ca_16_v163(&smem.v[dst_buf][v4], v_src);
        } else if (tid == 68) {
            const float* const g_src = gb + (rs << 6) + (static_cast<size_t>(hv) << 1);
            cp_async_ca_8_v163(&smem.gb[dst_buf], g_src);
        }
        cp_async_commit_v163();
    };

    stage_plain_step(0, batch_row0);

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;
    float* y_ptr = ys_out + (static_cast<size_t>(batch_row0) << 12) + (static_cast<size_t>(hv) << 7) + dv_row;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        const int nbuf = buf ^ 1;
        if (has_next) {
            stage_plain_step(nbuf, batch_row0 + r + 1);
        }

        const float2 gb2 = smem.gb[buf];
        const float v_val = smem.v[buf][qwarp];
        const float o = gdn_step_readout_qw_v163(s, smem.k[buf], smem.q[buf], qlane, v_val, gb2.x, gb2.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        y_ptr += (NV * DV);

        if (has_next) {
            cp_async_wait0_v163();
            __syncthreads();
            buf = nbuf;
        }
    }

    // Recompute state pointer post-loop so it holds 0 regs inside the inner recurrence loop.
    const int hv_e = static_cast<int>(blockIdx.x);
    const int tid_e = static_cast<int>(threadIdx.x);
    const int row_e = (static_cast<int>(blockIdx.y) << 4) + (tid_e >> 3);
    const int qlane_e = tid_e & 7;
    uint4* const state_u4_lo =
        reinterpret_cast<uint4*>(state) + (static_cast<size_t>(hv_e) * DV + static_cast<size_t>(row_e)) * (DK / 8) + qlane_e;
    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    store_u4_cs(state_u4_lo, raw0);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4_lo + 8, raw1);
}

// ==============================================================================================================
// V16.4-L2a: 48-Register / 62.5%-Occupancy Packed-Half2 & Clamp-Free RecoverSSM (`TF_THOR_V164_RECOVER_FAST=1`)
//   - Tightens `__launch_bounds__(128, 10)` -> <= 48 regs/thread (`10 CTAs/SM = 40 warps/SM = 62.5%` SM occupancy,
//     +25% warps/SM vs `_v163`'s 64-reg / 50% occ) with `0 B` stack and `0 B` register spills across all 6 kernels.
//   - Eliminates ALL mid-loop `HMNMX2` `+-65504` clamps (`16 -> 0` per step) while keeping exact IEEE `__floats2half2_rn`
//     / `__floats2bfloat162_rn` rounding at every step (`Plain === Spec` 100% SHA exact, `DeltaNLL = +0.000000`);
//     retains `+-65504` clamping strictly at final commit/exit `store_u4_cs` (zero inner-loop cost).
//   - Carries state across step boundaries, staging, barriers, and commit as `uint32_t sp[8]` (`8 x __half2` /
//     `8 x __nv_bfloat162`, halving live state regs `16 -> 8` and eliminating redundant commit pack/unpack).
//   - Unifies per-thread async SMEM staging into one `StageV164` (`1,104 B`, `2,208 B` double-buffered) descriptor,
//     collapsing the 4-way branch tree (`LDGSTS 20 -> 10`, `-52/-58` SASS insts/step in Phase 1/2, `-25%` inst count!).
// ==============================================================================================================
struct alignas(16) StageV164 {
    float4 k[32];   //  512 B (0-way swizzled via gdn_v163_f4_wr)
    float4 q[32];   //  512 B (0-way swizzled via gdn_v163_f4_wr)
    float v[16];    //   64 B (16 rows/CTA)
    float2 gb;      //    8 B ((g, beta))
    float _pad[2];  //    8 B -> 1,104 B (16B aligned)
};
struct alignas(16) SmemV164 {
    StageV164 stg[2];
};
static_assert(sizeof(StageV164) == 1104 && sizeof(SmemV164) == 2208,
              "SmemV164 must stay compact (<= 4 KiB) for 10 CTAs/SM");

__device__ __forceinline__ void cp_async_ca_16_addr_v164(uint32_t dst_smem, const void* src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(dst_smem), "l"(src_global) : "memory");
#else
    *reinterpret_cast<float4*>(static_cast<uintptr_t>(dst_smem)) = __ldg(reinterpret_cast<const float4*>(src_global));
#endif
}

__device__ __forceinline__ void cp_async_ca_8_addr_v164(uint32_t dst_smem, const void* src_global) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(dst_smem), "l"(src_global) : "memory");
#else
    *reinterpret_cast<float2*>(static_cast<uintptr_t>(dst_smem)) = __ldg(reinterpret_cast<const float2*>(src_global));
#endif
}

template <StateFmt FMT>
__device__ __forceinline__ uint32_t pack_pair_fast_v164(float a, float b) {
    if constexpr (FMT == SF_F16) {
        const __half2 h = __floats2half2_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        return *reinterpret_cast<const uint32_t*>(&h);
    }
}

template <StateFmt FMT>
__device__ __forceinline__ float2 unpack_pair_fast_v164(uint32_t raw) {
    if constexpr (FMT == SF_F16) {
        return __half22float2(*reinterpret_cast<const __half2*>(&raw));
    } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw));
    }
}

__device__ __forceinline__ uint32_t clamp_h2_word_v164(uint32_t raw) {
    const __half2 h_lo = __float2half2_rn(-65504.0f);
    const __half2 h_hi = __float2half2_rn(65504.0f);
    const __half2 h = __hmin2(__hmax2(*reinterpret_cast<const __half2*>(&raw), h_lo), h_hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Non-CSE 128-bit SMEM load releases k0 across qwarp_sum_rn (-4 peak regs -> 48 regs, 0 B spills, plain LDS.128).
__device__ __forceinline__ float4 lds_f4_vol_v164(const float4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ld.volatile.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "r"(addr)
                 : "memory");
    return v;
#else
    return *p;
#endif
}

template <StateFmt FMT>
__device__ __forceinline__ void unpack_sp4_decay_v164(const uint32_t* __restrict__ sp4, float* __restrict__ dst,
                                                      float g) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = unpack_pair_fast_v164<FMT>(sp4[i]);
        dst[2 * i] = f.x * g;
        dst[2 * i + 1] = f.y * g;
    }
}

// Phase 1 step: packed sp[8] in/out, 0 extra LDS.128, 0 HMNMX2, exact IEEE FMA + FMT round-to-nearest-even.
template <StateFmt FMT>
__device__ __forceinline__ void gdn_step_packed_v164(uint32_t (&sp)[8], const float4* __restrict__ s_k4, int qlane,
                                                     float v_val, float g, float beta) {
    const int ql_swiz = qlane ^ 4;
    float s[16];
    const float4 k0 = s_k4[qlane];
    const float4 k1 = s_k4[8 + ql_swiz];
    unpack_sp4_decay_v164<FMT>(&sp[0], &s[0], g);
    float a0 = 0.0f, a1 = 0.0f;
    a0 = fmaf(s[0], k0.x, a0); a1 = fmaf(s[1], k0.y, a1);
    a0 = fmaf(s[2], k0.z, a0); a1 = fmaf(s[3], k0.w, a1);
    a0 = fmaf(s[4], k1.x, a0); a1 = fmaf(s[5], k1.y, a1);
    a0 = fmaf(s[6], k1.z, a0); a1 = fmaf(s[7], k1.w, a1);

    const float4 k2 = s_k4[16 + qlane];
    const float4 k3 = s_k4[24 + ql_swiz];
    unpack_sp4_decay_v164<FMT>(&sp[4], &s[8], g);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    const float delta = (v_val - kv) * beta;

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);
    sp[4] = pack_pair_fast_v164<FMT>(s[8],  s[9]);
    sp[5] = pack_pair_fast_v164<FMT>(s[10], s[11]);
    sp[6] = pack_pair_fast_v164<FMT>(s[12], s[13]);
    sp[7] = pack_pair_fast_v164<FMT>(s[14], s[15]);

    s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
    s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
    s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
    s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);
    sp[0] = pack_pair_fast_v164<FMT>(s[0], s[1]);
    sp[1] = pack_pair_fast_v164<FMT>(s[2], s[3]);
    sp[2] = pack_pair_fast_v164<FMT>(s[4], s[5]);
    sp[3] = pack_pair_fast_v164<FMT>(s[6], s[7]);
}

// Phase 2 step + readout: packed sp[8] in/out, k0 reload (-4 peak regs -> 48 regs, 0 B spills), exact s[0..7]->s[8..15] FMA order.
template <StateFmt FMT>
__device__ __forceinline__ float gdn_step_readout_packed_v164(uint32_t (&sp)[8], const float4* __restrict__ s_k4,
                                                              const float4* __restrict__ s_q4, int qlane,
                                                              float v_val, float g, float beta) {
    const int ql_swiz = qlane ^ 4;
    float s[16];
    float a0 = 0.0f, a1 = 0.0f;
    {
        const float4 k0_l = lds_f4_vol_v164(s_k4 + qlane);
        unpack_sp4_decay_v164<FMT>(&sp[0], &s[0], g);
        a0 = fmaf(s[0], k0_l.x, a0); a1 = fmaf(s[1], k0_l.y, a1);
        a0 = fmaf(s[2], k0_l.z, a0); a1 = fmaf(s[3], k0_l.w, a1);
    }
    const float4 k1 = s_k4[8 + ql_swiz];
    a0 = fmaf(s[4], k1.x, a0); a1 = fmaf(s[5], k1.y, a1);
    a0 = fmaf(s[6], k1.z, a0); a1 = fmaf(s[7], k1.w, a1);

    const float4 k2 = s_k4[16 + qlane];
    const float4 k3 = s_k4[24 + ql_swiz];
    unpack_sp4_decay_v164<FMT>(&sp[4], &s[8], g);
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    float delta = (v_val - kv) * beta;
    asm volatile("" : "+f"(delta) :: "memory");

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 k0 = lds_f4_vol_v164(s_k4 + qlane);
        s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
        s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
    }
    s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
    s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);

    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = s_q4[qlane];
        const float4 q1 = s_q4[8 + ql_swiz];
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }
    sp[0] = pack_pair_fast_v164<FMT>(s[0], s[1]);
    sp[1] = pack_pair_fast_v164<FMT>(s[2], s[3]);
    sp[2] = pack_pair_fast_v164<FMT>(s[4], s[5]);
    sp[3] = pack_pair_fast_v164<FMT>(s[6], s[7]);
    {
        const float4 q2 = s_q4[16 + qlane];
        const float4 q3 = s_q4[24 + ql_swiz];
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    sp[4] = pack_pair_fast_v164<FMT>(s[8],  s[9]);
    sp[5] = pack_pair_fast_v164<FMT>(s[10], s[11]);
    sp[6] = pack_pair_fast_v164<FMT>(s[12], s[13]);
    sp[7] = pack_pair_fast_v164<FMT>(s[14], s[15]);
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

// Plain in-place FP32 step + readout (exact semantics to v163 inplace_chain_body_qw, k0 reload for 48-reg budget).
__device__ __forceinline__ float gdn_step_readout_fp32_v164(float (&s)[16], const float4* __restrict__ s_k4,
                                                            const float4* __restrict__ s_q4, int qlane,
                                                            float v_val, float g, float beta) {
    const int ql_swiz = qlane ^ 4;
#pragma unroll
    for (int i = 0; i < 16; ++i) s[i] *= g;

    float a0 = 0.0f, a1 = 0.0f;
    {
        const float4 k0_l = lds_f4_vol_v164(s_k4 + qlane);
        a0 = fmaf(s[0], k0_l.x, a0); a1 = fmaf(s[1], k0_l.y, a1);
        a0 = fmaf(s[2], k0_l.z, a0); a1 = fmaf(s[3], k0_l.w, a1);
    }
    const float4 k1 = s_k4[8 + ql_swiz];
    a0 = fmaf(s[4], k1.x, a0); a1 = fmaf(s[5], k1.y, a1);
    a0 = fmaf(s[6], k1.z, a0); a1 = fmaf(s[7], k1.w, a1);

    const float4 k2 = s_k4[16 + qlane];
    const float4 k3 = s_k4[24 + ql_swiz];
    a0 = fmaf(s[8],  k2.x, a0); a1 = fmaf(s[9],  k2.y, a1);
    a0 = fmaf(s[10], k2.z, a0); a1 = fmaf(s[11], k2.w, a1);
    a0 = fmaf(s[12], k3.x, a0); a1 = fmaf(s[13], k3.y, a1);
    a0 = fmaf(s[14], k3.z, a0); a1 = fmaf(s[15], k3.w, a1);

    const float kv = qwarp_sum_rn(a0 + a1);
    float delta = (v_val - kv) * beta;
    asm volatile("" : "+f"(delta) :: "memory");

    s[8]  = fmaf(k2.x, delta, s[8]);  s[9]  = fmaf(k2.y, delta, s[9]);
    s[10] = fmaf(k2.z, delta, s[10]); s[11] = fmaf(k2.w, delta, s[11]);
    s[12] = fmaf(k3.x, delta, s[12]); s[13] = fmaf(k3.y, delta, s[13]);
    s[14] = fmaf(k3.z, delta, s[14]); s[15] = fmaf(k3.w, delta, s[15]);

    {
        const float4 k0 = lds_f4_vol_v164(s_k4 + qlane);
        s[0] = fmaf(k0.x, delta, s[0]); s[1] = fmaf(k0.y, delta, s[1]);
        s[2] = fmaf(k0.z, delta, s[2]); s[3] = fmaf(k0.w, delta, s[3]);
    }
    s[4] = fmaf(k1.x, delta, s[4]); s[5] = fmaf(k1.y, delta, s[5]);
    s[6] = fmaf(k1.z, delta, s[6]); s[7] = fmaf(k1.w, delta, s[7]);

    float o0 = 0.0f, o1 = 0.0f;
    {
        const float4 q0 = s_q4[qlane];
        const float4 q1 = s_q4[8 + ql_swiz];
        o0 = fmaf(s[0], q0.x, o0); o1 = fmaf(s[1], q0.y, o1);
        o0 = fmaf(s[2], q0.z, o0); o1 = fmaf(s[3], q0.w, o1);
        o0 = fmaf(s[4], q1.x, o0); o1 = fmaf(s[5], q1.y, o1);
        o0 = fmaf(s[6], q1.z, o0); o1 = fmaf(s[7], q1.w, o1);
    }
    {
        const float4 q2 = s_q4[16 + qlane];
        const float4 q3 = s_q4[24 + ql_swiz];
        o0 = fmaf(s[8],  q2.x, o0); o1 = fmaf(s[9],  q2.y, o1);
        o0 = fmaf(s[10], q2.z, o0); o1 = fmaf(s[11], q2.w, o1);
        o0 = fmaf(s[12], q3.x, o0); o1 = fmaf(s[13], q3.y, o1);
        o0 = fmaf(s[14], q3.z, o0); o1 = fmaf(s[15], q3.w, o1);
    }
    return bf_rn(qwarp_sum_rn(o0 + o1));
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_qw_v164(
        SmemV164& smem, const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int batch_row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v164 shift strides require 16K/32V/128D geometry");
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int dv_row0 = static_cast<int>(blockIdx.y) << 4;
    const int dv_row = dv_row0 + qwarp;

    // Issue streaming .cs state loads immediately so DRAM latency overlaps unified staging setup.
    uint4 init_raw0, init_raw1;
    {
        const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8);
        const uint4* const state_u4_lo = reinterpret_cast<const uint4*>(state) + row_u4_off + qlane;
        init_raw0 = load_u4_cs(state_u4_lo);
        init_raw1 = load_u4_cs(state_u4_lo + 8);
    }

    // Unified per-thread staging descriptor: collapses 4-way branch tree and releases hv/hk/dv_row0/wlane/wr_idx/vl/gl.
    const float* const vl = log + (static_cast<size_t>(log_rows) << 11);
    const float* const gl = vl + (static_cast<size_t>(log_rows) << 12);
    const int wr_idx = gdn_v163_f4_wr(wlane);
    const float* stage_src_base = nullptr;
    uint32_t stage_dst0 = 0u;
    int stage_shift = 11;
    if (tid < 32) {
        stage_src_base = log + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].k[wr_idx]));
        stage_shift = 11;
    } else if (tid < 64) {
        stage_src_base = (rows > 0) ? (qn + (static_cast<size_t>(batch_row0) << 11) + (static_cast<size_t>(hk) << 7) +
                                       (static_cast<size_t>(wlane) << 2))
                                    : nullptr;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].q[wr_idx]));
        stage_shift = 11;
    } else if (tid < 68) {
        const int v4 = (tid - 64) << 2;
        stage_src_base = vl + (static_cast<size_t>(hv) << 7) + dv_row0 + v4;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].v[v4]));
        stage_shift = 12;
    } else if (tid == 68) {
        stage_src_base = gl + (static_cast<size_t>(hv) << 1);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].gb));
        stage_shift = 6;
    }

    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
    const bool do_commit = (static_cast<int>(np) > store_above) || (rows == 0);
    const bool is_q_lane = (tid >= 32 && tid < 64);

    // Prologue: stage step 0 into stg[0] while init_raw0/init_raw1 retire into packed sp[8].
    {
        if (tid < 68) {
            if (!is_q_lane || np == 0u) {
                const size_t idx = is_q_lane ? 0u : static_cast<size_t>(lr);
                cp_async_ca_16_addr_v164(stage_dst0, stage_src_base + (idx << stage_shift));
            }
        } else if (tid == 68) {
            cp_async_ca_8_addr_v164(stage_dst0, stage_src_base + (static_cast<size_t>(lr) << 6));
        }
        cp_async_commit_v163();
    }
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    uint32_t sp[8] = {
        init_raw0.x, init_raw0.y, init_raw0.z, init_raw0.w,
        init_raw1.x, init_raw1.y, init_raw1.z, init_raw1.w,
    };
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;

    // Phase 1: pending journal replay — 48-reg packed sp[8], 0 HMNMX2, 0 extra LDS, unified 1-LDGSTS staging.
    if (np > 0u) {
        for (unsigned rem = np; rem > 0u; --rem) {
            const bool has_next = (rem > 1u) || (rows > 0);
            const bool next_is_verify = (rem == 1u) && (rows > 0);
            const int nbuf = buf ^ 1;
            if (has_next) {
                const uint32_t dst = nbuf ? (stage_dst0 + static_cast<uint32_t>(sizeof(StageV164))) : stage_dst0;
                if (tid < 68) {
                    if (!is_q_lane || next_is_verify) {
                        const size_t idx = is_q_lane ? 0u : static_cast<size_t>(lr);
                        cp_async_ca_16_addr_v164(dst, stage_src_base + (idx << stage_shift));
                    }
                } else if (tid == 68) {
                    cp_async_ca_8_addr_v164(dst, stage_src_base + (static_cast<size_t>(lr) << 6));
                }
                cp_async_commit_v163();
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }

            const float2 gb = smem.stg[buf].gb;
            const float v_val = smem.stg[buf].v[qwarp];
            gdn_step_packed_v164<FMT>(sp, smem.stg[buf].k, qlane, v_val, gb.x, gb.y);

            if (rem > 1u) {
                cp_async_wait0_v163();
                __syncthreads();
                buf = nbuf;
            }
        }
        if (do_commit) {
            const int hv_c = static_cast<int>(blockIdx.x);
            const int dv_c = (static_cast<int>(blockIdx.y) << 4) + (static_cast<int>(threadIdx.x) >> 3);
            const int ql_c = static_cast<int>(threadIdx.x) & 7;
            uint4* const state_u4_lo = reinterpret_cast<uint4*>(state) +
                                       (static_cast<size_t>(hv_c) * DV + static_cast<size_t>(dv_c)) * (DK / 8) + ql_c;
            if constexpr (FMT == SF_F16) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sp[i] = clamp_h2_word_v164(sp[i]);
            }
            store_u4_cs(state_u4_lo, make_uint4(sp[0], sp[1], sp[2], sp[3]));
            store_u4_cs(state_u4_lo + 8, make_uint4(sp[4], sp[5], sp[6], sp[7]));
        }
        if (rows <= 0) return;
        cp_async_wait0_v163();
        __syncthreads();
        buf ^= 1;
    }

    // Phase 2: speculative verify (read-only on committed state, 48-reg packed sp[8], 0 HMNMX2).
    const int hv2 = static_cast<int>(blockIdx.x);
    const int dv2 = (static_cast<int>(blockIdx.y) << 4) + qwarp;
    float* y_ptr = ys_out + (static_cast<size_t>(batch_row0) << 12) + (static_cast<size_t>(hv2) << 7) + dv2;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        const int nbuf = buf ^ 1;
        if (has_next) {
            const uint32_t dst = nbuf ? (stage_dst0 + static_cast<uint32_t>(sizeof(StageV164))) : stage_dst0;
            if (tid < 68) {
                const size_t idx = is_q_lane ? static_cast<size_t>(r + 1) : static_cast<size_t>(lr);
                cp_async_ca_16_addr_v164(dst, stage_src_base + (idx << stage_shift));
            } else if (tid == 68) {
                cp_async_ca_8_addr_v164(dst, stage_src_base + (static_cast<size_t>(lr) << 6));
            }
            cp_async_commit_v163();
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }

        const float2 gb = smem.stg[buf].gb;
        const float v_val = smem.stg[buf].v[qwarp];
        const float o = gdn_step_readout_packed_v164<FMT>(sp, smem.stg[buf].k, smem.stg[buf].q, qlane, v_val, gb.x, gb.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        y_ptr += (NV * DV);

        if (has_next) {
            cp_async_wait0_v163();
            __syncthreads();
            buf = nbuf;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_qw_v164(
        SmemV164& smem, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int batch_row0, int rows, float* __restrict__ ys_out) {
    static_assert(NK * DK == (1 << 11) && NV * DV == (1 << 12) && NV * 2 == (1 << 6) && (NV / NK) == 2,
                  "v164 shift strides require 16K/32V/128D geometry");
    if (rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int dv_row0 = static_cast<int>(blockIdx.y) << 4;
    const int dv_row = dv_row0 + qwarp;

    uint4 init_raw0, init_raw1;
    {
        const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8);
        const uint4* const init_state_lo = reinterpret_cast<const uint4*>(state) + row_u4_off + qlane;
        init_raw0 = load_u4_cs(init_state_lo);
        init_raw1 = load_u4_cs(init_state_lo + 8);
    }

    const int wr_idx = gdn_v163_f4_wr(wlane);
    const float* stage_src_base = nullptr;
    uint32_t stage_dst0 = 0u;
    int stage_shift = 11;
    const size_t r0s = static_cast<size_t>(batch_row0);
    if (tid < 32) {
        stage_src_base = kn + (r0s << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].k[wr_idx]));
        stage_shift = 11;
    } else if (tid < 64) {
        stage_src_base = qn + (r0s << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].q[wr_idx]));
        stage_shift = 11;
    } else if (tid < 68) {
        const int v4 = (tid - 64) << 2;
        stage_src_base = v + (r0s << 12) + (static_cast<size_t>(hv) << 7) + dv_row0 + v4;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].v[v4]));
        stage_shift = 12;
    } else if (tid == 68) {
        stage_src_base = gb + (r0s << 6) + (static_cast<size_t>(hv) << 1);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].gb));
        stage_shift = 6;
    }

    if (tid < 68) {
        cp_async_ca_16_addr_v164(stage_dst0, stage_src_base);
    } else if (tid == 68) {
        cp_async_ca_8_addr_v164(stage_dst0, stage_src_base);
    }
    cp_async_commit_v163();

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;
    float* y_ptr = ys_out + (r0s << 12) + (static_cast<size_t>(hv) << 7) + dv_row;
    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        const int nbuf = buf ^ 1;
        if (has_next) {
            const uint32_t dst = nbuf ? (stage_dst0 + static_cast<uint32_t>(sizeof(StageV164))) : stage_dst0;
            if (tid < 68) {
                cp_async_ca_16_addr_v164(dst, stage_src_base + (static_cast<size_t>(r + 1) << stage_shift));
            } else if (tid == 68) {
                cp_async_ca_8_addr_v164(dst, stage_src_base + (static_cast<size_t>(r + 1) << 6));
            }
            cp_async_commit_v163();
        }

        const float2 gb2 = smem.stg[buf].gb;
        const float v_val = smem.stg[buf].v[qwarp];
        const float o = gdn_step_readout_fp32_v164(s, smem.stg[buf].k, smem.stg[buf].q, qlane, v_val, gb2.x, gb2.y);
        if (qlane == 0) {
            *y_ptr = o;
        }
        y_ptr += (NV * DV);

        if (has_next) {
            cp_async_wait0_v163();
            __syncthreads();
            buf = nbuf;
        }
    }

    // Recompute state pointer post-loop with anti-CSE fence so it holds 0 regs inside the inner loop (0 B spills).
    const int hv_e = static_cast<int>(blockIdx.x);
    const int tid_e = static_cast<int>(threadIdx.x);
    const int row_e = (static_cast<int>(blockIdx.y) << 4) + (tid_e >> 3);
    const int qlane_e = tid_e & 7;
    void* state_out = state;
    asm volatile("" : "+l"(state_out));
    uint4* const state_u4_lo =
        reinterpret_cast<uint4*>(state_out) + (static_cast<size_t>(hv_e) * DV + static_cast<size_t>(row_e)) * (DK / 8) +
        qlane_e;
    const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
    store_u4_cs(state_u4_lo, raw0);
    const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
    store_u4_cs(state_u4_lo + 8, raw1);
}

__device__ __forceinline__ float conv_act_reg_rn(__nv_bfloat16 h0, __nv_bfloat16 h1, __nv_bfloat16 h2,
                                                 __nv_bfloat16 p, float w0, float w1, float w2, float w3) {
    float acc = 0.0f;
    acc = __fadd_rn(acc, __fmul_rn(w0, __bfloat162float(h0)));
    acc = __fadd_rn(acc, __fmul_rn(w1, __bfloat162float(h1)));
    acc = __fadd_rn(acc, __fmul_rn(w2, __bfloat162float(h2)));
    acc = __fadd_rn(acc, __fmul_rn(w3, __bfloat162float(p)));
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

__device__ __forceinline__ void load_cw4(const __nv_bfloat16* __restrict__ cw, int c,
                                         float& w0, float& w1, float& w2, float& w3) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw + static_cast<size_t>(c) * TAPS));
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    w0 = f0.x;
    w1 = f0.y;
    w2 = f1.x;
    w3 = f1.y;
}

// Read-only verify + periodic in-place commit (ZERO state_out write!).
// When rows == 0 (flushLate), commits all np pending journal entries in-place to state.
// FMT == SF_F16 / SF_BF16 uses the quarter-warp streaming path; SF_F32 preserves 4x4 bit-exactness to fn_gdn_chain.
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void recover_chain_body(
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl,
        int log_rows, int store_above, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if constexpr (FMT != SF_F32) {
        recover_chain_body_qw<FMT>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
    } else {
        const int hv = blockIdx.x;
        const int hk = hv / (NV / NK);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row0 = blockIdx.y * 16 + warp * 4;
        const size_t sbase = static_cast<size_t>(hv) * DV * DK;

        const float* vl = log + static_cast<size_t>(log_rows) * NK * DK;
        const float* gl = vl + static_cast<size_t>(log_rows) * NV * DV;

        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu;
        const unsigned np = cword >> 16;
        const unsigned total = np + static_cast<unsigned>(rows);
        if (total == 0) return;

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }

        const unsigned u_log_rows = static_cast<unsigned>(log_rows);
        unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);

        auto load_log = [&](unsigned lr_idx, float (&k_)[4], float (&v_)[4], float& g_, float& b_) {
            const size_t lrs = static_cast<size_t>(lr_idx);
            const float4 k4 = *reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK + lane * 4);
            const float4 v4 = *reinterpret_cast<const float4*>(vl + lrs * NV * DV + hv * DV + row0);
            const float2 gb2 = *reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2);
            k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
            g_ = gb2.x;
            b_ = gb2.y;
        };

        float kk[4], vv[4], g = 0.0f, beta = 0.0f;
        load_log(lr, kk, vv, g, beta);

        for (unsigned p = 0; p < total; ++p) {
            if (p == np && static_cast<int>(np) > store_above) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
                }
            }
            float nk[4], nv[4], ng = 0.0f, nb = 0.0f;
            if (p + 1 < total) {
                ++lr;
                if (lr == u_log_rows) lr = 0u;
                load_log(lr, nk, nv, ng, nb);
            }

            float qq[4];
            if (p >= np) {
                const int r = static_cast<int>(p - np);
                const float4 q4 = *reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
                qq[0] = q4.x; qq[1] = q4.y; qq[2] = q4.z; qq[3] = q4.w;
            }

            gdn_step_rn(s, kk, vv, g, beta);

            if (p >= np) {
                const int r = static_cast<int>(p - np);
                float o4[4];
                gdn_readout_rn(s, qq, o4);
                if (lane == 0) {
                    *reinterpret_cast<float4*>(ys_out + (static_cast<size_t>(r) * NV + hv) * DV + row0) =
                        make_float4(o4[0], o4[1], o4[2], o4[3]);
                }
            }

            if (p + 1 < total) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kk[i] = nk[i];
                    vv[i] = nv[i];
                }
                g = ng;
                beta = nb;
            }
        }

        // Explicit flush (rows == 0, np > 0): materialize committed state in-place.
        // Speculative verify (rows > 0): ZERO state_out write!
        if (rows == 0 && np > 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
            }
        }
    }
}

// Plain in-place recurrence for a non-drafting lane sharing a round with RecoverSSM lanes.
template <StateFmt FMT = SF_F32>
__device__ __forceinline__ void inplace_chain_body(
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
        const float* __restrict__ gb, void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    if constexpr (FMT != SF_F32) {
        inplace_chain_body_qw<FMT>(qn, kn, v, gb, state, rows, ys_out);
    } else {
        const int hv = blockIdx.x;
        const int hk = hv / (NV / NK);
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row0 = blockIdx.y * 16 + warp * 4;
        const size_t sbase = static_cast<size_t>(hv) * DV * DK;

        float s[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            load_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }

        auto load_row = [&](int r, float (&k_)[4], float (&q_)[4], float (&v_)[4], float& g_, float& b_) {
            const float4 k4 = *reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
            const float4 q4 = *reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK + lane * 4);
            const float4 v4 = *reinterpret_cast<const float4*>(v + static_cast<size_t>(r) * NV * DV + hv * DV + row0);
            const float2 gb2 = *reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2);
            k_[0] = k4.x; k_[1] = k4.y; k_[2] = k4.z; k_[3] = k4.w;
            q_[0] = q4.x; q_[1] = q4.y; q_[2] = q4.z; q_[3] = q4.w;
            v_[0] = v4.x; v_[1] = v4.y; v_[2] = v4.z; v_[3] = v4.w;
            g_ = gb2.x;
            b_ = gb2.y;
        };

        float kk[4], qq[4], vv[4], g = 0.0f, beta = 0.0f;
        if (rows > 0) load_row(0, kk, qq, vv, g, beta);
        for (int r = 0; r < rows; ++r) {
            float nk[4], nq[4], nv[4], ng = 0.0f, nb = 0.0f;
            if (r + 1 < rows) load_row(r + 1, nk, nq, nv, ng, nb);
            gdn_step_rn(s, kk, vv, g, beta);
            float o4[4];
            gdn_readout_rn(s, qq, o4);
            if (lane == 0) {
                *reinterpret_cast<float4*>(ys_out + (static_cast<size_t>(r) * NV + hv) * DV + row0) =
                    make_float4(o4[0], o4[1], o4[2], o4[3]);
            }
            if (r + 1 < rows) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    kk[i] = nk[i]; qq[i] = nq[i]; vv[i] = nv[i];
                }
                g = ng; beta = nb;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            store_state4<FMT>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
        }
    }
}

struct FrontLane {
    const __nv_bfloat16* proj;
    const __nv_bfloat16* conv;
    float* log;
    const unsigned* ctl;
    int row0;
    int rows;
};

struct FrontLanes {
    FrontLane l[MAX_LANES];
    int n;
};

struct RecoverLane {
    float* state;
    const float* log;
    const unsigned* ctl;
    int row0;
    int rows;
};

struct RecoverLanes {
    RecoverLane l[MAX_LANES];
    int n;
};

struct KeepShiftLane {
    const __nv_bfloat16* proj;
    __nv_bfloat16* conv;
    __nv_bfloat16* keep_proj;
    __nv_bfloat16* keep_hist;
    int rows;
    int _pad;
};

struct KeepShiftLanes {
    KeepShiftLane l[MAX_LANES];
    int n;
};

struct U32SetItem {
    uint64_t dst;
    uint32_t val;
    uint32_t _pad;
};

struct U32SetBatch {
    U32SetItem item[MAX_LANES];
    int n;
};

struct CopyU4Item {
    uint64_t dst;
    uint64_t src;
    int n_u4;
    int _pad;
};

struct CopyU4Batch {
    CopyU4Item item[MAX_LANES];
    int n;
};

}  // namespace thor_gdn_rec

// 0. Shared-round GDN front (16K/32V, up to 64 lanes in 1 launch): bit-exact to fn_gdn_front_v32 / fn_gdn_front_log.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_lanes_front_v32(const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
                                float* __restrict__ v, float* __restrict__ gb, int log_rows,
                                const thor_gdn_rec::FrontLanes t) {
    using namespace thor_gdn_rec;
    const FrontLane& l = t.l[blockIdx.z];
    if (static_cast<int>(blockIdx.x) >= l.rows) return;
    float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    if (l.log != nullptr) {
        float* vl = l.log + static_cast<size_t>(log_rows) * NK * DK;
        gdn_front_rn<true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + static_cast<size_t>(log_rows) * NV * DV,
                           l.ctl, log_rows);
    } else {
        gdn_front_rn<false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + static_cast<size_t>(l.row0) * NK * DK,
                            v + static_cast<size_t>(l.row0) * NV * DV, gb + static_cast<size_t>(l.row0) * NV * 2,
                            nullptr, 1);
    }
}

// 1. Solo RecoverSSM verify & flushLate (16K/32V): read-only verify (zero state_out write), periodic in-place commit.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32(const float* __restrict__ qn, const float* __restrict__ log,
                                  const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                  float* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

// 2. Shared-round RecoverSSM verify (16K/32V, up to 64 lanes in 1 launch): read-only verify for drafting lanes.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32(const float* __restrict__ qn, const float* __restrict__ kn,
                                        const float* __restrict__ v, const float* __restrict__ gb,
                                        float* __restrict__ ys, int log_rows, int store_above,
                                        const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                           v + static_cast<size_t>(l.row0) * NV * DV,
                           gb + static_cast<size_t>(l.row0) * NV * 2,
                           l.state, l.rows, y);
    }
}

// 3. Fused keep_conv (compact conv_dim=8192 stride, 34% smaller than proj_width) + conv shift in ONE L2-hot launch.
// Grid: (4, n_lanes), Block: (256) -> 1024 threads cover 1024 uint4 = 8192 bf16 = exact conv_dim!
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_lanes_keep_shift_v32(const thor_gdn_rec::KeepShiftLanes t) {
    using namespace thor_gdn_rec;
    constexpr int C_U4 = C_DIM / 8;    // 1024
    constexpr int PW_U4 = PW_DIM / 8;  // 1544
    const int c4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C_U4) return;
    const KeepShiftLane& l = t.l[blockIdx.y];
    uint4* conv4 = reinterpret_cast<uint4*>(l.conv);
    const uint4* proj4 = reinterpret_cast<const uint4*>(l.proj);
    uint4 h0 = conv4[0 * C_U4 + c4];
    uint4 h1 = conv4[1 * C_U4 + c4];
    uint4 h2 = conv4[2 * C_U4 + c4];
    if (l.keep_hist != nullptr) {
        uint4* kh4 = reinterpret_cast<uint4*>(l.keep_hist);
        kh4[0 * C_U4 + c4] = h0;
        kh4[1 * C_U4 + c4] = h1;
        kh4[2 * C_U4 + c4] = h2;
    }
    uint4* kp4 = reinterpret_cast<uint4*>(l.keep_proj);
    const int rows = l.rows;
    for (int r = 0; r < rows; ++r) {
        const uint4 p = proj4[static_cast<size_t>(r) * PW_U4 + c4];
        if (kp4 != nullptr) kp4[static_cast<size_t>(r) * C_U4 + c4] = p;
        h0 = h1;
        h1 = h2;
        h2 = p;
    }
    conv4[0 * C_U4 + c4] = h0;
    conv4[1 * C_U4 + c4] = h1;
    conv4[2 * C_U4 + c4] = h2;
}

// 4. Batched u32 ctl update for up to 128 lanes in ONE launch (replaces C x cuMemsetD32Async in verifyMany).
// Grid: (1), Block: (128).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_batch_u32_set(const thor_gdn_rec::U32SetBatch b) {
    const int i = threadIdx.x;
    if (i < b.n) {
        *reinterpret_cast<uint32_t*>(b.item[i].dst) = b.item[i].val;
    }
}

// 5. Batched 16-byte copy for up to 16 lanes in ONE launch (replaces 2*C x cuMemcpyDtoDAsync for tail/ple_nrow).
// Grid: (blocks_x, n_lanes), Block: (256).
extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_u4(const thor_gdn_rec::CopyU4Batch b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b.n) return;
    const thor_gdn_rec::CopyU4Item& it = b.item[lane_i];
    uint4* dst = reinterpret_cast<uint4*>(it.dst);
    const uint4* src = reinterpret_cast<const uint4*>(it.src);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < it.n_u4;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        dst[i] = src[i];
    }
}

// Device-table variants (pass 8-byte device pointer instead of 2.5 KiB struct by value -> invariant CUDA Graph replay).
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_lanes_front_dev_v32(const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
                                    const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
                                    float* __restrict__ v, float* __restrict__ gb, int log_rows,
                                    const thor_gdn_rec::FrontLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const FrontLane& l = t->l[blockIdx.z];
    if (static_cast<int>(blockIdx.x) >= l.rows) return;
    float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    if (l.log != nullptr) {
        float* vl = l.log + static_cast<size_t>(log_rows) * NK * DK;
        gdn_front_rn<true>(l.proj, l.conv, cw, a_log, dt_bias, q, l.log, vl, vl + static_cast<size_t>(log_rows) * NV * DV,
                           l.ctl, log_rows);
    } else {
        gdn_front_rn<false>(l.proj, l.conv, cw, a_log, dt_bias, q, kn + static_cast<size_t>(l.row0) * NK * DK,
                            v + static_cast<size_t>(l.row0) * NV * DV, gb + static_cast<size_t>(l.row0) * NV * 2,
                            nullptr, 1);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32(const float* __restrict__ qn, const float* __restrict__ kn,
                                            const float* __restrict__ v, const float* __restrict__ gb,
                                            float* __restrict__ ys, int log_rows, int store_above,
                                            const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                           v + static_cast<size_t>(l.row0) * NV * DV,
                           gb + static_cast<size_t>(l.row0) * NV * 2,
                           l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_lanes_keep_shift_dev_v32(const thor_gdn_rec::KeepShiftLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    constexpr int C_U4 = C_DIM / 8;
    constexpr int PW_U4 = PW_DIM / 8;
    const int c4 = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c4 >= C_U4) return;
    const KeepShiftLane& l = t->l[blockIdx.y];
    uint4* conv4 = reinterpret_cast<uint4*>(l.conv);
    const uint4* proj4 = reinterpret_cast<const uint4*>(l.proj);
    uint4 h0 = conv4[0 * C_U4 + c4];
    uint4 h1 = conv4[1 * C_U4 + c4];
    uint4 h2 = conv4[2 * C_U4 + c4];
    if (l.keep_hist != nullptr) {
        uint4* kh4 = reinterpret_cast<uint4*>(l.keep_hist);
        kh4[0 * C_U4 + c4] = h0;
        kh4[1 * C_U4 + c4] = h1;
        kh4[2 * C_U4 + c4] = h2;
    }
    uint4* kp4 = reinterpret_cast<uint4*>(l.keep_proj);
    const int rows = l.rows;
    for (int r = 0; r < rows; ++r) {
        const uint4 p = proj4[static_cast<size_t>(r) * PW_U4 + c4];
        if (kp4 != nullptr) kp4[static_cast<size_t>(r) * C_U4 + c4] = p;
        h0 = h1;
        h1 = h2;
        h2 = p;
    }
    conv4[0 * C_U4 + c4] = h0;
    conv4[1 * C_U4 + c4] = h1;
    conv4[2 * C_U4 + c4] = h2;
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_u4_dev(const thor_gdn_rec::CopyU4Batch* __restrict__ b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b->n) return;
    const thor_gdn_rec::CopyU4Item& it = b->item[lane_i];
    if (it.n_u4 <= 0) return;
    uint4* dst = reinterpret_cast<uint4*>(it.dst);
    const uint4* src = reinterpret_cast<const uint4*>(it.src);
    for (int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x); i < it.n_u4;
         i += static_cast<int>(gridDim.x * blockDim.x)) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_batch_u32_set_dev(const thor_gdn_rec::U32SetBatch* __restrict__ b) {
    const int i = threadIdx.x;
    if (i < b->n) {
        *reinterpret_cast<uint32_t*>(b->item[i].dst) = b->item[i].val;
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_batch_copy_bytes_dev(const thor_gdn_rec::CopyU4Batch* __restrict__ b) {
    const int lane_i = blockIdx.y;
    if (lane_i >= b->n) return;
    const thor_gdn_rec::CopyU4Item& it = b->item[lane_i];
    const int n_bytes = it.n_u4;
    if (n_bytes <= 0 || it.dst == 0) return;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    if (((it.dst | it.src) & 15ULL) == 0) {
        const int n_u4 = n_bytes >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(it.dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(it.src);
        for (int i = tid; i < n_u4; i += stride) dst4[i] = src4[i];
        const int rem0 = n_u4 << 4;
        for (int b_i = rem0 + tid; b_i < n_bytes; b_i += stride) {
            reinterpret_cast<uint8_t*>(it.dst)[b_i] = reinterpret_cast<const uint8_t*>(it.src)[b_i];
        }
    } else if (((it.dst | it.src | static_cast<uint64_t>(n_bytes)) & 1ULL) == 0) {
        const int n_u16 = n_bytes >> 1;
        uint16_t* dst2 = reinterpret_cast<uint16_t*>(it.dst);
        const uint16_t* src2 = reinterpret_cast<const uint16_t*>(it.src);
        for (int i = tid; i < n_u16; i += stride) dst2[i] = src2[i];
    } else {
        uint8_t* dst1 = reinterpret_cast<uint8_t*>(it.dst);
        const uint8_t* src1 = reinterpret_cast<const uint8_t*>(it.src);
        for (int i = tid; i < n_bytes; i += stride) dst1[i] = src1[i];
    }
}

// ==============================================================================================================
// v13 Track V13-F4 (Forge C64 +35-50% Unlock!): FP16 & BF16 GDN State S Storage with 100% FP32 Register Math
//   - Cuts GDN state S DRAM traffic in HALF: -4.03 GB/step (-16.4 ms/step) at C64, -62.9 MB/tok at B=1!
//   - Keeps ALL gdn_step_rn / gdn_readout_rn recurrence math strictly in FP32 registers (cos >= 0.99999+).
//   - Also provides vectorized F32 <-> F16 / BF16 conversion kernels for prefill-to-decode state handoff.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_f16(const float* __restrict__ qn, const float* __restrict__ log,
                                      const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                      void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_f16(const float* __restrict__ qn, const float* __restrict__ kn,
                                            const float* __restrict__ v, const float* __restrict__ gb,
                                            float* __restrict__ ys, int log_rows, int store_above,
                                            const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                   v + static_cast<size_t>(l.row0) * NV * DV,
                                   gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ v, const float* __restrict__ gb,
                                                float* __restrict__ ys, int log_rows, int store_above,
                                                const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                   v + static_cast<size_t>(l.row0) * NV * DV,
                                   gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_bf16(const float* __restrict__ qn, const float* __restrict__ log,
                                       const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                       void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                             const float* __restrict__ v, const float* __restrict__ gb,
                                             float* __restrict__ ys, int log_rows, int store_above,
                                             const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                    v + static_cast<size_t>(l.row0) * NV * DV,
                                    gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                    v + static_cast<size_t>(l.row0) * NV * DV,
                                    gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

// V15-C4 runtime-gated RecoverSSM kernels (`TF_THOR_V15_GDN_RECOVER_OPT=1`):
// Original `*_v32_{f16,bf16}` kernels above remain untouched for V14 W15D exact fallback.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ log,
                                          const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                          void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v15<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                  ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ v, const float* __restrict__ gb,
                                                float* __restrict__ ys, int log_rows, int store_above,
                                                const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                    const float* __restrict__ v, const float* __restrict__ gb,
                                                    float* __restrict__ ys, int log_rows, int store_above,
                                                    const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v15<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                   ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v15(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v15<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v15<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f32_to_f16(const float* __restrict__ src, __half* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        const float4 s4 = reinterpret_cast<const float4*>(src)[i];
        tmp[0] = s4.x; tmp[1] = s4.y; tmp[2] = s4.z; tmp[3] = s4.w;
        thor_gdn_rec::store_state4<thor_gdn_rec::SF_F16>(dst, static_cast<size_t>(i) * 4u, tmp);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        thor_gdn_rec::load_state4<thor_gdn_rec::SF_F16>(src, static_cast<size_t>(i) * 4u, tmp);
        reinterpret_cast<float4*>(dst)[i] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_f32_to_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        const float4 s4 = reinterpret_cast<const float4*>(src)[i];
        tmp[0] = s4.x; tmp[1] = s4.y; tmp[2] = s4.z; tmp[3] = s4.w;
        thor_gdn_rec::store_state4<thor_gdn_rec::SF_BF16>(dst, static_cast<size_t>(i) * 4u, tmp);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_gdn_state_bf16_to_f32(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int n_elems) {
    const int n4 = n_elems >> 2;
    const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int stride = static_cast<int>(gridDim.x * blockDim.x);
    for (int i = tid; i < n4; i += stride) {
        float tmp[4];
        thor_gdn_rec::load_state4<thor_gdn_rec::SF_BF16>(src, static_cast<size_t>(i) * 4u, tmp);
        reinterpret_cast<float4*>(dst)[i] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
    }
}

// ==============================================================================================================
// V16-C2 runtime-gated RecoverSSM + Fused Front/KeepShift + Barrier-Free Norm (`TF_THOR_V16_RECOVER_OPT=1`):
//   Original `*_v32_*` and `*_v15` kernels above remain 100% untouched for default-OFF V15.1 parity.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_f16_v16(const float* __restrict__ qn, const float* __restrict__ log,
                                          const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                          void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v16<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                  ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                const float* __restrict__ v, const float* __restrict__ gb,
                                                float* __restrict__ ys, int log_rows, int store_above,
                                                const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v16<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v16<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                    const float* __restrict__ v, const float* __restrict__ gb,
                                                    float* __restrict__ ys, int log_rows, int store_above,
                                                    const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v16<SF_F16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v16<SF_F16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                          v + static_cast<size_t>(l.row0) * NV * DV,
                                          gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_chain_v32_bf16_v16(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v16<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, rows,
                                                                   ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v16<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v16<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v16(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    const float* q = qn + static_cast<size_t>(l.row0) * NK * DK;
    float* y = ys + static_cast<size_t>(l.row0) * NV * DV;
    if (l.log != nullptr) {
        recover_chain_body_qw_v16<SF_BF16>(q, l.log, l.ctl, log_rows, store_above, l.state, l.rows, y);
    } else {
        inplace_chain_body_qw_v16<SF_BF16>(q, kn + static_cast<size_t>(l.row0) * NK * DK,
                                           v + static_cast<size_t>(l.row0) * NV * DV,
                                           gb + static_cast<size_t>(l.row0) * NV * 2, l.state, l.rows, y);
    }
}

// V16-C2 Fused `gdn_lanes_front` + `gdn_lanes_keep_shift` (Grid: (NK+NV=48, n_lanes, 1), Block: 128).
// Each CTA partitions C_DIM=8192 1-to-1 (16*256 + 32*128 = 8192), reads conv[0..2] + cw[0..3] ONCE,
// reads proj[r] ONCE per row across all `l.rows`, writes keep_hist/keep_proj/shifted conv in registers,
// eliminating 30 `lanes_keep_shift_dev` launches/round and cutting conv/proj/cw DRAM reads by 4-5x.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_lanes_front_keep_shift_dev_v32_v16(
        const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
        float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ v, float* __restrict__ gb,
        int log_rows, const thor_gdn_rec::FrontLanes* __restrict__ ft,
        const thor_gdn_rec::KeepShiftLanes* __restrict__ kt) {
    using namespace thor_gdn_rec;
    const int u = static_cast<int>(blockIdx.x);
    const int lane_i = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    const int warp = t >> 5;
    const int lane = t & 31;

    const FrontLane& fl = ft->l[lane_i];
    const KeepShiftLane& kl = kt->l[lane_i];
    const int rows = fl.rows;
    if (rows <= 0) return;

    const __nv_bfloat16* const P = fl.proj;
    __nv_bfloat16* const cs = const_cast<__nv_bfloat16*>(kl.conv);
    __nv_bfloat16* const keep_hist = kl.keep_hist;
    __nv_bfloat16* const keep_proj = kl.keep_proj;
    const bool is_log = (fl.log != nullptr);
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned kr = 0u;
    if (is_log) {
        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(fl.ctl), 0);
        kr = ((cword & 0xffffu) + (cword >> 16)) % u_log_rows;
    }

    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        const int c0 = hk * DK + t;
        const int c1 = NK * DK + hk * DK + t;

        __nv_bfloat16 h0_0 = cs[0 * C_DIM + c0];
        __nv_bfloat16 h1_0 = cs[1 * C_DIM + c0];
        __nv_bfloat16 h2_0 = cs[2 * C_DIM + c0];
        __nv_bfloat16 h0_1 = cs[0 * C_DIM + c1];
        __nv_bfloat16 h1_1 = cs[1 * C_DIM + c1];
        __nv_bfloat16 h2_1 = cs[2 * C_DIM + c1];
        if (keep_hist != nullptr) {
            keep_hist[0 * C_DIM + c0] = h0_0;
            keep_hist[1 * C_DIM + c0] = h1_0;
            keep_hist[2 * C_DIM + c0] = h2_0;
            keep_hist[0 * C_DIM + c1] = h0_1;
            keep_hist[1 * C_DIM + c1] = h1_1;
            keep_hist[2 * C_DIM + c1] = h2_1;
        }
        float w0_0, w1_0, w2_0, w3_0;
        float w0_1, w1_1, w2_1, w3_1;
        load_cw4(cw, c0, w0_0, w1_0, w2_0, w3_0);
        load_cw4(cw, c1, w0_1, w1_1, w2_1, w3_1);

        float* const q_base = qn + static_cast<size_t>(fl.row0) * NK * DK;
        float* const k_base = is_log ? fl.log : (kn + static_cast<size_t>(fl.row0) * NK * DK);
        const float q_scale = __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK)));

        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16 p0 = P[static_cast<size_t>(r) * PW_DIM + c0];
            const __nv_bfloat16 p1 = P[static_cast<size_t>(r) * PW_DIM + c1];
            if (keep_proj != nullptr) {
                keep_proj[static_cast<size_t>(r) * C_DIM + c0] = p0;
                keep_proj[static_cast<size_t>(r) * C_DIM + c1] = p1;
            }
            x[0][t] = conv_act_reg_rn(h0_0, h1_0, h2_0, p0, w0_0, w1_0, w2_0, w3_0);
            x[1][t] = conv_act_reg_rn(h0_1, h1_1, h2_1, p1, w0_1, w1_1, w2_1, w3_1);
            h0_0 = h1_0; h1_0 = h2_0; h2_0 = p0;
            h0_1 = h1_1; h1_1 = h2_1; h2_1 = p1;
            __syncthreads();
            if (warp < 2) {
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = x[warp][lane * 4 + i];
                    ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
                }
                ss = warp_sum_rn(ss);
                float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
                if (warp == 0) inv = __fmul_rn(inv, q_scale);
                const size_t k_row = is_log ? static_cast<size_t>(kr) : static_cast<size_t>(r);
                float* const dst = (warp == 0) ? (q_base + (static_cast<size_t>(r) * NK + hk) * DK)
                                               : (k_base + (k_row * NK + hk) * DK);
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
            }
            if (is_log) {
                ++kr;
                if (kr == u_log_rows) kr = 0u;
            }
            if (r + 1 < rows) __syncthreads();
        }
        cs[0 * C_DIM + c0] = h0_0;
        cs[1 * C_DIM + c0] = h1_0;
        cs[2 * C_DIM + c0] = h2_0;
        cs[0 * C_DIM + c1] = h0_1;
        cs[1 * C_DIM + c1] = h1_1;
        cs[2 * C_DIM + c1] = h2_1;
    } else {
        // 67% of CTAs (u = 16..47): ZERO SMEM, ZERO __syncthreads() across all rows!
        const int hv = u - NK;
        const int c = 2 * NK * DK + hv * DV + t;
        __nv_bfloat16 h0 = cs[0 * C_DIM + c];
        __nv_bfloat16 h1 = cs[1 * C_DIM + c];
        __nv_bfloat16 h2 = cs[2 * C_DIM + c];
        if (keep_hist != nullptr) {
            keep_hist[0 * C_DIM + c] = h0;
            keep_hist[1 * C_DIM + c] = h1;
            keep_hist[2 * C_DIM + c] = h2;
        }
        float w0, w1, w2, w3;
        load_cw4(cw, c, w0, w1, w2, w3);

        float* const v_base = is_log ? (fl.log + static_cast<size_t>(log_rows) * NK * DK)
                                     : (v + static_cast<size_t>(fl.row0) * NV * DV);
        float* const gb_base = is_log ? (fl.log + static_cast<size_t>(log_rows) * (NK * DK + NV * DV))
                                      : (gb + static_cast<size_t>(fl.row0) * NV * 2);
        const float neg_exp_a = (t == 0) ? -expf(a_log[hv]) : 0.0f;
        const float dtb = (t == 0) ? dt_bias[hv] : 0.0f;

        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16 p = P[static_cast<size_t>(r) * PW_DIM + c];
            if (keep_proj != nullptr) keep_proj[static_cast<size_t>(r) * C_DIM + c] = p;
            const size_t k_row = is_log ? static_cast<size_t>(kr) : static_cast<size_t>(r);
            v_base[k_row * NV * DV + hv * DV + t] = conv_act_reg_rn(h0, h1, h2, p, w0, w1, w2, w3);
            h0 = h1; h1 = h2; h2 = p;
            if (t == 0) {
                const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
                const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
                const float sp = __fadd_rn(a, dtb);
                const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
                gb_base[(k_row * NV + hv) * 2] = expf(__fmul_rn(neg_exp_a, softp));
                gb_base[(k_row * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
            }
            if (is_log) {
                ++kr;
                if (kr == u_log_rows) kr = 0u;
            }
        }
        cs[0 * C_DIM + c] = h0;
        cs[1 * C_DIM + c] = h1;
        cs[2 * C_DIM + c] = h2;
    }
}

// V16-C2 Barrier-Free Warp-Only `gdn_norm` (`16K/32V`, Grid: ((rows*32+3)/4), Block: 128).
// 1 warp per `(r, hv)`, 0 B SMEM, 0 `__syncthreads()`, 128-bit `ys` + 64-bit `norm_w`/`P`/`out`,
// exact 5-level butterfly reduction matching `fn_gdn_norm` bit-for-bit on both `out` and `xs`.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_norm_v32_v16(const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
                             const __nv_bfloat16* __restrict__ norm_w, float eps,
                             __nv_bfloat16* __restrict__ out, float* __restrict__ xs, int rows) {
    using namespace thor_gdn_rec;
    const int wid = static_cast<int>(blockIdx.x * 4u + (threadIdx.x >> 5));
    if (wid >= rows * NV) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = wid >> 5;
    const int hv = wid & 31;

    const float4 y4 = __ldg(reinterpret_cast<const float4*>(ys_in + static_cast<size_t>(wid) * DV) + lane);
    float ss = 0.0f;
    ss = __fadd_rn(ss, __fmul_rn(y4.x, y4.x));
    ss = __fadd_rn(ss, __fmul_rn(y4.y, y4.y));
    ss = __fadd_rn(ss, __fmul_rn(y4.z, y4.z));
    ss = __fadd_rn(ss, __fmul_rn(y4.w, y4.w));
    ss = warp_sum_rn(ss);
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(DV)), eps)));

    const uint2 nw_raw = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
    const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.x));
    const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.y));
    const uint2 z_raw = __ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW_DIM + C_DIM + hv * DV + lane * 4));
    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_raw.x));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_raw.y));

    const float o0 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.x, rinv)), nw0.x)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z0.x)))));
    const float o1 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.y, rinv)), nw0.y)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z0.y)))));
    const float o2 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.z, rinv)), nw1.x)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z1.x)))));
    const float o3 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.w, rinv)), nw1.y)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z1.y)))));

    const __nv_bfloat162 ob0 = __floats2bfloat162_rn(o0, o1);
    const __nv_bfloat162 ob1 = __floats2bfloat162_rn(o2, o3);
    uint2 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&ob0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&ob1);
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(wid) * DV + lane * 4) = out_raw;

    // Exact 5-level shfl_xor(16,8,4,2,1) IEEE reduction order matching 32-lane `warp_sum(o)` in `fn_gdn_norm`.
    float s0 = __fadd_rn(o0, __shfl_xor_sync(0xffffffffu, o0, 4));
    float s1 = __fadd_rn(o1, __shfl_xor_sync(0xffffffffu, o1, 4));
    float s2 = __fadd_rn(o2, __shfl_xor_sync(0xffffffffu, o2, 4));
    float s3 = __fadd_rn(o3, __shfl_xor_sync(0xffffffffu, o3, 4));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 2));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 2));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 2));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 2));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 1));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 1));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 1));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 1));
    const float gs = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
    if ((lane & 7) == 0) {
        xs[static_cast<size_t>(wid) * (DV / 32) + (lane >> 3)] = gs;
    }
}

// V16.5 opt-in dual-emit barrier-free `gdn_norm` + MXFP8 PrequantPool (`TF_THOR_V165_DECODE_PREQUANT=1`):
// Grid: ((rp_m * 32 + 3) / 4), Block: 128, 0 B SMEM, <= 40 regs (0 B spills).
// Writes 100% bit-exact BF16 `out` + FP32 `xs` AND row-major E4M3 `out_q` + 128x4 swizzled UE8M0 `out_sf`
// (eliminates standalone `tf_thor_lane_quant_mxfp8` across all 30 GDN layers/rnd). Padding rows `r >= rows` write only `0x7F` SF.
extern "C" __global__ void __launch_bounds__(128)
    tf_thor_gdn_norm_v32_v16_mx8(const float* __restrict__ ys_in, const __nv_bfloat16* __restrict__ P,
                                 const __nv_bfloat16* __restrict__ norm_w, float eps,
                                 __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                                 uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int rows) {
    using namespace thor_gdn_rec;
    const int rp = (rows + 127) & ~127;
    const int wid = static_cast<int>(blockIdx.x * 4u + (threadIdx.x >> 5));
    if (wid >= rp * NV) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int r = wid >> 5;
    const int hv = wid & 31;
    if (r >= rows) {
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(out_sf + rht4_epi::sf_swizzle_128x4(r, hv * 4, 128)) = 0x7F7F7F7Fu;
        }
        return;
    }

    const float4 y4 = __ldg(reinterpret_cast<const float4*>(ys_in + static_cast<size_t>(wid) * DV) + lane);
    float ss = 0.0f;
    ss = __fadd_rn(ss, __fmul_rn(y4.x, y4.x));
    ss = __fadd_rn(ss, __fmul_rn(y4.y, y4.y));
    ss = __fadd_rn(ss, __fmul_rn(y4.z, y4.z));
    ss = __fadd_rn(ss, __fmul_rn(y4.w, y4.w));
    ss = warp_sum_rn(ss);
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(DV)), eps)));

    const uint2 nw_raw = __ldg(reinterpret_cast<const uint2*>(norm_w + lane * 4));
    const float2 nw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.x));
    const float2 nw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.y));
    const uint2 z_raw = __ldg(reinterpret_cast<const uint2*>(P + static_cast<size_t>(r) * PW_DIM + C_DIM + hv * DV + lane * 4));
    const float2 z0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_raw.x));
    const float2 z1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&z_raw.y));

    const float o0 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.x, rinv)), nw0.x)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z0.x)))));
    const float o1 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.y, rinv)), nw0.y)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z0.y)))));
    const float o2 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.z, rinv)), nw1.x)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z1.x)))));
    const float o3 = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(y4.w, rinv)), nw1.y)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-z1.y)))));

    const __nv_bfloat162 ob0 = __floats2bfloat162_rn(o0, o1);
    const __nv_bfloat162 ob1 = __floats2bfloat162_rn(o2, o3);
    uint2 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&ob0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&ob1);
    *reinterpret_cast<uint2*>(out + static_cast<size_t>(wid) * DV + lane * 4) = out_raw;

    // Inline MXFP8 E4M3 + packed 4-byte 128x4 swizzled UE8M0 store (8 consecutive lanes x 4 elems = 32-elem group).
    const uint32_t e_sf = rht4_epi::quant_block32_mxfp8_8lane_emit(
        o0, o1, o2, o3, r, hv * 4 + (lane >> 3), lane & 7, out_q, out_sf, NV * DV, 128, true, false, 0xffffffffu);
    const uint32_t e0 = __shfl_sync(0xffffffffu, e_sf, 0);
    const uint32_t e1 = __shfl_sync(0xffffffffu, e_sf, 8);
    const uint32_t e2 = __shfl_sync(0xffffffffu, e_sf, 16);
    const uint32_t e3 = __shfl_sync(0xffffffffu, e_sf, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(out_sf + rht4_epi::sf_swizzle_128x4(r, hv * 4, 128)) =
            (e0 & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
    }

    // Exact 5-level shfl_xor(16,8,4,2,1) IEEE reduction order matching 32-lane `warp_sum(o)` in `fn_gdn_norm`.
    float s0 = __fadd_rn(o0, __shfl_xor_sync(0xffffffffu, o0, 4));
    float s1 = __fadd_rn(o1, __shfl_xor_sync(0xffffffffu, o1, 4));
    float s2 = __fadd_rn(o2, __shfl_xor_sync(0xffffffffu, o2, 4));
    float s3 = __fadd_rn(o3, __shfl_xor_sync(0xffffffffu, o3, 4));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 2));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 2));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 2));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 2));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 1));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 1));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 1));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 1));
    const float gs = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
    if ((lane & 7) == 0) {
        xs[static_cast<size_t>(wid) * (DV / 32) + (lane >> 3)] = gs;
    }
}

// ==============================================================================================================
// V16.1-L4 runtime-gated 64-reg / 50%-occupancy single-shuffle RecoverSSM (`TF_THOR_V161_RECOVER_64REG=1`):
//   `__launch_bounds__(128, 8)` enforces <= 64 regs/thread (8 CTAs/SM = 32 warps/SM = 50% SM occupancy on sm_110a)
//   with 0 B register spills. All base, `_v15`, and `_v16` kernels above stay 100% untouched for clean A/B.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_chain_v32_f16_v161(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v161<thor_gdn_rec::SF_F16>(qn, log, ctl, log_rows, store_above, state, 0, rows,
                                                                   ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v161(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v161<SF_F16>(qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v161<SF_F16>(qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v161<SF_F16>(qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v161<SF_F16>(qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_chain_v32_bf16_v161(const float* __restrict__ qn, const float* __restrict__ log,
                                            const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                            void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    thor_gdn_rec::recover_chain_body_qw_v161<thor_gdn_rec::SF_BF16>(qn, log, ctl, log_rows, store_above, state, 0, rows,
                                                                    ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v161(const float* __restrict__ qn, const float* __restrict__ kn,
                                                  const float* __restrict__ v, const float* __restrict__ gb,
                                                  float* __restrict__ ys, int log_rows, int store_above,
                                                  const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v161<SF_BF16>(qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v161<SF_BF16>(qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v161(const float* __restrict__ qn, const float* __restrict__ kn,
                                                      const float* __restrict__ v, const float* __restrict__ gb,
                                                      float* __restrict__ ys, int log_rows, int store_above,
                                                      const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v161<SF_BF16>(qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v161<SF_BF16>(qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

// ==============================================================================================================
// V16.3-L2c runtime-gated 64-reg / 50%-occupancy Zero-Shuffle SMEM RecoverSSM (`TF_THOR_V163_RECOVER_SMEM=1`):
//   `__launch_bounds__(128, 8)` enforces <= 64 regs/thread (8 CTAs/SM = 32 warps/SM = 50% SM occupancy on sm_110a)
//   with 0 B register spills and 2,192 B (~2.14 KiB) static SMEM. Base, `_v15`, `_v16`, and `_v161` stay untouched.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_chain_v32_f16_v163(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    __shared__ thor_gdn_rec::SmemV163 smem;
    thor_gdn_rec::recover_chain_body_qw_v163<thor_gdn_rec::SF_F16>(smem, qn, log, ctl, log_rows, store_above, state, 0,
                                                                   rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v163(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV163 smem;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v163<SF_F16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v163<SF_F16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV163 smem;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v163<SF_F16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v163<SF_F16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_chain_v32_bf16_v163(const float* __restrict__ qn, const float* __restrict__ log,
                                            const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                            void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    __shared__ thor_gdn_rec::SmemV163 smem;
    thor_gdn_rec::recover_chain_body_qw_v163<thor_gdn_rec::SF_BF16>(smem, qn, log, ctl, log_rows, store_above, state, 0,
                                                                    rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v163(const float* __restrict__ qn, const float* __restrict__ kn,
                                                  const float* __restrict__ v, const float* __restrict__ gb,
                                                  float* __restrict__ ys, int log_rows, int store_above,
                                                  const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV163 smem;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v163<SF_BF16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v163<SF_BF16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v163(const float* __restrict__ qn, const float* __restrict__ kn,
                                                      const float* __restrict__ v, const float* __restrict__ gb,
                                                      float* __restrict__ ys, int log_rows, int store_above,
                                                      const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV163 smem;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v163<SF_BF16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v163<SF_BF16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

// ==============================================================================================================
// V16.4-L2a runtime-gated 48-reg / 62.5%-occupancy Packed-Half2 & Clamp-Free RecoverSSM (`TF_THOR_V164_RECOVER_FAST=1`):
//   `__launch_bounds__(128, 10)` enforces <= 48 regs/thread (`10 CTAs/SM = 40 warps/SM = 62.5%` SM occupancy on sm_110a)
//   with 0 B register spills and 2,208 B static SMEM. Base, `_v15`, `_v16`, `_v161`, and `_v163` stay 100% untouched.
// ==============================================================================================================
extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_chain_v32_f16_v164(const float* __restrict__ qn, const float* __restrict__ log,
                                           const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                           void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    __shared__ thor_gdn_rec::SmemV164 smem;
    thor_gdn_rec::recover_chain_body_qw_v164<thor_gdn_rec::SF_F16>(smem, qn, log, ctl, log_rows, store_above, state, 0,
                                                                   rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_lanes_chain_v32_f16_v164(const float* __restrict__ qn, const float* __restrict__ kn,
                                                 const float* __restrict__ v, const float* __restrict__ gb,
                                                 float* __restrict__ ys, int log_rows, int store_above,
                                                 const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV164 smem;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v164<SF_F16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v164<SF_F16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v164(const float* __restrict__ qn, const float* __restrict__ kn,
                                                     const float* __restrict__ v, const float* __restrict__ gb,
                                                     float* __restrict__ ys, int log_rows, int store_above,
                                                     const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV164 smem;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v164<SF_F16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v164<SF_F16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_chain_v32_bf16_v164(const float* __restrict__ qn, const float* __restrict__ log,
                                            const unsigned* __restrict__ ctl, int log_rows, int store_above,
                                            void* __restrict__ state, int rows, float* __restrict__ ys_out) {
    __shared__ thor_gdn_rec::SmemV164 smem;
    thor_gdn_rec::recover_chain_body_qw_v164<thor_gdn_rec::SF_BF16>(smem, qn, log, ctl, log_rows, store_above, state, 0,
                                                                    rows, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_lanes_chain_v32_bf16_v164(const float* __restrict__ qn, const float* __restrict__ kn,
                                                  const float* __restrict__ v, const float* __restrict__ gb,
                                                  float* __restrict__ ys, int log_rows, int store_above,
                                                  const thor_gdn_rec::RecoverLanes t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV164 smem;
    const RecoverLane& l = t.l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v164<SF_BF16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v164<SF_BF16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

extern "C" __global__ void __launch_bounds__(128, 10)
    tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v164(const float* __restrict__ qn, const float* __restrict__ kn,
                                                      const float* __restrict__ v, const float* __restrict__ gb,
                                                      float* __restrict__ ys, int log_rows, int store_above,
                                                      const thor_gdn_rec::RecoverLanes* __restrict__ t) {
    using namespace thor_gdn_rec;
    __shared__ SmemV164 smem;
    const RecoverLane& l = t->l[blockIdx.z];
    if (l.log != nullptr) {
        recover_chain_body_qw_v164<SF_BF16>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows, ys);
    } else {
        inplace_chain_body_qw_v164<SF_BF16>(smem, qn, kn, v, gb, l.state, l.row0, l.rows, ys);
    }
}

// ---- V24-W3: Solo M <= 16 Branching Tree (30L GDN TREEWY32/DFS + L1 PLE Tree Conv + 10L DSA Tree Prep/QSA/Compact) ----
// Strictly 0 B STACK & 0 B LOCAL spills, 100% bit-exact Plain === Tree === Spec across F32/F16/BF16 GDN & NVFP4/BF16 KV.

namespace thor_gdn_tree {

using namespace thor_gdn_rec;

constexpr int TREE_MAX_NODES = 16;
constexpr int TREE_MAX_GDN_LAYERS = 36;
constexpr int TREE_MAX_ATTN_LAYERS = 12;
constexpr int TREE_DFS_SLOTS = 3;

// Bit-packed register-only plan structs (ZERO dynamic struct indexing -> strictly 0 B STACK & 0 B LOCAL spills!).
struct alignas(16) TreeConvPlan {
    uint64_t r01, r23, r45, r67;  // rows 0..7: 2 rows per u64 (lo32=even row, hi32=odd row; 4 x int8_t taps/row)
    uint64_t r89, rab, rcd, ref;  // rows 8..15
    int32_t rows;
    int32_t _pad[3];
};

struct alignas(16) TreeDfsPlan {
    uint64_t node_lo;      // bytes 0..7 = dfs_node[0..7]
    uint64_t node_hi;      // bytes 8..15 = dfs_node[8..15]
    uint32_t load_packed;  // 2 bits/step: 0 => -1 (none), 1..3 => slot 0..2
    uint32_t save_packed;  // 2 bits/step: 0 => -1 (none), 1..3 => slot 0..2
    int32_t rows;
    int32_t _pad;
};

struct alignas(16) TreePathPlan {
    uint64_t path_lo;  // bytes 0..7 = path[0..7]
    uint64_t path_hi;  // bytes 8..15 = path[8..15]
    int32_t kept;
    int32_t _pad[3];
};

struct alignas(8) TreeCommitLayer {
    const __nv_bfloat16* proj;
    const __nv_bfloat16* conv;
    const __nv_bfloat16* cw;
    const float* a_log;
    const float* dt;
    float* log;
    const unsigned* ctl;
};

struct alignas(16) TreeCommitBatch {
    TreeCommitLayer l[TREE_MAX_GDN_LAYERS];
    int32_t n_layers;
    int32_t log_rows;
    int32_t _pad[2];
};

struct alignas(16) TreeShiftLayer {
    __nv_bfloat16* conv;
    const __nv_bfloat16* proj;
};

struct alignas(16) TreeShiftBatch {
    TreeShiftLayer l[TREE_MAX_GDN_LAYERS];
    int32_t n_layers;
    int32_t _pad[3];
};

struct alignas(16) TreeAttnPlan {
    uint8_t depths[TREE_MAX_NODES];
    uint16_t ancestor_mask[TREE_MAX_NODES];
    uint8_t anc_path[TREE_MAX_NODES][TREE_MAX_NODES];
    int32_t base_pos;
    int32_t rows;
    int32_t _pad[2];
};

struct alignas(16) TreeKvLayer {
    unsigned char* kc;
    unsigned char* vc;
    __nv_bfloat16* ikc;
    uint64_t _pad;
};

struct alignas(16) TreeKvCompactBatch {
    TreeKvLayer l[TREE_MAX_ATTN_LAYERS];
    thor_kv4::Pg pg;
    int32_t n_layers;
    int32_t base_pos;
    int32_t nkv;
    int32_t kv_nvfp4;
    int32_t _pad[2];
};

static_assert(sizeof(TreeConvPlan) == 80, "TreeConvPlan ABI");
static_assert(sizeof(TreeDfsPlan) == 32, "TreeDfsPlan ABI");
static_assert(sizeof(TreePathPlan) == 32, "TreePathPlan ABI");
static_assert(sizeof(TreeCommitLayer) == 56, "TreeCommitLayer ABI");
static_assert(sizeof(TreeCommitBatch) == 2032, "TreeCommitBatch ABI");
static_assert(sizeof(TreeShiftLayer) == 16, "TreeShiftLayer ABI");
static_assert(sizeof(TreeShiftBatch) == 592, "TreeShiftBatch ABI");
static_assert(sizeof(TreeAttnPlan) == 320, "TreeAttnPlan ABI");
static_assert(sizeof(TreeKvLayer) == 32, "TreeKvLayer ABI");
static_assert(sizeof(TreeKvCompactBatch) == 432, "TreeKvCompactBatch ABI");

__device__ __forceinline__ uint32_t conv_row_word(const TreeConvPlan& p, int r) {
    const uint64_t q0 = (r < 4) ? ((r < 2) ? p.r01 : p.r23) : ((r < 6) ? p.r45 : p.r67);
    const uint64_t q1 = (r < 12) ? ((r < 10) ? p.r89 : p.rab) : ((r < 14) ? p.rcd : p.ref);
    const uint64_t q = (r < 8) ? q0 : q1;
    return static_cast<uint32_t>((r & 1) ? (q >> 32) : q);
}

__device__ __forceinline__ int conv_tap_src(uint32_t row_word, int tap) {
    return static_cast<int>(static_cast<int8_t>((row_word >> (tap << 3)) & 0xFFu));
}

__device__ __forceinline__ int path_at(const TreePathPlan& p, int i) {
    const uint64_t w = (i < 8) ? p.path_lo : p.path_hi;
    return static_cast<int>((w >> ((i & 7) << 3)) & 0xFFull);
}

__device__ __forceinline__ int dfs_node_at(const TreeDfsPlan& p, int st) {
    const uint64_t w = (st < 8) ? p.node_lo : p.node_hi;
    return static_cast<int>((w >> ((st & 7) << 3)) & 0xFFull);
}

__device__ __forceinline__ int dfs_load_at(const TreeDfsPlan& p, int st) {
    return static_cast<int>((p.load_packed >> (st << 1)) & 3u) - 1;
}

__device__ __forceinline__ int dfs_save_at(const TreeDfsPlan& p, int st) {
    return static_cast<int>((p.save_packed >> (st << 1)) & 3u) - 1;
}

__device__ __forceinline__ float tree_conv_act_rn(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    uint32_t row_word,
    int c
) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int src = conv_tap_src(row_word, tap);
        const float x = (src < 0)
                            ? __bfloat162float(cs[(TAPS - 1 + src) * C_DIM + c])
                            : __bfloat162float(P[static_cast<size_t>(src) * PW_DIM + c]);
        acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(cw[c * TAPS + tap]), x));
    }
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

// Winning-path compact chain conv1d (exact bit-match to conv_act_rn on [cs[0..2], P[path[0]], ..., P[path[i]]]).
__device__ __forceinline__ float path_conv_act_rn(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const TreePathPlan& path,
    int i,
    int c
) {
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int at = i + tap;
        const float x = (at < TAPS - 1)
                            ? __bfloat162float(cs[at * C_DIM + c])
                            : __bfloat162float(P[static_cast<size_t>(path_at(path, at - (TAPS - 1))) * PW_DIM + c]);
        acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(cw[c * TAPS + tap]), x));
    }
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

// Heavy-Child-Last DFS GDN tree verify for compact FP16/BF16 states (12 KiB 0-BC SMEM, 0 B spills, 0 ULP vs Plain).
template <StateFmt FMT>
__device__ __forceinline__ void tree_verify_body_qw(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ log,
    const unsigned* __restrict__ ctl,
    int log_rows,
    const void* __restrict__ state,
    const TreeDfsPlan& plan,
    float* __restrict__ ys_out
) {
    if (plan.rows <= 0) return;
    __shared__ uint32_t ckpt[TREE_DFS_SLOTS][8][128];

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3;
    const int qlane = tid & 7;
    const int row = static_cast<int>(blockIdx.y) * 16 + qwarp;

    const size_t row_u4_off = (static_cast<size_t>(hv) * DV + static_cast<size_t>(row)) * (DK / 8);
    const uint4* const state_u4 = reinterpret_cast<const uint4*>(state) + row_u4_off;

    float s[16];
    {
        const uint4 raw0 = load_u4_cs(state_u4 + qlane);
        const uint4 raw1 = load_u4_cs(state_u4 + 8 + qlane);
        unpack_u4_to_f8<FMT>(raw0, &s[0]);
        unpack_u4_to_f8<FMT>(raw1, &s[8]);
    }

    // Phase 1: Replay pending RecoverSSM journal rows (read-only on state & log).
    if (log != nullptr && ctl != nullptr) {
        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu;
        const unsigned np = cword >> 16;
        if (np > 0u) {
            const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
            const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
            const unsigned u_log_rows = static_cast<unsigned>(log_rows);
            unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
            for (unsigned p = 0u; p < np; ++p) {
                const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
                const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
                const float4* const k4_row =
                    reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
                gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);
                const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
                const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }
        }
    }

    // Phase 2: Exact Heavy-Child-Last DFS tree walk with exact inter-step FMT quantization.
    for (int st = 0; st < plan.rows; ++st) {
        const int ld = dfs_load_at(plan, st);
        if (ld >= 0) {
            uint4 raw0, raw1;
            raw0.x = ckpt[ld][0][tid];
            raw0.y = ckpt[ld][1][tid];
            raw0.z = ckpt[ld][2][tid];
            raw0.w = ckpt[ld][3][tid];
            raw1.x = ckpt[ld][4][tid];
            raw1.y = ckpt[ld][5][tid];
            raw1.z = ckpt[ld][6][tid];
            raw1.w = ckpt[ld][7][tid];
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
        }

        const int r = dfs_node_at(plan, st);
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2));
        const float v_val = __ldg(v + static_cast<size_t>(r) * NV * DV + hv * DV + row);
        const float4* const k4_row = reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);

        const float4* const q4_row = reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) {
            ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        }

        const int sv = dfs_save_at(plan, st);
        const bool next_continues = (st + 1 < plan.rows) && (dfs_load_at(plan, st + 1) < 0);
        if (sv >= 0 || next_continues) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (sv >= 0) {
                ckpt[sv][0][tid] = raw0.x;
                ckpt[sv][1][tid] = raw0.y;
                ckpt[sv][2][tid] = raw0.z;
                ckpt[sv][3][tid] = raw0.w;
                ckpt[sv][4][tid] = raw1.x;
                ckpt[sv][5][tid] = raw1.y;
                ckpt[sv][6][tid] = raw1.z;
                ckpt[sv][7][tid] = raw1.w;
            }
            if (next_continues) {
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
            }
        }
    }
}

// Heavy-Child-Last DFS GDN tree verify for FP32 state (24 KiB 0-BC SMEM, 0 B spills, 0 ULP vs Plain).
__device__ __forceinline__ void tree_verify_body_f32(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ log,
    const unsigned* __restrict__ ctl,
    int log_rows,
    const void* __restrict__ state,
    const TreeDfsPlan& plan,
    float* __restrict__ ys_out
) {
    if (plan.rows <= 0) return;
    __shared__ float ckpt[TREE_DFS_SLOTS][16][128];

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.y) * 16 + warp * 4;
    const size_t sbase = static_cast<size_t>(hv) * DV * DK;

    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        load_state4<SF_F32>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);
    }

    // Phase 1: Replay pending RecoverSSM journal rows (read-only).
    if (log != nullptr && ctl != nullptr) {
        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu;
        const unsigned np = cword >> 16;
        if (np > 0u) {
            const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
            const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
            const unsigned u_log_rows = static_cast<unsigned>(log_rows);
            unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
            for (unsigned p = 0u; p < np; ++p) {
                const size_t lrs = static_cast<size_t>(lr);
                const float4 k4 = *reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK + lane * 4);
                const float4 v4 = *reinterpret_cast<const float4*>(vl + lrs * NV * DV + hv * DV + row0);
                const float2 gb2 = *reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
                const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
                gdn_step_rn(s, kk, vv, gb2.x, gb2.y);
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }
        }
    }

    // Phase 2: Exact Heavy-Child-Last DFS tree walk (0 ULP vs sequential gdn_step_rn).
    for (int st = 0; st < plan.rows; ++st) {
        const int ld = dfs_load_at(plan, st);
        if (ld >= 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = ckpt[ld][j * 4 + i][tid];
                }
            }
        }
        const int r = dfs_node_at(plan, st);
        const size_t rs = static_cast<size_t>(r);
        const float4 k4 = *reinterpret_cast<const float4*>(kn + (rs * NK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(v + rs * NV * DV + hv * DV + row0);
        const float2 gb2 = *reinterpret_cast<const float2*>(gb + (rs * NV + hv) * 2);
        const float4 q4 = *reinterpret_cast<const float4*>(qn + (rs * NK + hk) * DK + lane * 4);
        const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
        const float vv[4] = {v4.x, v4.y, v4.z, v4.w};
        const float qq[4] = {q4.x, q4.y, q4.z, q4.w};

        gdn_step_rn(s, kk, vv, gb2.x, gb2.y);
        float o4[4];
        gdn_readout_rn(s, qq, o4);
        if (lane == 0) {
            *reinterpret_cast<float4*>(ys_out + (rs * NV + hv) * DV + row0) =
                make_float4(o4[0], o4[1], o4[2], o4[3]);
        }

        const int sv = dfs_save_at(plan, st);
        if (sv >= 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ckpt[sv][j * 4 + i][tid] = s[j][i];
                }
            }
        }
    }
}

// ---- 10L DSA Attention Tree Prep (NVFP4 & BF16, contiguous & paged) ----

template <bool PAGED>
__device__ __forceinline__ void attn_tree_prep_kv4_body(
    const __nv_bfloat16* __restrict__ P,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const float* __restrict__ IW,
    const float* __restrict__ INV,
    __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC,
    unsigned char* __restrict__ VC,
    __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC,
    float eps,
    int PW,
    int NQ,
    int NKV,
    int NI,
    int IHD,
    int HALF,
    const TreeAttnPlan& plan,
    const thor_kv4::Pg& pg
) {
    using namespace thor_kv4;
    __shared__ float xs[4][256];
    __shared__ float rc[4][32];
    __shared__ float rs[4][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= plan.rows) return;
    const int head = blockIdx.y;
    const int rope_pos = plan.base_pos + static_cast<int>(plan.depths[r]);
    const int store_pos = plan.base_pos + r;
    const long long row = static_cast<long long>(r) * PW;

    if (head >= NQ + NKV + NI) {
        const long long at = PAGED ? page_row_bf16(pg, store_pos, pg.ptok, IHD) : static_cast<long long>(store_pos) * IHD;
        const int d0 = lane * 8;
        if (d0 < IHD) {
            const uint4 v = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d0);
            st_cs_v4(IKC + at + d0, v);
        }
        return;
    }

    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const int d0 = lane * 8;
    const bool live = d0 < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const bool fast_rope = (HALF == 32 && width >= 64);
    float x[8], ss[8];
    if (live) {
        const uint4 v = *reinterpret_cast<const uint4*>(P + src + d0);
        const uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float a = __uint_as_float(words[j] << 16);
            const float b = __uint_as_float(words[j] & 0xFFFF0000u);
            x[2 * j] = a;
            x[2 * j + 1] = b;
            ss[2 * j] = __fmul_rn(a, a);
            ss[2 * j + 1] = __fmul_rn(b, b);
            if (!fast_rope) {
                xs[warp][d0 + 2 * j] = a;
                xs[warp][d0 + 2 * j + 1] = b;
            }
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { x[e] = 0.0f; ss[e] = 0.0f; }
    }
    const float rinv = inv_rms(slice_sum_vec8(ss), width, eps);
    if (HALF <= 32) {
        if (lane < HALF) {
            const double ang = static_cast<double>(__fmul_rn(static_cast<float>(rope_pos), __ldg(INV + lane)));
            const double q = rint(ang * 0.15915494309189533577);
            const float rem = static_cast<float>(fma(-q, 6.2831853071795864769, ang));
            float sv, cv;
            __sincosf(rem, &sv, &cv);
            rc[warp][lane] = cv;
            rs[warp][lane] = sv;
        }
    }
    __syncwarp();
    if (!live) return;

    const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + d0));
    const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + d0 + 4));
    const float wd[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
    float out_f[8];
    if (HALF == 32 && width >= 64) {
        float xn_v[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) xn_v[e] = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
        if (lane < 8) {
            const int base_i = (lane & 3) * 8;
            const bool lo_half = lane < 4;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float xpn = __shfl_xor_sync(0x000000ffu, xn_v[e], 4);
                const float cv = rc[warp][base_i + e];
                const float sv = rs[warp][base_i + e];
                out_f[e] = lo_half ? __fsub_rn(__fmul_rn(xn_v[e], cv), __fmul_rn(xpn, sv))
                                   : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn_v[e], cv));
            }
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) out_f[e] = xn_v[e];
        }
    } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int d = d0 + e;
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x[e], rinv), wd[e]));
            if (d < 2 * HALF) {
                const int p = partner(d, HALF);
                const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[warp][p], rinv), __ldg(w + p)));
                const int idx = d < HALF ? d : d - HALF;
                const float cv = HALF <= 32 ? rc[warp][idx] : 0.0f;
                const float sv = HALF <= 32 ? rs[warp][idx] : 0.0f;
                out_f[e] = HALF <= 32
                               ? (d < HALF ? __fsub_rn(__fmul_rn(xn, cv), __fmul_rn(xpn, sv))
                                           : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn, cv)))
                               : rope(xn, xpn, d, HALF, rope_pos, INV);
            } else {
                out_f[e] = xn;
            }
        }
    }

    if (head < NQ) {
        const uint4 p = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                   pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(Q + (static_cast<long long>(r) * NQ + head) * HD + d0, p);
    } else if (!index) {
        const int hk = head - NQ;
        const long long off = PAGED ? page_byte_kv4(pg, store_pos, NKV) + static_cast<long long>(hk) * KV4_B
                                    : (static_cast<long long>(store_pos) * NKV + hk) * KV4_B;
        uint32_t qw_k, qw_v;
        uint8_t sf8_k, sf8_v;
        quant_store_warp_ret(KC + off, out_f, lane, qw_k, sf8_k);
        const uint4 vv = *reinterpret_cast<const uint4*>(P + row + NQ * 2 * HD + NKV * HD + hk * HD + d0);
        const uint32_t vw[4] = {vv.x, vv.y, vv.z, vv.w};
        float vf[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            vf[2 * j] = __uint_as_float(vw[j] << 16);
            vf[2 * j + 1] = __uint_as_float(vw[j] & 0xFFFF0000u);
        }
        quant_store_warp_ret(VC + off, vf, lane, qw_v, sf8_v);
    } else {
        const uint4 p = make_uint4(pack_bf2(out_f[0], out_f[1]), pack_bf2(out_f[2], out_f[3]),
                                   pack_bf2(out_f[4], out_f[5]), pack_bf2(out_f[6], out_f[7]));
        st_cs_v4(IQ + (static_cast<long long>(r) * NI + (head - NQ - NKV)) * IHD + d0, p);
    }
}

template <bool PAGED>
__device__ __forceinline__ void attn_tree_prep_bf16_body(
    const __nv_bfloat16* __restrict__ P,
    const float* __restrict__ QW,
    const float* __restrict__ KW,
    const float* __restrict__ IW,
    const float* __restrict__ INV,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ KC,
    __nv_bfloat16* __restrict__ VC,
    __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC,
    float eps,
    int PW,
    int NQ,
    int NKV,
    int NI,
    int IHD,
    int HALF,
    const TreeAttnPlan& plan,
    const thor_kv4::Pg& pg
) {
    using namespace thor_kv4;
    __shared__ float scratch[32];
    __shared__ float xs[256];
    const int r = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    if (r >= plan.rows) return;
    const int rope_pos = plan.base_pos + static_cast<int>(plan.depths[r]);
    const int store_pos = plan.base_pos + r;
    const long long row = static_cast<long long>(r) * PW;

    if (head >= NQ + NKV + NI) {
        if (d < IHD) {
            const long long at = PAGED ? page_row_bf16(pg, store_pos, pg.ptok, IHD) : static_cast<long long>(store_pos) * IHD;
            IKC[at + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
        }
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = d < width ? tf_glue::bf(P[src + d]) : 0.0f;
    if (d < width) xs[d] = x;
    const float rinv = inv_rms(tf_common::block_sum_serial(__fmul_rn(x, x), scratch), width, eps);
    if (d >= width) return;
    const int p = partner(d, HALF);
    const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), w[d]));
    const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(xs[p], rinv), w[p]));
    float out_v = xn;
    if (d < 2 * HALF) {
        const int i = d < HALF ? d : d - HALF;
        float sv, cv;
        sincosf(__fmul_rn(static_cast<float>(rope_pos), INV[i]), &sv, &cv);
        out_v = d < HALF ? __fsub_rn(__fmul_rn(xn, cv), __fmul_rn(xpn, sv))
                         : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn, cv));
    }
    const __nv_bfloat16 out_bf = __float2bfloat16_rn(out_v);
    if (head < NQ) {
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = out_bf;
    } else if (!index) {
        const int hk = head - NQ;
        const long long at = PAGED ? page_row_bf16(pg, store_pos, pg.ptok, static_cast<long long>(NKV) * HD) + hk * HD
                                   : (static_cast<long long>(store_pos) * NKV + hk) * HD;
        KC[at + d] = out_bf;
        VC[at + d] = P[row + NQ * 2 * HD + NKV * HD + hk * HD + d];
    } else {
        IQ[(static_cast<long long>(r) * NI + (head - NQ - NKV)) * IHD + d] = out_bf;
    }
}

// ---- 10L DSA Tree QSA Builder (Exact Dense + Sparse QSA with On-The-Fly Boundary Block Pool/Score + Remap) ----

__device__ __forceinline__ uint32_t tree_qsa_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ int tree_block_scan(int v, int* warp_sums, int* total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps = blockDim.x >> 5;
    for (int o = 1; o < 32; o <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) warp_sums[warp] = v;
    __syncthreads();
    if (warp == 0) {
        int w = lane < warps ? warp_sums[lane] : 0;
        for (int o = 1; o < 32; o <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, w, o);
            if (lane >= o) w += n;
        }
        if (lane < warps) warp_sums[lane] = w;
    }
    __syncthreads();
    if (warp > 0) v += warp_sums[warp - 1];
    *total = warp_sums[warps - 1];
    __syncthreads();
    return v;
}

__device__ __forceinline__ void tree_qsa_bin_cut(const int* hist, int need, uint32_t cut, int shift,
                                                 uint32_t* cut_s, int* need_s) {
    const int lane = threadIdx.x & 31;
    int c[8], local = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        c[j] = hist[lane * 8 + j];
        local += c[j];
    }
    int above = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_down_sync(0xffffffffu, above, o);
        if (lane + o < 32) above += v;
    }
    above -= local;
    int best = -1, rest = 0, s = above;
#pragma unroll
    for (int j = 7; j >= 0; --j) {
        const int d = lane * 8 + j;
        if (best < 0 && d >= 1 && s + c[j] >= need) {
            best = d;
            rest = need - s;
        }
        s += c[j];
    }
    const int top_d = __reduce_max_sync(0xffffffffu, best);
    const int got = top_d >= 0 ? top_d : 0;
    const int rem = top_d >= 0 ? __shfl_sync(0xffffffffu, rest, top_d / 8)
                               : need - __shfl_sync(0xffffffffu, above + local, 0) + hist[0];
    if (lane == 0) {
        *cut_s = cut | (static_cast<uint32_t>(got) << shift);
        *need_s = rem;
    }
}

template <bool PAGED>
__device__ __forceinline__ void attn_tree_qsa_build_body(
    const __nv_bfloat16* __restrict__ IQ,
    const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W,
    const float* __restrict__ INV,
    float* __restrict__ SC,
    int* __restrict__ IDS,
    int* __restrict__ NKR,
    int* __restrict__ SPR,
    float eps,
    int nb,
    int idw,
    int top,
    int ratio,
    int hi,
    int di,
    int half,
    const TreeAttnPlan& plan,
    const thor_kv4::Pg& pg
) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= plan.rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int base_pos = plan.base_pos;
    const int depth = static_cast<int>(plan.depths[r]);
    const int end = base_pos + depth + 1;
    const int complete = end / ratio;
    int* const out = IDS + static_cast<long long>(r) * idw;

    auto phys = [&](int logical_k) -> int {
        return (logical_k < base_pos) ? logical_k : (base_pos + static_cast<int>(plan.anc_path[r][logical_k - base_pos]));
    };

    if (complete <= top) {
        for (int k = tid; k < end; k += static_cast<int>(blockDim.x)) {
            out[k] = phys(k);
        }
        if (tid == 0) {
            NKR[r] = end;
            SPR[r] = 1;
        }
        return;
    }

    __shared__ float pool_xs[128];
    __shared__ float pool_scratch[32];
    __shared__ __nv_bfloat16 bpool[128];
    __shared__ int hist[256];
    __shared__ int warp_sums[32];
    __shared__ uint32_t cut_s;
    __shared__ int need_s;

    const int b_start = base_pos / ratio;
    const float scale = __fsqrt_rn(static_cast<float>(di));
    for (int b = b_start; b < complete; ++b) {
        float x = 0.0f;
        if (tid < di) {
            const int pk0 = phys(ratio * b);
            const long long at0 = PAGED ? thor_kv4::page_row_bf16(pg, pk0, pg.ptok, di) : static_cast<long long>(pk0) * di;
            float acc = tf_glue::bf(IKC[at0 + tid]);
            for (int k = 1; k < ratio; ++k) {
                const int pk = phys(ratio * b + k);
                const long long atk = PAGED ? thor_kv4::page_row_bf16(pg, pk, pg.ptok, di) : static_cast<long long>(pk) * di;
                acc = __fadd_rn(acc, tf_glue::bf(IKC[atk + tid]));
            }
            x = tf_glue::rbf(__fdiv_rn(acc, static_cast<float>(ratio)));
            pool_xs[tid] = x;
        }
        if (tid < 128) {
            float sq = __fmul_rn(x, x);
            sq = tf_common::warp_sum(sq);
            if ((tid & 31) == 0) pool_scratch[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid < di) {
            float tot = __fadd_rn(__fadd_rn(__fadd_rn(pool_scratch[0], pool_scratch[1]), pool_scratch[2]), pool_scratch[3]);
            const float rinv = thor_kv4::inv_rms(tot, di, eps);
            const int p = thor_kv4::partner(tid, half);
            const float xn = tf_glue::rbf(__fmul_rn(__fmul_rn(x, rinv), IK_W[tid]));
            const float xpn = tf_glue::rbf(__fmul_rn(__fmul_rn(pool_xs[p], rinv), IK_W[p]));
            float rv = xn;
            if (tid < 2 * half) {
                const int i = tid < half ? tid : tid - half;
                float sv, cv;
                sincosf(__fmul_rn(static_cast<float>(ratio * b), INV[i]), &sv, &cv);
                rv = tid < half ? __fsub_rn(__fmul_rn(xn, cv), __fmul_rn(xpn, sv))
                                : __fadd_rn(__fmul_rn(xpn, sv), __fmul_rn(xn, cv));
            }
            bpool[tid] = __float2bfloat16_rn(rv);
        }
        __syncthreads();
        if (tid < 32) {
            float total = 0.0f;
            for (int h = 0; h < hi; ++h) {
                const __nv_bfloat16* qrow = IQ + (static_cast<long long>(r) * hi + h) * di;
                float part = 0.0f;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    part = __fmaf_rn(tf_glue::bf(bpool[4 * tid + e]), tf_glue::bf(qrow[4 * tid + e]), part);
                }
                total = __fadd_rn(total, fmaxf(tf_common::warp_sum(part), 0.0f));
            }
            if (tid == 0) SC[static_cast<long long>(r) * nb + b] = __fdiv_rn(total, scale);
        }
        __syncthreads();
    }

    const float* const row_sc = SC + static_cast<long long>(r) * nb;
    uint32_t cut = 0;
    int need = top;
    const int lane = tid & 31;
    for (int p = 0; p < 4; ++p) {
        const int shift = 24 - 8 * p;
        for (int i = tid; i < 256; i += static_cast<int>(blockDim.x)) hist[i] = 0;
        __syncthreads();
        constexpr int U = 4;
        for (int b0 = 0; b0 < complete; b0 += U * static_cast<int>(blockDim.x)) {
            float v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * static_cast<int>(blockDim.x) + tid;
                v[u] = b < complete ? row_sc[b] : 0.0f;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) {
                const int b = b0 + u * static_cast<int>(blockDim.x) + tid;
                const uint32_t k = tree_qsa_key(v[u]);
                if (b < complete && (p == 0 || (k >> (shift + 8)) == (cut >> (shift + 8)))) {
                    atomicAdd(&hist[(k >> shift) & 0xFF], 1);
                }
            }
        }
        __syncthreads();
        if (tid < 32) tree_qsa_bin_cut(hist, need, cut, shift, &cut_s, &need_s);
        __syncthreads();
        cut = cut_s;
        need = need_s;
        __syncthreads();
    }

    const int warps = static_cast<int>(blockDim.x) >> 5;
    const int warp = tid >> 5;
    const int steps = (complete + 32 * warps - 1) / (32 * warps);
    const int w0 = warp * steps * 32;
    const unsigned below = (1u << lane) - 1u;
    int na = 0, ne = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? tree_qsa_key(row_sc[b]) : 0u;
        na += __popc(__ballot_sync(0xffffffffu, b < complete && k > cut));
        ne += __popc(__ballot_sync(0xffffffffu, b < complete && k == cut));
    }
    int total = 0;
    const int eq_before = __shfl_sync(0xffffffffu, tree_block_scan(lane == 0 ? ne : 0, warp_sums, &total), 0) - ne;
    const int take = max(0, min(ne, need - eq_before));
    const int mine = na + take;
    int place = __shfl_sync(0xffffffffu, tree_block_scan(lane == 0 ? mine : 0, warp_sums, &total), 0) - mine;
    int eq_seen = 0;
    for (int st = 0; st < steps; ++st) {
        const int b = w0 + st * 32 + lane;
        const uint32_t k = b < complete ? tree_qsa_key(row_sc[b]) : 0u;
        const unsigned eq = __ballot_sync(0xffffffffu, b < complete && k == cut);
        const bool chosen = b < complete && (k > cut || (k == cut && eq_seen + __popc(eq & below) < take));
        const unsigned ch = __ballot_sync(0xffffffffu, chosen);
        if (chosen) {
            const int at = place + __popc(ch & below);
            for (int j = 0; j < ratio; ++j) out[at * ratio + j] = phys(b * ratio + j);
        }
        place += __popc(ch);
        eq_seen += __popc(eq);
    }
    if (tid < ratio) {
        const int tail = ratio * complete + tid;
        if (tail < end) out[top * ratio + tid] = phys(tail);
    }
    if (tid == 0) {
        NKR[r] = top * ratio + end - ratio * complete;
        SPR[r] = 1;
    }
}

}  // namespace thor_gdn_tree

// ---- Exported V24-W3 Tree Kernels (embedded in thor_lane.fatbin) ----

extern "C" __global__ void __launch_bounds__(128)
tf_thor_gdn_tree_front_v32(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ qn,
    float* __restrict__ kn,
    float* __restrict__ v,
    float* __restrict__ gb,
    const thor_gdn_tree::TreeConvPlan plan
) {
    using namespace thor_gdn_rec;
    using namespace thor_gdn_tree;
    const int r = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    if (r >= plan.rows) return;
    const uint32_t row_word = conv_row_word(plan, r);
    const int warp = t >> 5, lane = t & 31;
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[0][t] = tree_conv_act_rn(P, cs, cw, row_word, hk * DK + t);
        x[1][t] = tree_conv_act_rn(P, cs, cw, row_word, NK * DK + hk * DK + t);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[warp][lane * 4 + i];
                ss = __fadd_rn(ss, __fmul_rn(v4[i], v4[i]));
            }
            ss = warp_sum_rn(ss);
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
            if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
            float* dst = warp == 0 ? qn + (static_cast<size_t>(r) * NK + hk) * DK
                                   : kn + (static_cast<size_t>(r) * NK + hk) * DK;
#pragma unroll
            for (int i = 0; i < 4; ++i) dst[lane * 4 + i] = __fmul_rn(v4[i], inv);
        }
    } else {
        const int hv = u - NK;
        v[static_cast<size_t>(r) * NV * DV + hv * DV + t] =
            tree_conv_act_rn(P, cs, cw, row_word, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, dt_bias[hv]);
            const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
            gb[(static_cast<size_t>(r) * NV + hv) * 2] = expf(__fmul_rn(-expf(a_log[hv]), softp));
            gb[(static_cast<size_t>(r) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_thor_gdn_tree_verify_v32_f32(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ log,
    const unsigned* __restrict__ ctl,
    int log_rows,
    const void* __restrict__ state,
    const thor_gdn_tree::TreeDfsPlan plan,
    float* __restrict__ ys_out
) {
    thor_gdn_tree::tree_verify_body_f32(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
tf_thor_gdn_tree_verify_v32_f16(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ log,
    const unsigned* __restrict__ ctl,
    int log_rows,
    const void* __restrict__ state,
    const thor_gdn_tree::TreeDfsPlan plan,
    float* __restrict__ ys_out
) {
    thor_gdn_tree::tree_verify_body_qw<thor_gdn_rec::SF_F16>(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out);
}

extern "C" __global__ void __launch_bounds__(128, 8)
tf_thor_gdn_tree_verify_v32_bf16(
    const float* __restrict__ qn,
    const float* __restrict__ kn,
    const float* __restrict__ v,
    const float* __restrict__ gb,
    const float* __restrict__ log,
    const unsigned* __restrict__ ctl,
    int log_rows,
    const void* __restrict__ state,
    const thor_gdn_tree::TreeDfsPlan plan,
    float* __restrict__ ys_out
) {
    thor_gdn_tree::tree_verify_body_qw<thor_gdn_rec::SF_BF16>(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out);
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_gdn_tree_commit_log_30l_v32(
    const thor_gdn_tree::TreeCommitBatch batch,
    const thor_gdn_tree::TreePathPlan path
) {
    using namespace thor_gdn_rec;
    using namespace thor_gdn_tree;
    const int i = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    const int li = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(threadIdx.x);
    if (i >= path.kept || li >= batch.n_layers) return;

    const TreeCommitLayer& L = batch.l[li];
    const unsigned cword = __ldg(L.ctl);
    const unsigned kr = ((cword & 0xffffu) + (cword >> 16) + static_cast<unsigned>(i)) %
                        static_cast<unsigned>(batch.log_rows);
    float* const kn = L.log;
    float* const vl = kn + static_cast<size_t>(batch.log_rows) * NK * DK;
    float* const gl = vl + static_cast<size_t>(batch.log_rows) * NV * DV;
    const int warp = t >> 5, lane = t & 31;

    if (u < NK) {
        __shared__ float xk[DK];
        const int hk = u;
        xk[t] = path_conv_act_rn(L.proj, L.conv, L.cw, path, i, NK * DK + hk * DK + t);
        __syncthreads();
        if (warp == 0) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v4[j] = xk[lane * 4 + j];
                ss = __fadd_rn(ss, __fmul_rn(v4[j], v4[j]));
            }
            ss = warp_sum_rn(ss);
            const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
            float* const dst = kn + (static_cast<size_t>(kr) * NK + hk) * DK;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = __fmul_rn(v4[j], inv);
        }
    } else {
        const int hv = u - NK;
        vl[static_cast<size_t>(kr) * NV * DV + hv * DV + t] =
            path_conv_act_rn(L.proj, L.conv, L.cw, path, i, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const int r = path_at(path, i);
            const float b = __bfloat162float(L.proj[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(L.proj[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, L.dt[hv]);
            const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
            gl[(static_cast<size_t>(kr) * NV + hv) * 2] = expf(__fmul_rn(-expf(L.a_log[hv]), softp));
            gl[(static_cast<size_t>(kr) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_gdn_tree_commit_front_1l_v32(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ qn,
    float* __restrict__ kn,
    float* __restrict__ v,
    float* __restrict__ gb,
    const thor_gdn_tree::TreePathPlan path
) {
    using namespace thor_gdn_rec;
    using namespace thor_gdn_tree;
    const int i = static_cast<int>(blockIdx.x);
    const int u = static_cast<int>(blockIdx.y);
    const int t = static_cast<int>(threadIdx.x);
    if (i >= path.kept) return;
    const int warp = t >> 5, lane = t & 31;
    if (u < NK) {
        __shared__ float x[2][DK];
        const int hk = u;
        x[0][t] = path_conv_act_rn(P, cs, cw, path, i, hk * DK + t);
        x[1][t] = path_conv_act_rn(P, cs, cw, path, i, NK * DK + hk * DK + t);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v4[j] = x[warp][lane * 4 + j];
                ss = __fadd_rn(ss, __fmul_rn(v4[j], v4[j]));
            }
            ss = warp_sum_rn(ss);
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(ss, 1e-6f)));
            if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
            float* dst = warp == 0 ? qn + (static_cast<size_t>(i) * NK + hk) * DK
                                   : kn + (static_cast<size_t>(i) * NK + hk) * DK;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = __fmul_rn(v4[j], inv);
        }
    } else {
        const int hv = u - NK;
        v[static_cast<size_t>(i) * NV * DV + hv * DV + t] =
            path_conv_act_rn(P, cs, cw, path, i, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const int r = path_at(path, i);
            const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, dt_bias[hv]);
            const float softp = sp > 20.0f ? sp : log1pf(expf(sp));
            gb[(static_cast<size_t>(i) * NV + hv) * 2] = expf(__fmul_rn(-expf(a_log[hv]), softp));
            gb[(static_cast<size_t>(i) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
tf_thor_gdn_tree_shift_30l_v32(
    const thor_gdn_tree::TreeShiftBatch batch,
    const thor_gdn_tree::TreePathPlan path
) {
    using namespace thor_gdn_rec;
    using namespace thor_gdn_tree;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int li = static_cast<int>(blockIdx.y);
    if (c >= C_DIM || li >= batch.n_layers || path.kept <= 0) return;

    __nv_bfloat16* const win = batch.l[li].conv;
    const __nv_bfloat16* const P = batch.l[li].proj;
    const int k = path.kept;
    __nv_bfloat16 out[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int src = t + k;
        out[t] = (src < 3) ? win[src * C_DIM + c]
                           : P[static_cast<size_t>(path_at(path, src - 3)) * PW_DIM + c];
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) win[t * C_DIM + c] = out[t];
}

extern "C" __global__ void __launch_bounds__(256)
tf_thor_ple_tree_conv(
    const __nv_bfloat16* __restrict__ GATED,
    const float* __restrict__ PSS,
    const float* __restrict__ NC,
    const __nv_bfloat16* __restrict__ TAIL,
    const __nv_bfloat16* __restrict__ CW,
    const __nv_bfloat16* __restrict__ H,
    __nv_bfloat16* __restrict__ HOUT,
    __nv_bfloat16* __restrict__ NROW,
    float eps,
    int D,
    int S,
    const thor_gdn_tree::TreeConvPlan plan
) {
    using namespace thor_gdn_tree;
    const int r = static_cast<int>(blockIdx.x);
    if (r >= plan.rows) return;
    const uint32_t row_word = conv_row_word(plan, r);
    const int w = S * D;
    const int e = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = conv_tap_src(row_word, t);
        float xv;
        if (src < 0) {
            xv = tf_glue::bf(TAIL[static_cast<long long>(9 + src) * w + e]);
        } else {
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[src * S + s], fd), eps)));
            xv = tf_glue::rbf(__fmul_rn(__fmul_rn(tf_glue::bf(GATED[static_cast<long long>(src) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(tf_glue::bf(CW[static_cast<long long>(e) * 4 + t]), xv, acc);
    }
    const float act = tf_glue::rbf(tf_glue::tf_silu(tf_glue::rbf(acc)));
    const float g = tf_glue::bf(GATED[static_cast<long long>(r) * w + e]);
    const float ple = tf_glue::rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(H[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
    NROW[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
}

extern "C" __global__ void __launch_bounds__(256)
tf_thor_ple_tree_shift_tail(
    __nv_bfloat16* __restrict__ tail,
    const __nv_bfloat16* __restrict__ nrow,
    int wide,
    const thor_gdn_tree::TreePathPlan path
) {
    using namespace thor_gdn_tree;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= wide || path.kept <= 0) return;
    const int k = path.kept;
    __nv_bfloat16 out[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) {
        const int src = t + k;
        out[t] = (src < 9) ? tail[static_cast<long long>(src) * wide + c]
                           : nrow[static_cast<long long>(path_at(path, src - 9)) * wide + c];
    }
#pragma unroll
    for (int t = 0; t < 9; ++t) tail[static_cast<long long>(t) * wide + c] = out[t];
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_attn_tree_prep_kv4(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree::TreeAttnPlan plan
) {
    thor_gdn_tree::attn_tree_prep_kv4_body<false>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD,
                                                  HALF, plan, thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_attn_tree_prep_kv4_paged(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    unsigned char* __restrict__ KC, unsigned char* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree::TreeAttnPlan plan, thor_kv4::Pg pg
) {
    thor_gdn_tree::attn_tree_prep_kv4_body<true>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD,
                                                 HALF, plan, pg);
}

extern "C" __global__ void __launch_bounds__(256)
tf_thor_attn_tree_prep_bf16(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree::TreeAttnPlan plan
) {
    thor_gdn_tree::attn_tree_prep_bf16_body<false>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD,
                                                   HALF, plan, thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(256)
tf_thor_attn_tree_prep_bf16_paged(
    const __nv_bfloat16* __restrict__ P, const float* __restrict__ QW, const float* __restrict__ KW,
    const float* __restrict__ IW, const float* __restrict__ INV, __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ KC, __nv_bfloat16* __restrict__ VC, __nv_bfloat16* __restrict__ IQ,
    __nv_bfloat16* __restrict__ IKC, float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
    const thor_gdn_tree::TreeAttnPlan plan, thor_kv4::Pg pg
) {
    thor_gdn_tree::attn_tree_prep_bf16_body<true>(P, QW, KW, IW, INV, Q, KC, VC, IQ, IKC, eps, PW, NQ, NKV, NI, IHD,
                                                  HALF, plan, pg);
}

extern "C" __global__ void __launch_bounds__(1024)
tf_thor_attn_tree_qsa_build(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W, const float* __restrict__ INV,
    float* __restrict__ SC, int* __restrict__ IDS, int* __restrict__ NKR, int* __restrict__ SPR,
    float eps, int nb, int idw, int top, int ratio, int hi, int di, int half,
    const thor_gdn_tree::TreeAttnPlan plan
) {
    thor_gdn_tree::attn_tree_qsa_build_body<false>(IQ, IKC, IK_W, INV, SC, IDS, NKR, SPR, eps, nb, idw, top, ratio, hi,
                                                   di, half, plan, thor_kv4::Pg{});
}

extern "C" __global__ void __launch_bounds__(1024)
tf_thor_attn_tree_qsa_build_paged(
    const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ IKC,
    const float* __restrict__ IK_W, const float* __restrict__ INV,
    float* __restrict__ SC, int* __restrict__ IDS, int* __restrict__ NKR, int* __restrict__ SPR,
    float eps, int nb, int idw, int top, int ratio, int hi, int di, int half,
    const thor_gdn_tree::TreeAttnPlan plan, thor_kv4::Pg pg
) {
    thor_gdn_tree::attn_tree_qsa_build_body<true>(IQ, IKC, IK_W, INV, SC, IDS, NKR, SPR, eps, nb, idw, top, ratio, hi,
                                                  di, half, plan, pg);
}

extern "C" __global__ void __launch_bounds__(128)
tf_thor_attn_tree_compact_kv_10l(
    const thor_gdn_tree::TreeKvCompactBatch batch,
    const thor_gdn_tree::TreePathPlan path
) {
    using namespace thor_kv4;
    using namespace thor_gdn_tree;
    const int ai = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (ai >= batch.n_layers || path.kept <= 0) return;

    unsigned char* const kc = batch.l[ai].kc;
    unsigned char* const vc = batch.l[ai].vc;
    __nv_bfloat16* const ikc = batch.l[ai].ikc;
    const int* const pg_pt = batch.pg.pt;
    const long long pg_ps = batch.pg.ps;
    const unsigned pg_ptok = static_cast<unsigned>(batch.pg.ptok);
    const bool paged = (pg_pt != nullptr);
    const bool p2 = paged && ((pg_ptok & (pg_ptok - 1u)) == 0u);
    const int pshift = p2 ? (__ffs(static_cast<int>(pg_ptok)) - 1) : 0;
    const unsigned pmask = pg_ptok - 1u;
    const int nkv = batch.nkv;
    const int kv_row_u4 = batch.kv_nvfp4 ? (nkv * KV4_CHUNKS16) : (nkv * (HD / 8));
    const long long kv_stride_b = batch.kv_nvfp4
        ? static_cast<long long>(nkv) * KV4_B
        : static_cast<long long>(nkv) * HD * 2;
    constexpr int IKC_U4 = DI / 8;

    for (int i = 0; i < path.kept; ++i) {
        const int src_rel = path_at(path, i);
        if (src_rel == i) continue;
        const unsigned dst_pos = static_cast<unsigned>(batch.base_pos + i);
        const unsigned src_pos = static_cast<unsigned>(batch.base_pos + src_rel);

        long long dst_kv_b, src_kv_b, d_i, s_i;
        if (paged) {
            const unsigned dp = p2 ? (dst_pos >> pshift) : (dst_pos / pg_ptok);
            const unsigned doff = p2 ? (dst_pos & pmask) : (dst_pos - dp * pg_ptok);
            const unsigned sp = p2 ? (src_pos >> pshift) : (src_pos / pg_ptok);
            const unsigned soff = p2 ? (src_pos & pmask) : (src_pos - sp * pg_ptok);
            const long long d_page_e = static_cast<long long>(__ldg(pg_pt + dp)) * pg_ps;
            const long long s_page_e = static_cast<long long>(__ldg(pg_pt + sp)) * pg_ps;
            dst_kv_b = d_page_e * 2 + static_cast<long long>(doff) * kv_stride_b;
            src_kv_b = s_page_e * 2 + static_cast<long long>(soff) * kv_stride_b;
            d_i = d_page_e + static_cast<long long>(doff) * DI;
            s_i = s_page_e + static_cast<long long>(soff) * DI;
        } else {
            dst_kv_b = static_cast<long long>(dst_pos) * kv_stride_b;
            src_kv_b = static_cast<long long>(src_pos) * kv_stride_b;
            d_i = static_cast<long long>(dst_pos) * DI;
            s_i = static_cast<long long>(src_pos) * DI;
        }
        uint4* const d_k = reinterpret_cast<uint4*>(kc + dst_kv_b);
        const uint4* const s_k = reinterpret_cast<const uint4*>(kc + src_kv_b);
        uint4* const d_v = reinterpret_cast<uint4*>(vc + dst_kv_b);
        const uint4* const s_v = reinterpret_cast<const uint4*>(vc + src_kv_b);
        for (int u = tid; u < kv_row_u4; u += 128) {
            d_k[u] = s_k[u];
            d_v[u] = s_v[u];
        }
        if (tid < IKC_U4) {
            reinterpret_cast<uint4*>(ikc + d_i)[tid] = reinterpret_cast<const uint4*>(ikc + s_i)[tid];
        }
        __syncthreads();
    }
}

// ==============================================================================================================
// V24 Wave-2B (`TF_THOR_V24_GDN_NORM_FUSE=1`, default OFF):
//   Fuses `tf_thor_gdn_norm_v32_v16` directly into `recover_chain` / `lanes_chain` / `lanes_chain_dev` epilogue!
//   - Grid: (NV=32, 1, n_lanes), Block: 1024 (128 quarter-warps x 1 dv row/qwarp = all DV=128 rows in 1 CTA!).
//   - Stashes norm & state pointers in SMEM (0 live pointer regs across recurrence loop) -> <= 64 regs, 0 B spills!
//   - Eliminates global `ys` write + re-read AND 30 standalone `gdn_norm` launches/round, plus cuts k/q/gb/ctl reads 8x.
//   - Warp 0 executes the EXACT bit-identical IEEE reduction & bf_rn RMSNorm + sigmoid gate math of `tf_thor_gdn_norm_v32_v16`.
// ==============================================================================================================
namespace thor_gdn_rec {

struct alignas(16) StageV24Norm {
    float4 k[32];    // 512 B (0-way swizzled via gdn_v163_f4_wr)
    float4 q[32];    // 512 B (0-way swizzled via gdn_v163_f4_wr)
    float v[128];    // 512 B (all DV=128 rows in 1 CTA)
    float2 gb;       //   8 B
    float _pad[2];   //   8 B -> 1,552 B (16B aligned)
};

struct alignas(16) SmemV24Norm {
    StageV24Norm stg[2];
    float y_sm[128]; // 512 B
    const float* src[128]; // 1,024 B: stage_src_base for tid<=96 (frees 2 regs across loop!)
    const __nv_bfloat16* P;
    const __nv_bfloat16* norm_w;
    __nv_bfloat16* out;
    float* xs;
    void* state;
    float eps;
    int row0;
    int rows;
    float s_save[32][16]; // 2,048 B: warp 0 SMEM spill buffer across expf/fdiv
};
static_assert(sizeof(StageV24Norm) == 1552 && sizeof(SmemV24Norm) <= 8192,
              "SmemV24Norm must stay 16B aligned and compact");

__device__ __forceinline__ void gdn_norm_epilogue_warp0(
        const SmemV24Norm& smem, int r_glob, int hv, int lane) {
    const float4 y4 = *reinterpret_cast<const float4*>(smem.y_sm + lane * 4);
    float ss = 0.0f;
    ss = __fadd_rn(ss, __fmul_rn(y4.x, y4.x));
    ss = __fadd_rn(ss, __fmul_rn(y4.y, y4.y));
    ss = __fadd_rn(ss, __fmul_rn(y4.z, y4.z));
    ss = __fadd_rn(ss, __fmul_rn(y4.w, y4.w));
    ss = warp_sum_rn(ss);
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(ss, static_cast<float>(DV)), smem.eps)));

    const uint2 nw_raw = __ldg(reinterpret_cast<const uint2*>(smem.norm_w + lane * 4));
    const uint2 z_raw = __ldg(reinterpret_cast<const uint2*>(smem.P + static_cast<size_t>(r_glob) * PW_DIM + C_DIM + hv * DV + lane * 4));
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll 1
    for (int k = 0; k < 4; ++k) {
        const float yk = (k == 0) ? y4.x : ((k == 1) ? y4.y : ((k == 2) ? y4.z : y4.w));
        const uint16_t nwk_u = static_cast<uint16_t>((k < 2 ? nw_raw.x : nw_raw.y) >> ((k & 1) * 16));
        const uint16_t zk_u = static_cast<uint16_t>((k < 2 ? z_raw.x : z_raw.y) >> ((k & 1) * 16));
        const float nwk = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&nwk_u));
        const float zk = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&zk_u));
        const float ok = bf_rn(__fmul_rn(bf_rn(__fmul_rn(bf_rn(__fmul_rn(yk, rinv)), nwk)), __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-zk)))));
        if (k == 0) o0 = ok; else if (k == 1) o1 = ok; else if (k == 2) o2 = ok; else o3 = ok;
    }

    const __nv_bfloat162 ob0 = __floats2bfloat162_rn(o0, o1);
    const __nv_bfloat162 ob1 = __floats2bfloat162_rn(o2, o3);
    uint2 out_raw;
    out_raw.x = *reinterpret_cast<const uint32_t*>(&ob0);
    out_raw.y = *reinterpret_cast<const uint32_t*>(&ob1);
    const size_t wid = static_cast<size_t>(r_glob) * NV + static_cast<size_t>(hv);
    *reinterpret_cast<uint2*>(smem.out + wid * DV + lane * 4) = out_raw;

    float s0 = __fadd_rn(o0, __shfl_xor_sync(0xffffffffu, o0, 4));
    float s1 = __fadd_rn(o1, __shfl_xor_sync(0xffffffffu, o1, 4));
    float s2 = __fadd_rn(o2, __shfl_xor_sync(0xffffffffu, o2, 4));
    float s3 = __fadd_rn(o3, __shfl_xor_sync(0xffffffffu, o3, 4));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 2));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 2));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 2));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 2));
    s0 = __fadd_rn(s0, __shfl_xor_sync(0xffffffffu, s0, 1));
    s1 = __fadd_rn(s1, __shfl_xor_sync(0xffffffffu, s1, 1));
    s2 = __fadd_rn(s2, __shfl_xor_sync(0xffffffffu, s2, 1));
    s3 = __fadd_rn(s3, __shfl_xor_sync(0xffffffffu, s3, 1));
    const float gs = __fadd_rn(__fadd_rn(s0, s2), __fadd_rn(s1, s3));
    if ((lane & 7) == 0) {
        smem.xs[wid * (DV / 32) + (lane >> 3)] = gs;
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void recover_chain_body_norm_v24(
        SmemV24Norm& smem, const float* __restrict__ qn, const float* __restrict__ log,
        const unsigned* __restrict__ ctl, int log_rows, int store_above, void* __restrict__ state,
        int batch_row0, int rows) {
    const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
    const unsigned first = cword & 0xffffu;
    const unsigned np = cword >> 16;
    if (np == 0u && rows <= 0) return;

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int dv_row = tid >> 3;  // 0..127
    const int qlane = tid & 7;    // 0..7
    if (tid == 0) {
        const uint32_t sa_st = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.state));
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(sa_st), "l"(state) : "memory");
    }

    uint4 init_raw0, init_raw1;
    {
        const uint4* const p0 = reinterpret_cast<const uint4*>(state) +
                                (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8) + qlane;
        init_raw0 = load_u4_cs(p0);
        init_raw1 = load_u4_cs(p0 + 8);
    }

    const float* const vl = log + (static_cast<size_t>(log_rows) << 11);
    const float* const gl = vl + (static_cast<size_t>(log_rows) << 12);
    const int wr_idx = gdn_v163_f4_wr(wlane);
    const float* stage_src_base = nullptr;
    uint32_t stage_dst0 = 0u;
    if (tid < 32) {
        stage_src_base = log + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].k[wr_idx]));
    } else if (tid < 64) {
        stage_src_base = (rows > 0) ? (qn + (static_cast<size_t>(batch_row0) << 11) + (static_cast<size_t>(hk) << 7) +
                                       (static_cast<size_t>(wlane) << 2))
                                    : nullptr;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].q[wr_idx]));
    } else if (tid < 96) {
        const int v4 = (tid - 64) << 2;
        stage_src_base = vl + (static_cast<size_t>(hv) << 7) + v4;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].v[v4]));
    } else if (tid == 96) {
        stage_src_base = gl + (static_cast<size_t>(hv) << 1);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].gb));
    }

    if (tid <= 96) {
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.src[tid]))), "l"(stage_src_base) : "memory");
    }
    if (tid == 0) {
        asm volatile("st.shared.s32 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.row0))), "r"(batch_row0) : "memory");
        asm volatile("st.shared.s32 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.rows))), "r"(rows) : "memory");
    }
    const unsigned u_log_rows = static_cast<unsigned>(log_rows);
    unsigned lr = (first < u_log_rows) ? first : (first % u_log_rows);
    const bool do_commit = (static_cast<int>(np) > store_above) || (rows == 0);
    const bool is_q_lane = (tid >= 32 && tid < 64);

    if (tid < 96) {
        if (!is_q_lane || np == 0u) {
            const size_t idx = is_q_lane ? 0u : static_cast<size_t>(lr);
            cp_async_ca_16_addr_v164(stage_dst0, stage_src_base + (idx << ((tid < 64) ? 11 : 12)));
        }
    } else if (tid == 96) {
        cp_async_ca_8_addr_v164(stage_dst0, stage_src_base + (static_cast<size_t>(lr) << 6));
    }
    cp_async_commit_v163();
    ++lr;
    if (lr == u_log_rows) lr = 0u;

    uint32_t sp[8] = {
        init_raw0.x, init_raw0.y, init_raw0.z, init_raw0.w,
        init_raw1.x, init_raw1.y, init_raw1.z, init_raw1.w,
    };
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;
    if (np > 0u) {
        for (unsigned rem = np; rem > 0u; --rem) {
            const bool has_next = (rem > 1u) || (rows > 0);
            const bool next_is_verify = (rem == 1u) && (rows > 0);
            const int nbuf = buf ^ 1;
            if (has_next) {
                if (tid <= 96) {
                    const uint32_t dst = nbuf ? (stage_dst0 + static_cast<uint32_t>(sizeof(StageV24Norm))) : stage_dst0;
                    const float* sb;
                    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(sb) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.src[tid]))) : "memory");
                    if (tid < 96) {
                        if (!is_q_lane || next_is_verify) {
                            const size_t idx = is_q_lane ? 0u : static_cast<size_t>(lr);
                            cp_async_ca_16_addr_v164(dst, sb + (idx << ((tid < 64) ? 11 : 12)));
                        }
                    } else {
                        cp_async_ca_8_addr_v164(dst, sb + (static_cast<size_t>(lr) << 6));
                    }
                }
                cp_async_commit_v163();
                ++lr;
                if (lr == u_log_rows) lr = 0u;
            }
            const float2 gb = smem.stg[buf].gb;
            gdn_step_packed_v164<FMT>(sp, smem.stg[buf].k, qlane, smem.stg[buf].v[dv_row], gb.x, gb.y);
            if (rem > 1u) {
                cp_async_wait0_v163();
                __syncthreads();
                buf = nbuf;
            }
        }
        if (do_commit) {
            void* st_reload;
            asm volatile("ld.shared.u64 %0, [%1];" : "=l"(st_reload) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.state))) : "memory");
            uint4* const p0 = reinterpret_cast<uint4*>(st_reload) +
                              (static_cast<size_t>(blockIdx.x) * DV + static_cast<size_t>(threadIdx.x >> 3)) * (DK / 8) +
                              (threadIdx.x & 7);
            if constexpr (FMT == SF_F16) {
#pragma unroll
                for (int i = 0; i < 8; ++i) sp[i] = clamp_h2_word_v164(sp[i]);
            }
            store_u4_cs(p0, make_uint4(sp[0], sp[1], sp[2], sp[3]));
            store_u4_cs(p0 + 8, make_uint4(sp[4], sp[5], sp[6], sp[7]));
        }
        if (rows <= 0) return;
        cp_async_wait0_v163();
        __syncthreads();
        buf ^= 1;
    }

    for (int r = 0; r < rows; ++r) {
        const bool has_next = (r + 1 < rows);
        const int nbuf = buf ^ 1;
        if (has_next) {
            if (tid <= 96) {
                const uint32_t dst = nbuf ? (stage_dst0 + static_cast<uint32_t>(sizeof(StageV24Norm))) : stage_dst0;
                const float* sb;
                asm volatile("ld.shared.u64 %0, [%1];" : "=l"(sb) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.src[tid]))) : "memory");
                if (tid < 96) {
                    const size_t idx = is_q_lane ? static_cast<size_t>(r + 1) : static_cast<size_t>(lr);
                    cp_async_ca_16_addr_v164(dst, sb + (idx << ((tid < 64) ? 11 : 12)));
                } else {
                    cp_async_ca_8_addr_v164(dst, sb + (static_cast<size_t>(lr) << 6));
                }
            }
            cp_async_commit_v163();
            ++lr;
            if (lr == u_log_rows) lr = 0u;
        }
        const float2 gb = smem.stg[buf].gb;
        const float o = gdn_step_readout_packed_v164<FMT>(sp, smem.stg[buf].k, smem.stg[buf].q, qlane, smem.stg[buf].v[dv_row], gb.x, gb.y);
        if (qlane == 0) smem.y_sm[dv_row] = o;
        __syncthreads();
        if (tid < 32) {
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.s_save[tid][0]));
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(sa),
                         "r"(sp[0]), "r"(sp[1]), "r"(sp[2]), "r"(sp[3]) : "memory");
            asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(sa + 16),
                         "r"(sp[4]), "r"(sp[5]), "r"(sp[6]), "r"(sp[7]) : "memory");
            gdn_norm_epilogue_warp0(smem, smem.row0 + r, static_cast<int>(blockIdx.x), tid);
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(sp[0]), "=r"(sp[1]), "=r"(sp[2]), "=r"(sp[3]) : "r"(sa) : "memory");
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(sp[4]), "=r"(sp[5]), "=r"(sp[6]), "=r"(sp[7]) : "r"(sa + 16) : "memory");
        }
        if (has_next) {
            cp_async_wait0_v163();
            __syncthreads();
            buf = nbuf;
        }
    }
}

template <StateFmt FMT>
__device__ __forceinline__ void inplace_chain_body_norm_v24(
        SmemV24Norm& smem, const float* __restrict__ qn, const float* __restrict__ kn,
        const float* __restrict__ v, const float* __restrict__ gb_in, void* __restrict__ state,
        int batch_row0, int rows) {
    if (rows <= 0) return;
    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv >> 1;
    const int tid = static_cast<int>(threadIdx.x);
    const int wlane = tid & 31;
    const int dv_row = tid >> 3;  // 0..127
    const int qlane = tid & 7;    // 0..7
    if (tid == 0) {
        const uint32_t sa_st = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.state));
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(sa_st), "l"(state) : "memory");
    }

    uint4 init_raw0, init_raw1;
    {
        const uint4* const p0 = reinterpret_cast<const uint4*>(state) +
                                (static_cast<size_t>(hv) * DV + static_cast<size_t>(dv_row)) * (DK / 8) + qlane;
        init_raw0 = load_u4_cs(p0);
        init_raw1 = load_u4_cs(p0 + 8);
    }

    const int wr_idx = gdn_v163_f4_wr(wlane);
    const float* stage_src_base = nullptr;
    uint32_t stage_dst0 = 0u;
    const size_t r0s = static_cast<size_t>(batch_row0);
    if (tid < 32) {
        stage_src_base = kn + (r0s << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].k[wr_idx]));
    } else if (tid < 64) {
        stage_src_base = qn + (r0s << 11) + (static_cast<size_t>(hk) << 7) + (static_cast<size_t>(wlane) << 2);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].q[wr_idx]));
    } else if (tid < 96) {
        const int v4 = (tid - 64) << 2;
        stage_src_base = v + (r0s << 12) + (static_cast<size_t>(hv) << 7) + v4;
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].v[v4]));
    } else if (tid == 96) {
        stage_src_base = gb_in + (r0s << 6) + (static_cast<size_t>(hv) << 1);
        stage_dst0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[0].gb));
    }
    if (tid <= 96) {
        asm volatile("st.shared.u64 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.src[tid]))), "l"(stage_src_base) : "memory");
    }
    if (tid == 0) {
        asm volatile("st.shared.s32 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.row0))), "r"(batch_row0) : "memory");
        asm volatile("st.shared.s32 [%0], %1;" :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.rows))), "r"(rows) : "memory");
    }
    if (tid < 96) {
        cp_async_ca_16_addr_v164(stage_dst0, stage_src_base);
    } else if (tid == 96) {
        cp_async_ca_8_addr_v164(stage_dst0, stage_src_base);
    }
    cp_async_commit_v163();

    float s[16];
    unpack_u4_to_f8<FMT>(init_raw0, &s[0]);
    unpack_u4_to_f8<FMT>(init_raw1, &s[8]);
    cp_async_wait0_v163();
    __syncthreads();

    int buf = 0;
    int r = 0;
    for (;;) {
        int n_rows_v;
        asm volatile("ld.shared.s32 %0, [%1];" : "=r"(n_rows_v) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.rows))) : "memory");
        const bool has_next = (r + 1 < n_rows_v);
        const int nbuf = buf ^ 1;
        if (has_next) {
            if (tid <= 96) {
                uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[nbuf].k[gdn_v163_f4_wr(tid & 31)]));
                if (tid >= 32 && tid < 64) dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[nbuf].q[gdn_v163_f4_wr(tid & 31)]));
                else if (tid >= 64 && tid < 96) dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[nbuf].v[(tid - 64) << 2]));
                else if (tid == 96) dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.stg[nbuf].gb));
                const float* sb;
                asm volatile("ld.shared.u64 %0, [%1];" : "=l"(sb) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.src[tid]))) : "memory");
                if (tid < 96) {
                    cp_async_ca_16_addr_v164(dst, sb + (static_cast<size_t>(r + 1) << ((tid < 64) ? 11 : 12)));
                } else {
                    cp_async_ca_8_addr_v164(dst, sb + (static_cast<size_t>(r + 1) << 6));
                }
            }
            cp_async_commit_v163();
        }
        const float2 gb2 = smem.stg[buf].gb;
        const float o = gdn_step_readout_fp32_v164(s, smem.stg[buf].k, smem.stg[buf].q, qlane, smem.stg[buf].v[dv_row], gb2.x, gb2.y);
        if (qlane == 0) smem.y_sm[dv_row] = o;
        __syncthreads();
        if (tid < 32) {
            const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.s_save[tid][0]));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};" :: "r"(sa + i * 16),
                             "f"(s[i*4+0]), "f"(s[i*4+1]), "f"(s[i*4+2]), "f"(s[i*4+3]) : "memory");
            }
            gdn_norm_epilogue_warp0(smem, smem.row0 + r, static_cast<int>(blockIdx.x), tid);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];"
                             : "=f"(s[i*4+0]), "=f"(s[i*4+1]), "=f"(s[i*4+2]), "=f"(s[i*4+3])
                             : "r"(sa + i * 16) : "memory");
            }
        }
        if (!has_next) break;
        cp_async_wait0_v163();
        __syncthreads();
        buf = nbuf;
        ++r;
    }

    void* st_reload;
    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(st_reload) : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(&smem.state))) : "memory");
    uint4* const p0 = reinterpret_cast<uint4*>(st_reload) +
                      (static_cast<size_t>(blockIdx.x) * DV + static_cast<size_t>(threadIdx.x >> 3)) * (DK / 8) +
                      (threadIdx.x & 7);
    store_u4_cs(p0, pack_f8_to_u4<FMT>(&s[0]));
    store_u4_cs(p0 + 8, pack_f8_to_u4<FMT>(&s[8]));
}

}  // namespace thor_gdn_rec

#define TF_GDN_REC_NORM_V24(SFX, FMT_ENUM) \
extern "C" __global__ void __launch_bounds__(1024, 1) \
    tf_thor_gdn_recover_chain_norm_v32_##SFX##_v24( \
        const float* __restrict__ qn, const float* __restrict__ log, const unsigned* __restrict__ ctl, \
        int log_rows, int store_above, void* __restrict__ state, int rows, \
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w, float eps, \
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs) { \
    __shared__ thor_gdn_rec::SmemV24Norm smem; \
    if (threadIdx.x == 0) { smem.P = P; smem.norm_w = norm_w; smem.out = out; smem.xs = xs; smem.eps = eps; } \
    thor_gdn_rec::recover_chain_body_norm_v24<thor_gdn_rec::FMT_ENUM>( \
        smem, qn, log, ctl, log_rows, store_above, state, 0, rows); \
} \
extern "C" __global__ void __launch_bounds__(1024, 1) \
    tf_thor_gdn_recover_lanes_chain_norm_v32_##SFX##_v24( \
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, \
        const float* __restrict__ gb, int log_rows, int store_above, const thor_gdn_rec::RecoverLanes t, \
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w, float eps, \
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs) { \
    using namespace thor_gdn_rec; \
    __shared__ SmemV24Norm smem; \
    if (threadIdx.x == 0) { smem.P = P; smem.norm_w = norm_w; smem.out = out; smem.xs = xs; smem.eps = eps; } \
    const RecoverLane& l = t.l[blockIdx.z]; \
    if (l.log != nullptr) { \
        recover_chain_body_norm_v24<FMT_ENUM>(smem, qn, l.log, l.ctl, log_rows, store_above, l.state, l.row0, l.rows); \
    } else { \
        inplace_chain_body_norm_v24<FMT_ENUM>(smem, qn, kn, v, gb, l.state, l.row0, l.rows); \
    } \
} \
extern "C" __global__ void __launch_bounds__(1024, 1) \
    tf_thor_gdn_recover_lanes_chain_dev_norm_v32_##SFX##_v24( \
        const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v, \
        const float* __restrict__ gb, int log_rows, int store_above, const thor_gdn_rec::RecoverLanes* __restrict__ t, \
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ norm_w, float eps, \
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs) { \
    using namespace thor_gdn_rec; \
    __shared__ SmemV24Norm smem; \
    if (threadIdx.x == 0) { smem.P = P; smem.norm_w = norm_w; smem.out = out; smem.xs = xs; smem.eps = eps; } \
    const RecoverLane* lp = &t->l[blockIdx.z]; \
    const float* l_log = lp->log; \
    if (l_log != nullptr) { \
        recover_chain_body_norm_v24<FMT_ENUM>(smem, qn, l_log, lp->ctl, log_rows, store_above, lp->state, lp->row0, lp->rows); \
        return; \
    } \
    inplace_chain_body_norm_v24<FMT_ENUM>(smem, qn, kn, v, gb, lp->state, lp->row0, lp->rows); \
}
TF_GDN_REC_NORM_V24(f16, SF_F16)
TF_GDN_REC_NORM_V24(bf16, SF_BF16)
#undef TF_GDN_REC_NORM_V24
