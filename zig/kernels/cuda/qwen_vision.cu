// Qwen3.5/3.8/4 vision tower kernels (bf16 + sm_110a tcgen05 flash attention & opt-in MXFP8 quant).
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_QV_TC 1
#else
#define TF_QV_TC 0
#endif

__device__ __forceinline__ float bf(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rnd(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ uint32_t bf2_pack(float a, float b) {
    const __nv_bfloat162 x = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&x);
}

// Convert fp32 patch array to bf16 on GPU (4 floats -> 4 bf16 via float4 / uint2).
extern "C" __global__ void __launch_bounds__(256) tf_qv_f32_to_bf16(const float* __restrict__ src,
                                                                    __nv_bfloat16* __restrict__ dst,
                                                                    long long count) {
    const long long vecs = count >> 2;
    const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
    uint2* __restrict__ d2 = reinterpret_cast<uint2*>(dst);
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < vecs;
         i += (long long)gridDim.x * blockDim.x) {
        const float4 v = s4[i];
        d2[i] = make_uint2(bf2_pack(v.x, v.y), bf2_pack(v.z, v.w));
    }
    const long long tail = vecs << 2;
    for (long long i = tail + blockIdx.x * (long long)blockDim.x + threadIdx.x; i < count;
         i += (long long)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16_rn(src[i]);
    }
}

// Patch embedding plus the resampled position grid: x = bf16(acc + b) + bf16(sum_t pos[idx_t] * w_t).
extern "C" __global__ void __launch_bounds__(256) tf_qv_embed(const float* __restrict__ acc,
                                                              const __nv_bfloat16* __restrict__ bias,
                                                              const __nv_bfloat16* __restrict__ pos,
                                                              const int* __restrict__ idx,
                                                              const float* __restrict__ wts,
                                                              __nv_bfloat16* __restrict__ out, int D) {
    const long long row = blockIdx.x;
    const int i0 = idx[row * 4 + 0], i1 = idx[row * 4 + 1], i2 = idx[row * 4 + 2], i3 = idx[row * 4 + 3];
    const float w0 = wts[row * 4 + 0], w1 = wts[row * 4 + 1], w2 = wts[row * 4 + 2], w3 = wts[row * 4 + 3];
    const float* ar = acc + row * D;
    __nv_bfloat16* orow = out + row * D;
    const __nv_bfloat16* p0 = pos + (long long)i0 * D;
    const __nv_bfloat16* p1 = pos + (long long)i1 * D;
    const __nv_bfloat16* p2 = pos + (long long)i2 * D;
    const __nv_bfloat16* p3 = pos + (long long)i3 * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float h = rnd(ar[i] + bf(bias[i]));
        const float p = bf(p0[i]) * w0 + bf(p1[i]) * w1 + bf(p2[i]) * w2 + bf(p3[i]) * w3;
        orow[i] = __float2bfloat16_rn(h + rnd(p));
    }
}

// Patch embedding when cuBLASLt already fused patch_b into bf16 h: out = bf16(h + bf16(sum_t pos[idx_t] * w_t)).
extern "C" __global__ void __launch_bounds__(256) tf_qv_embed_bf16(const __nv_bfloat16* __restrict__ h_in,
                                                                   const __nv_bfloat16* __restrict__ pos,
                                                                   const int* __restrict__ idx,
                                                                   const float* __restrict__ wts,
                                                                   __nv_bfloat16* __restrict__ out, int D) {
    const long long row = blockIdx.x;
    const int i0 = idx[row * 4 + 0], i1 = idx[row * 4 + 1], i2 = idx[row * 4 + 2], i3 = idx[row * 4 + 3];
    const float w0 = wts[row * 4 + 0], w1 = wts[row * 4 + 1], w2 = wts[row * 4 + 2], w3 = wts[row * 4 + 3];
    const __nv_bfloat16* hr = h_in + row * D;
    __nv_bfloat16* orow = out + row * D;
    const __nv_bfloat16* p0 = pos + (long long)i0 * D;
    const __nv_bfloat16* p1 = pos + (long long)i1 * D;
    const __nv_bfloat16* p2 = pos + (long long)i2 * D;
    const __nv_bfloat16* p3 = pos + (long long)i3 * D;
    if ((D & 7) == 0) {
        const int Dv = D >> 3;
        const uint4* h4 = reinterpret_cast<const uint4*>(hr);
        const uint4* q0 = reinterpret_cast<const uint4*>(p0);
        const uint4* q1 = reinterpret_cast<const uint4*>(p1);
        const uint4* q2 = reinterpret_cast<const uint4*>(p2);
        const uint4* q3 = reinterpret_cast<const uint4*>(p3);
        uint4* o4 = reinterpret_cast<uint4*>(orow);
        for (int vi = threadIdx.x; vi < Dv; vi += blockDim.x) {
            const uint4 hv = h4[vi], a0 = q0[vi], a1 = q1[vi], a2 = q2[vi], a3 = q3[vi];
            const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
            const uint32_t u0[4] = {a0.x, a0.y, a0.z, a0.w};
            const uint32_t u1[4] = {a1.x, a1.y, a1.z, a1.w};
            const uint32_t u2[4] = {a2.x, a2.y, a2.z, a2.w};
            const uint32_t u3[4] = {a3.x, a3.y, a3.z, a3.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float hlo = __uint_as_float(hw[k] << 16);
                const float hhi = __uint_as_float(hw[k] & 0xFFFF0000u);
                const float plo = __uint_as_float(u0[k] << 16) * w0 + __uint_as_float(u1[k] << 16) * w1 +
                                  __uint_as_float(u2[k] << 16) * w2 + __uint_as_float(u3[k] << 16) * w3;
                const float phi = __uint_as_float(u0[k] & 0xFFFF0000u) * w0 + __uint_as_float(u1[k] & 0xFFFF0000u) * w1 +
                                  __uint_as_float(u2[k] & 0xFFFF0000u) * w2 + __uint_as_float(u3[k] & 0xFFFF0000u) * w3;
                ow[k] = bf2_pack(hlo + rnd(plo), hhi + rnd(phi));
            }
            o4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float p = bf(p0[i]) * w0 + bf(p1[i]) * w1 + bf(p2[i]) * w2 + bf(p3[i]) * w3;
        orow[i] = __float2bfloat16_rn(bf(hr[i]) + rnd(p));
    }
}

// Single-pass register-cached LayerNorm for D <= 2048 (D % 8 == 0), fallback for arbitrary D; one block per row.
extern "C" __global__ void __launch_bounds__(256) tf_qv_layernorm(const __nv_bfloat16* __restrict__ x,
                                                                  const __nv_bfloat16* __restrict__ w,
                                                                  const __nv_bfloat16* __restrict__ b,
                                                                  __nv_bfloat16* __restrict__ y, int D, float eps) {
    __shared__ float part_s[8];
    __shared__ float part_q[8];
    const long long row = blockIdx.x;
    const __nv_bfloat16* xr = x + row * D;
    __nv_bfloat16* yr = y + row * D;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;

    if ((D & 7) == 0 && D <= 2048 && blockDim.x == 256) {
        // 256 threads x 8 bf16 = 2048 elems -> at most ONE uint4 per thread! Zero register pressure, single global read.
        const int Dv = D >> 3;
        const bool active = threadIdx.x < Dv;
        float vals[8];
        float s = 0.0f;
        if (active) {
            const uint4 raw = reinterpret_cast<const uint4*>(xr)[threadIdx.x];
            vals[0] = __uint_as_float(raw.x << 16);        vals[1] = __uint_as_float(raw.x & 0xFFFF0000u);
            vals[2] = __uint_as_float(raw.y << 16);        vals[3] = __uint_as_float(raw.y & 0xFFFF0000u);
            vals[4] = __uint_as_float(raw.z << 16);        vals[5] = __uint_as_float(raw.z & 0xFFFF0000u);
            vals[6] = __uint_as_float(raw.w << 16);        vals[7] = __uint_as_float(raw.w & 0xFFFF0000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) s += vals[k];
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) part_s[warp] = s;
        __syncthreads();
        float mean = 0.0f;
        for (int i = 0; i < warps; ++i) mean += part_s[i];
        mean /= static_cast<float>(D);

        float v = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = vals[k] - mean;
                vals[k] = d;
                v += d * d;
            }
        }
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part_q[warp] = v;
        __syncthreads();
        float var = 0.0f;
        for (int i = 0; i < warps; ++i) var += part_q[i];
        const float r = rsqrtf(var / static_cast<float>(D) + eps);

        if (active) {
            const uint4 wv = reinterpret_cast<const uint4*>(w)[threadIdx.x];
            const uint4 bv = reinterpret_cast<const uint4*>(b)[threadIdx.x];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y0 = vals[2 * k] * r * __uint_as_float(ww[k] << 16) + __uint_as_float(bw[k] << 16);
                const float y1 = vals[2 * k + 1] * r * __uint_as_float(ww[k] & 0xFFFF0000u) +
                                 __uint_as_float(bw[k] & 0xFFFF0000u);
                ow[k] = bf2_pack(y0, y1);
            }
            reinterpret_cast<uint4*>(yr)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += bf(xr[i]);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part_s[warp] = s;
    __syncthreads();
    float mean = 0.0f;
    for (int i = 0; i < warps; ++i) mean += part_s[i];
    mean /= static_cast<float>(D);
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = bf(xr[i]) - mean;
        v += d * d;
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part_q[warp] = v;
    __syncthreads();
    float var = 0.0f;
    for (int i = 0; i < warps; ++i) var += part_q[i];
    const float r = rsqrtf(var / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        yr[i] = __float2bfloat16_rn((bf(xr[i]) - mean) * r * bf(w[i]) + bf(b[i]));
}

// Legacy FP32-acc QKV + axial 2-D rotary (paired half, __sincosf).
extern "C" __global__ void __launch_bounds__(128) tf_qv_qkv_rope(const float* __restrict__ acc,
                                                                 const __nv_bfloat16* __restrict__ bias,
                                                                 const int* __restrict__ hw,
                                                                 const float* __restrict__ inv,
                                                                 __nv_bfloat16* __restrict__ q,
                                                                 __nv_bfloat16* __restrict__ k,
                                                                 __nv_bfloat16* __restrict__ v, int rows, int heads,
                                                                 int hd) {
    const long long row = blockIdx.x;
    const int head = blockIdx.y;
    const int D = heads * hd;
    const int half = hd >> 1, quarter = hd >> 2;
    const float ph = static_cast<float>(hw[row * 2]), pw = static_cast<float>(hw[row * 2 + 1]);
    const float* a = acc + row * 3 * D;
    const long long o = (static_cast<long long>(head) * rows + row) * hd;
    for (int j = threadIdx.x; j < half; j += blockDim.x) {
        const int c = head * hd + j;
        const int pc = c + half;
        const float ang = j < quarter ? ph * inv[j] : pw * inv[j - quarter];
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float q0 = rnd(a[c] + bf(bias[c])), q1 = rnd(a[pc] + bf(bias[pc]));
        const float k0 = rnd(a[D + c] + bf(bias[D + c])), k1 = rnd(a[D + pc] + bf(bias[D + pc]));
        q[o + j] = __float2bfloat16_rn(q0 * cs - q1 * sn);
        q[o + j + half] = __float2bfloat16_rn(q1 * cs + q0 * sn);
        k[o + j] = __float2bfloat16_rn(k0 * cs - k1 * sn);
        k[o + j + half] = __float2bfloat16_rn(k1 * cs + k0 * sn);
        v[o + j] = __float2bfloat16_rn(a[2 * D + c] + bf(bias[2 * D + c]));
        v[o + j + half] = __float2bfloat16_rn(a[2 * D + pc] + bf(bias[2 * D + pc]));
    }
}

// Fast vectorized BF16 QKV (bias already fused in cuBLASLt) + axial 2-D rotary: 4 rows per 128-thread CTA (1 warp/row).
extern "C" __global__ void __launch_bounds__(128) tf_qv_qkv_rope_bf16(const __nv_bfloat16* __restrict__ qkv,
                                                                      const int* __restrict__ hw,
                                                                      const float* __restrict__ inv,
                                                                      __nv_bfloat16* __restrict__ q,
                                                                      __nv_bfloat16* __restrict__ k,
                                                                      __nv_bfloat16* __restrict__ v, int rows,
                                                                      int heads, int hd) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long row = static_cast<long long>(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int head = blockIdx.y;
    const int D = heads * hd;
    const int half = hd >> 1, quarter = hd >> 2;
    const float ph = static_cast<float>(hw[row * 2]), pw = static_cast<float>(hw[row * 2 + 1]);
    const __nv_bfloat16* a = qkv + row * 3 * D + head * hd;
    const long long o = (static_cast<long long>(head) * rows + row) * hd;
    if (hd == 72 || hd == 64) {
        const int pairs = half >> 1;  // 18 for HD=72, 16 for HD=64
        const int vvecs = hd >> 3;    // 9 for HD=72, 8 for HD=64
        if (lane < pairs) {
            const int j0 = lane << 1;
            const float coord = (j0 < quarter) ? ph : pw;
            const int inv_i = (j0 < quarter) ? j0 : (j0 - quarter);
            float sn0, cs0, sn1, cs1;
            __sincosf(coord * inv[inv_i], &sn0, &cs0);
            __sincosf(coord * inv[inv_i + 1], &sn1, &cs1);
            const uint32_t qlo = *reinterpret_cast<const uint32_t*>(a + j0);
            const uint32_t qhi = *reinterpret_cast<const uint32_t*>(a + j0 + half);
            const uint32_t klo = *reinterpret_cast<const uint32_t*>(a + D + j0);
            const uint32_t khi = *reinterpret_cast<const uint32_t*>(a + D + j0 + half);
            const float q0a = __uint_as_float(qlo << 16), q0b = __uint_as_float(qlo & 0xFFFF0000u);
            const float q1a = __uint_as_float(qhi << 16), q1b = __uint_as_float(qhi & 0xFFFF0000u);
            const float k0a = __uint_as_float(klo << 16), k0b = __uint_as_float(klo & 0xFFFF0000u);
            const float k1a = __uint_as_float(khi << 16), k1b = __uint_as_float(khi & 0xFFFF0000u);
            *reinterpret_cast<uint32_t*>(q + o + j0) = bf2_pack(q0a * cs0 - q1a * sn0, q0b * cs1 - q1b * sn1);
            *reinterpret_cast<uint32_t*>(q + o + j0 + half) = bf2_pack(q1a * cs0 + q0a * sn0, q1b * cs1 + q0b * sn1);
            *reinterpret_cast<uint32_t*>(k + o + j0) = bf2_pack(k0a * cs0 - k1a * sn0, k0b * cs1 - k1b * sn1);
            *reinterpret_cast<uint32_t*>(k + o + j0 + half) = bf2_pack(k1a * cs0 + k0a * sn0, k1b * cs1 + k0b * sn1);
        } else if (lane < pairs + vvecs) {
            const int vi = lane - pairs;
            reinterpret_cast<uint4*>(v + o)[vi] = reinterpret_cast<const uint4*>(a + 2 * D)[vi];
        }
        return;
    }
    for (int j = lane; j < half; j += 32) {
        const float ang = j < quarter ? ph * inv[j] : pw * inv[j - quarter];
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        const float q0 = bf(a[j]), q1 = bf(a[j + half]);
        const float k0 = bf(a[D + j]), k1 = bf(a[D + j + half]);
        q[o + j] = __float2bfloat16_rn(q0 * cs - q1 * sn);
        q[o + j + half] = __float2bfloat16_rn(q1 * cs + q0 * sn);
        k[o + j] = __float2bfloat16_rn(k0 * cs - k1 * sn);
        k[o + j + half] = __float2bfloat16_rn(k1 * cs + k0 * sn);
        v[o + j] = a[2 * D + j];
        v[o + j + half] = a[2 * D + j + half];
    }
}

// V16.6 fused all-heads BF16 QKV + axial 2-D rotary: 1 warp/row across all heads (16x fewer __sincosf SFU ops,
// contiguous L1/L2 reads across 144B head boundaries, optional qkv_stride=80 32B-aligned padding & strip row_off).
extern "C" __global__ void __launch_bounds__(128)
    tf_qv_qkv_rope_bf16_v2(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                           const float* __restrict__ inv, __nv_bfloat16* __restrict__ q,
                           __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v, int sub_rows, int out_rows,
                           int row_off, int heads, int hd, int qkv_stride) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long r = static_cast<long long>(blockIdx.x) * 4 + warp;
    if (r >= sub_rows) return;
    const int D = heads * hd;
    const int half = hd >> 1, quarter = hd >> 2;
    const float ph = static_cast<float>(hw[r * 2]), pw = static_cast<float>(hw[r * 2 + 1]);
    const __nv_bfloat16* row_qkv = qkv + r * 3 * D;
    const long long dst_r = static_cast<long long>(row_off) + r;

    if (hd == 72 || hd == 64) {
        const int pairs = half >> 1;  // 18 for HD=72, 16 for HD=64
        const int vvecs = hd >> 3;    // 9 for HD=72, 8 for HD=64
        float sn0 = 0.0f, cs0 = 1.0f, sn1 = 0.0f, cs1 = 1.0f;
        if (lane < pairs) {
            const int j0 = lane << 1;
            const float coord = (j0 < quarter) ? ph : pw;
            const int inv_i = (j0 < quarter) ? j0 : (j0 - quarter);
            __sincosf(coord * inv[inv_i], &sn0, &cs0);
            __sincosf(coord * inv[inv_i + 1], &sn1, &cs1);
        }
        const bool do_pad = (qkv_stride == 80 && hd == 72);
        const int pad_lane = lane - (pairs + vvecs);  // 0, 1, 2 -> lanes 27, 28, 29 for HD=72
        for (int head = 0; head < heads; ++head) {
            const __nv_bfloat16* a = row_qkv + head * hd;
            const long long o = (static_cast<long long>(head) * out_rows + dst_r) * qkv_stride;
            if (lane < pairs) {
                const int j0 = lane << 1;
                const uint32_t qlo = *reinterpret_cast<const uint32_t*>(a + j0);
                const uint32_t qhi = *reinterpret_cast<const uint32_t*>(a + j0 + half);
                const uint32_t klo = *reinterpret_cast<const uint32_t*>(a + D + j0);
                const uint32_t khi = *reinterpret_cast<const uint32_t*>(a + D + j0 + half);
                const float q0a = __uint_as_float(qlo << 16), q0b = __uint_as_float(qlo & 0xFFFF0000u);
                const float q1a = __uint_as_float(qhi << 16), q1b = __uint_as_float(qhi & 0xFFFF0000u);
                const float k0a = __uint_as_float(klo << 16), k0b = __uint_as_float(klo & 0xFFFF0000u);
                const float k1a = __uint_as_float(khi << 16), k1b = __uint_as_float(khi & 0xFFFF0000u);
                *reinterpret_cast<uint32_t*>(q + o + j0) = bf2_pack(q0a * cs0 - q1a * sn0, q0b * cs1 - q1b * sn1);
                *reinterpret_cast<uint32_t*>(q + o + j0 + half) = bf2_pack(q1a * cs0 + q0a * sn0, q1b * cs1 + q0b * sn1);
                *reinterpret_cast<uint32_t*>(k + o + j0) = bf2_pack(k0a * cs0 - k1a * sn0, k0b * cs1 - k1b * sn1);
                *reinterpret_cast<uint32_t*>(k + o + j0 + half) = bf2_pack(k1a * cs0 + k0a * sn0, k1b * cs1 + k0b * sn1);
            } else if (lane < pairs + vvecs) {
                const int vi = lane - pairs;
                reinterpret_cast<uint4*>(v + o)[vi] = reinterpret_cast<const uint4*>(a + 2 * D)[vi];
            } else if (do_pad && pad_lane < 3) {
                __nv_bfloat16* dst = (pad_lane == 0) ? q : ((pad_lane == 1) ? k : v);
                *reinterpret_cast<uint4*>(dst + o + 72) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        return;
    }

    for (int head = 0; head < heads; ++head) {
        const __nv_bfloat16* a = row_qkv + head * hd;
        const long long o = (static_cast<long long>(head) * out_rows + dst_r) * qkv_stride;
        for (int j = lane; j < half; j += 32) {
            const float ang = j < quarter ? ph * inv[j] : pw * inv[j - quarter];
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            const float q0 = bf(a[j]), q1 = bf(a[j + half]);
            const float k0 = bf(a[D + j]), k1 = bf(a[D + j + half]);
            q[o + j] = __float2bfloat16_rn(q0 * cs - q1 * sn);
            q[o + j + half] = __float2bfloat16_rn(q1 * cs + q0 * sn);
            k[o + j] = __float2bfloat16_rn(k0 * cs - k1 * sn);
            k[o + j + half] = __float2bfloat16_rn(k1 * cs + k0 * sn);
            v[o + j] = a[2 * D + j];
            v[o + j + half] = a[2 * D + j + half];
        }
        for (int j = hd + lane; j < qkv_stride; j += 32) {
            q[o + j] = __float2bfloat16_rn(0.0f);
            k[o + j] = __float2bfloat16_rn(0.0f);
            v[o + j] = __float2bfloat16_rn(0.0f);
        }
    }
}

// ============================================================================
// Native sm_110a tcgen05 Flash Attention for Qwen-VL ViT (HD=72 and HD=64).
// M=128 query rows/CTA, BT=64 KV tile, 256 TMEM cols, <97 KiB SMEM -> 2 CTAs/SM!
// Single launch covers all batched images/video-pairs via TILES[tile_idx] = {s0, seg_len, q_off, 0}.
// ============================================================================
namespace qv_tc {

#if TF_QV_TC
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
    asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    uint32_t ok;
    do {
        asm volatile(
            "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
            : "=r"(ok)
            : "r"(b), "r"(parity)
            : "memory");
    } while (!ok);
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols)
                 : "memory");
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
        "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
          "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
          "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
          "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
        : "r"(t)
        : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void ld16(uint32_t t, uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15}, [%16];\n"
        : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
          "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
        : "r"(t)
        : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void st32(uint32_t t, const uint32_t (&v)[32]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(t),
        "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
        "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
        "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
        "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31])
        : "memory");
}
__device__ __forceinline__ void st16(uint32_t t, const uint32_t (&v)[16]) {
    asm volatile(
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, "
        "%15, %16};\n" ::"r"(t),
        "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
        "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
        : "memory");
}
__device__ __forceinline__ void mma_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
        "r"(a), "l"(b), "r"(idesc), "r"(acc)
        : "memory");
}
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e "
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(acc)
        : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
    asm volatile(
        "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e "
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(b)
        : "memory");
}
__device__ constexpr uint32_t idesc_bf16(uint32_t n, uint32_t b_major = 0) {
    return (1u << 4) | (1u << 7) | (1u << 10) | (b_major << 16) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc128_km(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) |
           (2ull << 61);
}
__device__ __forceinline__ uint64_t sdesc128_mn(uint32_t addr, uint32_t lbo = 8192u, uint32_t sbo = 1024u) {
    return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
           ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float texp(float x) { return ex2_approx(__fmul_rn(x, 1.4426950408889634f)); }
#endif

template <int HD>
__device__ __forceinline__ void fwd_impl(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                                         const __nv_bfloat16* __restrict__ V, __nv_bfloat16* __restrict__ OUT,
                                         const int4* __restrict__ TILES, int rows, int heads, float scale) {
#if TF_QV_TC
    constexpr int BT = 128;
    constexpr int HD_CHUNKS = (HD + 63) / 64;  // 2 for 72, 1 for 64
    constexpr int QK_KSTEPS = (HD + 15) / 16;  // 5 for 72, 4 for 64
    constexpr int PV_N = (HD + 15) & ~15;      // 80 for 72, 64 for 64
    constexpr int KS = 2;
    constexpr int VS = 2;
    constexpr int CHUNK_B = BT * 64 * 2;  // 16384 B per 128x64 bf16 chunk
    constexpr int K_STG = HD_CHUNKS * CHUNK_B;  // 32768 for 72, 16384 for 64
    constexpr int V_STG = K_STG;
    constexpr int P_BUF = 128 * BT * 2;   // 32768 B (2 chunks of 16384 B)
    constexpr int S_K = 0;
    constexpr int S_V = S_K + KS * K_STG;
    constexpr int S_P = S_V + VS * V_STG;
    constexpr int S_BAR = S_P + 2 * P_BUF;
    constexpr int NBAR = 1 + 2 * KS + 2 * VS + 8;  // 17 barriers

    // 512 TMEM columns (1 CTA/SM, full 224 regs/thread -> STACK:0, LOCAL:0, N=128 QK MMA, 2x fewer O rescales).
    constexpr uint32_t T_O = 0;     // 80 cols (72) or 64 cols (64)
    constexpr uint32_t T_S0 = 128;  // 128 cols
    constexpr uint32_t T_S1 = 256;  // 128 cols
    constexpr uint32_t T_Q = 384;   // 48 cols (holds up to 96 bf16)

    extern __shared__ __align__(128) unsigned char sm_f[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y;
    const int4 tile_desc = TILES[blockIdx.x];
    const int s0 = tile_desc.x;
    const int seg_len = tile_desc.y;
    const int q_off = tile_desc.z;
    const int ntiles = (seg_len + BT - 1) / BT;
    if (ntiles <= 0) return;

    const uint32_t base = su32(sm_f);
    const uint32_t b_qr = base + S_BAR;
    const uint32_t b_kf = b_qr + 8;
    const uint32_t b_ke = b_kf + 8 * KS;
    const uint32_t b_vf = b_ke + 8 * KS;
    const uint32_t b_ve = b_vf + 8 * VS;
    const uint32_t b_sf = b_ve + 8 * VS;
    const uint32_t b_se = b_sf + 16;
    const uint32_t b_pf = b_se + 16;
    const uint32_t b_or = b_pf + 16;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);

    if (tid == 0) {
        bar_init(b_qr, 4);
        for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
        for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_sf + 8 * i, 1);
            bar_init(b_se + 8 * i, 4);
            bar_init(b_pf + 8 * i, 4);
            bar_init(b_or + 8 * i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 8) tm_alloc(su32(slot), 512);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    const long long head_base = static_cast<long long>(head) * rows + s0;

    if (warp < 4) {
        const int qi = q_off + tid;
        const bool valid = qi < seg_len;
        const uint32_t lane_off = static_cast<uint32_t>(32 * warp) << 16;
        const uint32_t tO = tm + lane_off + T_O;
        const uint32_t tQ = tm + lane_off + T_Q;

        // Load Q[qi, 0..HD-1] directly into TMEM T_Q (16-byte aligned rows for both HD=64 and HD=72).
        {
            const __nv_bfloat16* qp = valid ? (Q + (head_base + qi) * HD) : nullptr;
            uint32_t v0[32];
            if (valid) {
#pragma unroll
                for (int g4 = 0; g4 < 8; ++g4) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + g4 * 8);
                    v0[4 * g4 + 0] = w.x; v0[4 * g4 + 1] = w.y; v0[4 * g4 + 2] = w.z; v0[4 * g4 + 3] = w.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) v0[i] = 0u;
            }
            st32(tQ, v0);
            if constexpr (HD == 72) {
                uint32_t v1[16];
                if (valid) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + 64);
                    v1[0] = w.x; v1[1] = w.y; v1[2] = w.z; v1[3] = w.w;
                } else {
                    v1[0] = v1[1] = v1[2] = v1[3] = 0u;
                }
#pragma unroll
                for (int i = 4; i < 16; ++i) v1[i] = 0u;
                st16(tQ + 32, v1);
            }
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_qr);
        }

        const float scale_log2 = scale * 1.4426950408889634f;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        for (int tile = 0; tile < ntiles; ++tile) {
            const int sb = tile & 1;
            const uint32_t tS = tm + lane_off + (sb ? T_S1 : T_S0);
            bar_wait(b_sf + 8 * sb, (tile >> 1) & 1);
            tc_after();
            // Load 128 scores directly into 4x32 register bank (reused in-place as float s[4][32], zero extra regs).
            uint32_t raw[4][32];
            ld32(tS + 0, raw[0]);
            ld32(tS + 32, raw[1]);
            ld32(tS + 64, raw[2]);
            ld32(tS + 96, raw[3]);
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_se + 8 * sb);

            const int rem = min(BT, seg_len - tile * BT);
            float tm_max = -INFINITY;
            if (rem == BT) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = __fmul_rn(__uint_as_float(raw[q][i]), scale_log2);
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = (q * 32 + i < rem) ? __fmul_rn(__uint_as_float(raw[q][i]), scale_log2)
                                                            : -INFINITY;
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            }
            const float next_m = fmaxf(m_run, tm_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(m_run, next_m));
            float sum_p = 0.0f;
            // Write P[128, 128] into two 128x64 swizzled chunks (chunk 0: cols 0..63, chunk 1: cols 64..127).
            unsigned char* p_base = sm_f + S_P + sb * P_BUF + tid * 128;
#pragma unroll
            for (int chk = 0; chk < 2; ++chk) {
                unsigned char* p_row = p_base + chk * CHUNK_B;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const int q = chk * 2 + (c >> 2);
                    const int b0 = (c & 3) * 8;
                    uint32_t w[4];
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const float p0 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair]), next_m));
                        const float p1 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair + 1]), next_m));
                        sum_p = __fadd_rn(__fadd_rn(sum_p, p0), p1);
                        w[pair] = bf2_pack(p0, p1);
                    }
                    *reinterpret_cast<uint4*>(p_row + ((c ^ (tid & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }
            l_run = __fmaf_rn(l_run, alpha, sum_p);
            m_run = next_m;

            if (tile > 0) {
                const int pb = (tile - 1) & 1;
                bar_wait(b_or + 8 * pb, ((tile - 1) >> 1) & 1);
                tc_after();
                if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                    for (int c = 0; c < 2; ++c) {
                        uint32_t ov[32];
                        ld32(tO + 32 * c, ov);
#pragma unroll
                        for (int i = 0; i < 32; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st32(tO + 32 * c, ov);
                    }
                    if constexpr (HD == 72) {
                        uint32_t ov[16];
                        ld16(tO + 64, ov);
#pragma unroll
                        for (int i = 0; i < 16; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st16(tO + 64, ov);
                    }
                    st_wait();
                }
                tc_before();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_pf + 8 * sb);
        }

        // Epilogue: normalize O / l_run and write [s0 + qi, head, 0..HD-1] via 16-byte uint4 stores.
        {
            const int lb = (ntiles - 1) & 1;
            bar_wait(b_or + 8 * lb, ((ntiles - 1) >> 1) & 1);
            tc_after();
            const float inv_l = 1.0f / l_run;
            __nv_bfloat16* out_row = OUT + (static_cast<long long>(s0 + qi) * heads + head) * HD;
            for (int c = 0; c < 2; ++c) {
                uint32_t ov[32];
                ld32(tO + 32 * c, ov);
                if (valid) {
#pragma unroll
                    for (int g4 = 0; g4 < 4; ++g4) {
                        uint32_t w[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int idx = 8 * g4 + 2 * p;
                            w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[idx]), inv_l),
                                            __fmul_rn(__uint_as_float(ov[idx + 1]), inv_l));
                        }
                        *reinterpret_cast<uint4*>(out_row + 32 * c + 8 * g4) = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
            }
            if constexpr (HD == 72) {
                uint32_t ov[16];
                ld16(tO + 64, ov);
                if (valid) {
                    uint32_t w[4];
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[2 * p]), inv_l),
                                        __fmul_rn(__uint_as_float(ov[2 * p + 1]), inv_l));
                    }
                    *reinterpret_cast<uint4*>(out_row + 64) = make_uint4(w[0], w[1], w[2], w[3]);
                }
            }
        }
    } else if (warp < 8) {
        // 4 async loader warps: each warp loads 32 rows of K or V per BT=128 tile via 16-byte cp.async.cg.
        const int lw = warp - 4;
        const int r_in_4 = lane >> 3;  // 0..3
        const int col8 = lane & 7;     // 0..7
        const __nv_bfloat16* kbase = K + head_base * HD;
        const __nv_bfloat16* vbase = V + head_base * HD;

        auto issue_kv = [&](const __nv_bfloat16* src_base, uint32_t dst_stage, int tile_idx) {
            const int row0 = tile_idx * BT + lw * 32;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int n = lw * 32 + step * 4 + r_in_4;
                const int kv_i = row0 + step * 4 + r_in_4;
                const bool ok = kv_i < seg_len;
                const __nv_bfloat16* rp = src_base + static_cast<long long>(ok ? kv_i : 0) * HD;
                cp16z(dst_stage + n * 128 + ((col8 ^ (n & 7)) << 4), rp + col8 * 8, ok);
                if constexpr (HD == 72) {
                    if (col8 < 2) {
                        cp16z(dst_stage + CHUNK_B + n * 128 + ((col8 ^ (n & 7)) << 4), rp + 64, ok && (col8 == 0));
                    }
                }
            }
            cp_commit();
        };

        bar_wait(b_ke + 0, 1);
        issue_kv(kbase, base + S_K, 0);
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS;
            const int v_slot = tile % VS;
            bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
            issue_kv(vbase, base + S_V + v_slot * V_STG, tile);
            cp_wait1();
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

            if (tile + 1 < ntiles) {
                const int nt = tile + 1;
                const int nk_slot = nt % KS;
                bar_wait(b_ke + 8 * nk_slot, ((nt / KS) & 1) ^ 1);
                issue_kv(kbase, base + S_K + nk_slot * K_STG, nt);
                cp_wait1();
            } else {
                cp_wait0();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
        }
    } else {
        // Warp 8: dedicated tcgen05 MMA warp (M=128, N=128 for QK; M=128, N=PV_N for PV).
        const uint32_t id_qk = idesc_bf16(BT, 0);
        const uint32_t id_pv = idesc_bf16(PV_N, 1);
        bar_wait(b_qr, 0);
        tc_after();
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS, sb = tile & 1;
            bar_wait(b_se + 8 * sb, ((tile >> 1) & 1) ^ 1);
            bar_wait(b_kf + 8 * k_slot, (tile / KS) & 1);
            tc_after();
            const uint32_t tS = tm + (sb ? T_S1 : T_S0);
            const uint32_t ks_addr = base + S_K + k_slot * K_STG;
#pragma unroll
            for (int k = 0; k < QK_KSTEPS; ++k) {
                mma_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * CHUNK_B + (k & 3) * 32), id_qk,
                      k > 0 ? 1u : 0u);
            }
            commit_e(b_ke + 8 * k_slot);
            commit_e(b_sf + 8 * sb);

            if (tile > 0) {
                const int ptile = tile - 1;
                const int pb = ptile & 1, v_slot = ptile % VS;
                bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
                bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
                tc_after();
                const uint32_t p_addr = base + S_P + pb * P_BUF;
                const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
                for (int k = 0; k < BT / 16; ++k) {
                    mma_s(tm + T_O, sdesc128_km(p_addr + (k >> 2) * CHUNK_B + (k & 3) * 32),
                          sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u), id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_ve + 8 * v_slot);
                commit_e(b_or + 8 * pb);
            }
        }
        {
            const int ptile = ntiles - 1;
            const int pb = ptile & 1, v_slot = ptile % VS;
            bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
            bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
            tc_after();
            const uint32_t p_addr = base + S_P + pb * P_BUF;
            const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
            for (int k = 0; k < BT / 16; ++k) {
                mma_s(tm + T_O, sdesc128_km(p_addr + (k >> 2) * CHUNK_B + (k & 3) * 32),
                      sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u), id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
            }
            commit_e(b_ve + 8 * v_slot);
            commit_e(b_or + 8 * pb);
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 8) tm_dealloc(tm, 512);
#else
    __trap();
#endif
}

}  // namespace qv_tc

extern "C" __global__ void __launch_bounds__(288, 1)
    tf_qv_attention72_tc(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                         const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                         const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_tc::fwd_impl<72>(q, k, v, out, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(288, 1)
    tf_qv_attention64_tc(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                         const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                         const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_tc::fwd_impl<64>(q, k, v, out, tiles, rows, heads, scale);
}

// ============================================================================
// V16.6 sm_110a tcgen05 Flash Attention V2 (HD=72 & HD=64):
// - 256 TMEM cols (T_O=0, T_S0=80, T_S1=144, T_Q=208) + BT=64 + <=96.25 KiB SMEM + 224 threads (7 warps) -> 2 CTAs/SM!
// - Padded Q/K/V row stride HD_STRIDE=80 (160B, 32B sector-aligned) + 0-bank-conflict chunk-1 loader!
// - Optional fused MXFP8 epilogue (OUT_MX8=true): writes per-head 32-aligned E4M3 [rows, heads*hd_pad] + swizzled UE8M0,
//   eliminating standalone tf_qv_quant_mxfp8 on attention output!
// ============================================================================
namespace qv_tc_v2 {

#if TF_QV_TC
using namespace qv_tc;

__device__ __forceinline__ size_t sf_swizzle_off(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

// Quantize 32 FP32 values (already multiplied by inv_l) held in one thread's registers -> 32 E4M3 bytes (2 x uint4) + 1 UE8M0 scale.
__device__ __forceinline__ uint8_t quant32_to_e4m3(const uint32_t (&ov)[32], float inv_l, uint4& out0, uint4& out1) {
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float v = __fmul_rn(__uint_as_float(ov[i]), inv_l);
        f[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    uint32_t e = 127u;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
    }
    uint32_t w[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint16_t p0 = static_cast<uint16_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(f[4 * g + 0] * inv_scale, f[4 * g + 1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p1 = static_cast<uint16_t>(
            __nv_cvt_float2_to_fp8x2(make_float2(f[4 * g + 2] * inv_scale, f[4 * g + 3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        w[g] = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
    }
    out0 = make_uint4(w[0], w[1], w[2], w[3]);
    out1 = make_uint4(w[4], w[5], w[6], w[7]);
    return static_cast<uint8_t>(e);
}

// Quantize 8 tail FP32 values (cols 64..71) + 24 zeros -> 32 E4M3 bytes (2 x uint4) + 1 UE8M0 scale.
__device__ __forceinline__ uint8_t quant8_pad32_to_e4m3(const uint32_t (&ov)[16], float inv_l, uint4& out0, uint4& out1) {
    float f[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float v = __fmul_rn(__uint_as_float(ov[i]), inv_l);
        f[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    uint32_t e = 127u;
    float inv_scale = 1.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        if (e < 1u) e = 1u;
        if (e > 254u) e = 254u;
        inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
    }
    const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
    out0 = make_uint4(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                      static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16), 0u, 0u);
    out1 = make_uint4(0u, 0u, 0u, 0u);
    return static_cast<uint8_t>(e);
}
#endif

template <int HD, bool OUT_MX8>
__device__ __forceinline__ void fwd_impl_v2(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
                                            const __nv_bfloat16* __restrict__ V, void* __restrict__ OUT,
                                            uint8_t* __restrict__ OUT_SF, const int4* __restrict__ TILES, int rows,
                                            int heads, float scale) {
#if TF_QV_TC
    constexpr int BT = 64;
    constexpr int HD_STRIDE = (HD == 72) ? 80 : 64;  // 160B (5x32B sectors) for 72, 128B for 64
    constexpr int HD_CHUNKS = (HD + 63) / 64;        // 2 for 72, 1 for 64
    constexpr int QK_KSTEPS = (HD + 15) / 16;        // 5 for 72, 4 for 64
    constexpr int PV_N = (HD + 15) & ~15;            // 80 for 72, 64 for 64
    constexpr int HD_MX_PAD = (HD == 72) ? 96 : 64;  // per-head 32-aligned cols for fused MXFP8 epilogue
    constexpr int KS = 2;
    constexpr int VS = 2;
    constexpr int CHUNK_B = BT * 64 * 2;             // 8192 B per 64x64 bf16 chunk
    constexpr int K_STG = HD_CHUNKS * CHUNK_B;       // 16384 B for 72, 8192 B for 64
    constexpr int V_STG = K_STG;
    constexpr int P_BUF = 128 * BT * 2;              // 16384 B (one 128x64 swizzled chunk)
    constexpr int S_K = 0;
    constexpr int S_V = S_K + KS * K_STG;
    constexpr int S_P = S_V + VS * V_STG;
    constexpr int S_BAR = S_P + 2 * P_BUF;           // 98304 B for 72 (96 KiB), 65536 B for 64 (64 KiB)
    constexpr int NBAR = 1 + 2 * KS + 2 * VS + 8;    // 17 barriers

    // 256 TMEM columns -> 2 CTAs/SM! (512 cols/SM total on sm_110a)
    constexpr uint32_t T_O = 0;     // 80 cols (72) or 64 cols (64)
    constexpr uint32_t T_S0 = 80;   // 64 cols (80..143)
    constexpr uint32_t T_S1 = 144;  // 64 cols (144..207)
    constexpr uint32_t T_Q = 208;   // 48 cols (208..255, holds up to 96 bf16)

    extern __shared__ __align__(128) unsigned char sm_f[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y;
    const int4 tile_desc = TILES[blockIdx.x];
    const int s0 = tile_desc.x;
    const int seg_len = tile_desc.y;
    const int q_off = tile_desc.z;
    const int ntiles = (seg_len + BT - 1) / BT;
    if (ntiles <= 0) return;

    const uint32_t base = su32(sm_f);
    const uint32_t b_qr = base + S_BAR;
    const uint32_t b_kf = b_qr + 8;
    const uint32_t b_ke = b_kf + 8 * KS;
    const uint32_t b_vf = b_ke + 8 * KS;
    const uint32_t b_ve = b_vf + 8 * VS;
    const uint32_t b_sf = b_ve + 8 * VS;
    const uint32_t b_se = b_sf + 16;
    const uint32_t b_pf = b_se + 16;
    const uint32_t b_or = b_pf + 16;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);

    if (tid == 0) {
        bar_init(b_qr, 4);
        for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 2); bar_init(b_ke + 8 * i, 1); }
        for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 2); bar_init(b_ve + 8 * i, 1); }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_sf + 8 * i, 1);
            bar_init(b_se + 8 * i, 4);
            bar_init(b_pf + 8 * i, 4);
            bar_init(b_or + 8 * i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 6) tm_alloc(su32(slot), 256);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    const long long head_base = static_cast<long long>(head) * rows + s0;

    if (warp < 4) {
        const int qi = q_off + tid;
        const bool valid = qi < seg_len;
        const uint32_t lane_off = static_cast<uint32_t>(32 * warp) << 16;
        const uint32_t tO = tm + lane_off + T_O;
        const uint32_t tQ = tm + lane_off + T_Q;

        // Load Q[qi, 0..HD-1] (32B-aligned HD_STRIDE rows) into TMEM T_Q.
        {
            const __nv_bfloat16* qp = valid ? (Q + (head_base + qi) * HD_STRIDE) : nullptr;
            uint32_t v0[32];
            if (valid) {
#pragma unroll
                for (int g4 = 0; g4 < 8; ++g4) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + g4 * 8);
                    v0[4 * g4 + 0] = w.x; v0[4 * g4 + 1] = w.y; v0[4 * g4 + 2] = w.z; v0[4 * g4 + 3] = w.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) v0[i] = 0u;
            }
            st32(tQ, v0);
            if constexpr (HD == 72) {
                uint32_t v1[16];
                if (valid) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + 64);
                    v1[0] = w.x; v1[1] = w.y; v1[2] = w.z; v1[3] = w.w;
                } else {
                    v1[0] = v1[1] = v1[2] = v1[3] = 0u;
                }
#pragma unroll
                for (int i = 4; i < 16; ++i) v1[i] = 0u;
                st16(tQ + 32, v1);
            }
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_qr);
        }

        const float scale_log2 = scale * 1.4426950408889634f;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        for (int tile = 0; tile < ntiles; ++tile) {
            const int sb = tile & 1;
            const uint32_t tS = tm + lane_off + (sb ? T_S1 : T_S0);
            bar_wait(b_sf + 8 * sb, (tile >> 1) & 1);
            tc_after();
            // Load 64 scores into 2x32 register bank (halved reg footprint vs BT=128 -> 0 spills at 2 CTAs/SM!).
            uint32_t raw[2][32];
            ld32(tS + 0, raw[0]);
            ld32(tS + 32, raw[1]);
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_se + 8 * sb);

            const int rem = min(BT, seg_len - tile * BT);
            float tm_max = -INFINITY;
            if (rem == BT) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = __fmul_rn(__uint_as_float(raw[q][i]), scale_log2);
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = (q * 32 + i < rem) ? __fmul_rn(__uint_as_float(raw[q][i]), scale_log2)
                                                            : -INFINITY;
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            }
            const float next_m = fmaxf(m_run, tm_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(m_run, next_m));
            float sum_p = 0.0f;
            // Write P[128, 64] into one 128x64 swizzled chunk (16384 B).
            unsigned char* p_row = sm_f + S_P + sb * P_BUF + tid * 128;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int q = c >> 2;
                const int b0 = (c & 3) * 8;
                uint32_t w[4];
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const float p0 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair]), next_m));
                    const float p1 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair + 1]), next_m));
                    sum_p = __fadd_rn(__fadd_rn(sum_p, p0), p1);
                    w[pair] = bf2_pack(p0, p1);
                }
                *reinterpret_cast<uint4*>(p_row + ((c ^ (tid & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
            }
            l_run = __fmaf_rn(l_run, alpha, sum_p);
            m_run = next_m;

            if (tile > 0) {
                const int pb = (tile - 1) & 1;
                bar_wait(b_or + 8 * pb, ((tile - 1) >> 1) & 1);
                tc_after();
                if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                    for (int c = 0; c < 2; ++c) {
                        uint32_t ov[32];
                        ld32(tO + 32 * c, ov);
#pragma unroll
                        for (int i = 0; i < 32; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st32(tO + 32 * c, ov);
                    }
                    if constexpr (HD == 72) {
                        uint32_t ov[16];
                        ld16(tO + 64, ov);
#pragma unroll
                        for (int i = 0; i < 16; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st16(tO + 64, ov);
                    }
                    st_wait();
                }
                tc_before();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_pf + 8 * sb);
        }

        // Epilogue: normalize O / l_run -> either BF16 [rows, heads*HD] or fused MXFP8 [rows, heads*HD_MX_PAD] + swizzled UE8M0.
        {
            const int lb = (ntiles - 1) & 1;
            bar_wait(b_or + 8 * lb, ((ntiles - 1) >> 1) & 1);
            tc_after();
            const float inv_l = 1.0f / l_run;
            if constexpr (!OUT_MX8) {
                __nv_bfloat16* out_row =
                    reinterpret_cast<__nv_bfloat16*>(OUT) + (static_cast<long long>(s0 + qi) * heads + head) * HD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
#pragma unroll
                        for (int g4 = 0; g4 < 4; ++g4) {
                            uint32_t w[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int idx = 8 * g4 + 2 * p;
                                w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[idx]), inv_l),
                                                __fmul_rn(__uint_as_float(ov[idx + 1]), inv_l));
                            }
                            *reinterpret_cast<uint4*>(out_row + 32 * c + 8 * g4) = make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint32_t w[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[2 * p]), inv_l),
                                            __fmul_rn(__uint_as_float(ov[2 * p + 1]), inv_l));
                        }
                        *reinterpret_cast<uint4*>(out_row + 64) = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
            } else {
                const int k_pad = ((heads * HD_MX_PAD) + 127) & ~127;
                const int cp = k_pad >> 5;
                const int rp = (rows + 127) & ~127;
                const int blk_per_head = HD_MX_PAD >> 5;  // 3 for 72, 2 for 64
                const long long grow = static_cast<long long>(s0 + qi);
                uint8_t* out_q_row = reinterpret_cast<uint8_t*>(OUT) + grow * k_pad + head * HD_MX_PAD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 0) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 16) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + c, cp)] = sf;
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant8_pad32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 64) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 80) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + 2, cp)] = sf;
                    }
                }
                // Fill swizzled UE8M0 padding rows [rows..rp-1] once from the final tile of the final segment.
                if (s0 + seg_len == rows && q_off + 128 >= seg_len) {
                    const int pad_row = rows + tid;
                    if (pad_row < rp) {
#pragma unroll
                        for (int b = 0; b < blk_per_head; ++b) {
                            OUT_SF[sf_swizzle_off(pad_row, head * blk_per_head + b, cp)] = 127u;
                        }
                    }
                }
            }
        }
    } else if (warp < 6) {
        // 2 async loader warps (warps 4..5): each warp loads 32 rows of K or V per BT=64 tile via 16B cp.async.cg.
        const int lw = warp - 4;
        const int r_in_4 = lane >> 3;  // 0..3
        const int col8 = lane & 7;     // 0..7
        const int qw = lane >> 3;
        const int in_qw = lane & 7;
        // Zero-bank-conflict quarter-warp mapping for chunk 1 (cols 64..79): qw 0,2 -> even rows, qw 1,3 -> odd rows!
        const int r16 = (qw >> 1) * 8 + ((in_qw >> 1) * 2) + (qw & 1);
        const int c2 = lane & 1;
        const __nv_bfloat16* kbase = K + head_base * HD_STRIDE;
        const __nv_bfloat16* vbase = V + head_base * HD_STRIDE;

        auto issue_kv = [&](const __nv_bfloat16* src_base, uint32_t dst_stage, int tile_idx) {
            const int row0 = tile_idx * BT + lw * 32;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int n = lw * 32 + step * 4 + r_in_4;
                const int kv_i = row0 + step * 4 + r_in_4;
                const bool ok = kv_i < seg_len;
                const __nv_bfloat16* rp = src_base + static_cast<long long>(ok ? kv_i : 0) * HD_STRIDE;
                cp16z(dst_stage + n * 128 + ((col8 ^ (n & 7)) << 4), rp + col8 * 8, ok);
            }
            if constexpr (HD == 72) {
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int n = lw * 32 + step * 16 + r16;
                    const int kv_i = row0 + step * 16 + r16;
                    const bool ok = kv_i < seg_len;
                    const __nv_bfloat16* rp = src_base + static_cast<long long>(ok ? kv_i : 0) * HD_STRIDE;
                    cp16z(dst_stage + CHUNK_B + n * 128 + ((c2 ^ (n & 7)) << 4), rp + 64 + c2 * 8, ok);
                }
            }
            cp_commit();
        };

        bar_wait(b_ke + 0, 1);
        issue_kv(kbase, base + S_K, 0);
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS;
            const int v_slot = tile % VS;
            bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
            issue_kv(vbase, base + S_V + v_slot * V_STG, tile);
            cp_wait1();
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

            if (tile + 1 < ntiles) {
                const int nt = tile + 1;
                const int nk_slot = nt % KS;
                bar_wait(b_ke + 8 * nk_slot, ((nt / KS) & 1) ^ 1);
                issue_kv(kbase, base + S_K + nk_slot * K_STG, nt);
                cp_wait1();
            } else {
                cp_wait0();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
        }
    } else {
        // Warp 6: dedicated tcgen05 MMA warp (M=128, N=64 for QK; M=128, N=PV_N for PV).
        const uint32_t id_qk = idesc_bf16(BT, 0);
        const uint32_t id_pv = idesc_bf16(PV_N, 1);
        bar_wait(b_qr, 0);
        tc_after();
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS, sb = tile & 1;
            bar_wait(b_se + 8 * sb, ((tile >> 1) & 1) ^ 1);
            bar_wait(b_kf + 8 * k_slot, (tile / KS) & 1);
            tc_after();
            const uint32_t tS = tm + (sb ? T_S1 : T_S0);
            const uint32_t ks_addr = base + S_K + k_slot * K_STG;
#pragma unroll
            for (int k = 0; k < QK_KSTEPS; ++k) {
                mma_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * CHUNK_B + (k & 3) * 32), id_qk,
                      k > 0 ? 1u : 0u);
            }
            commit_e(b_ke + 8 * k_slot);
            commit_e(b_sf + 8 * sb);

            if (tile > 0) {
                const int ptile = tile - 1;
                const int pb = ptile & 1, v_slot = ptile % VS;
                bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
                bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
                tc_after();
                const uint32_t p_addr = base + S_P + pb * P_BUF;
                const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
                for (int k = 0; k < BT / 16; ++k) {
                    mma_s(tm + T_O, sdesc128_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u),
                          id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_ve + 8 * v_slot);
                commit_e(b_or + 8 * pb);
            }
        }
        {
            const int ptile = ntiles - 1;
            const int pb = ptile & 1, v_slot = ptile % VS;
            bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
            bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
            tc_after();
            const uint32_t p_addr = base + S_P + pb * P_BUF;
            const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
            for (int k = 0; k < BT / 16; ++k) {
                mma_s(tm + T_O, sdesc128_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u),
                      id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
            }
            commit_e(b_ve + 8 * v_slot);
            commit_e(b_or + 8 * pb);
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 6) tm_dealloc(tm, 256);
#else
    __trap();
#endif
}

}  // namespace qv_tc_v2

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention72_tc_v2(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                            const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_tc_v2::fwd_impl_v2<72, false>(q, k, v, out, nullptr, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention72_tc_v2_mx8(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, uint8_t* __restrict__ out_q,
                                uint8_t* __restrict__ out_sf, const int4* __restrict__ tiles, int rows, int heads,
                                float scale) {
    qv_tc_v2::fwd_impl_v2<72, true>(q, k, v, out_q, out_sf, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention64_tc_v2(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                            const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_tc_v2::fwd_impl_v2<64, false>(q, k, v, out, nullptr, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention64_tc_v2_mx8(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                const __nv_bfloat16* __restrict__ v, uint8_t* __restrict__ out_q,
                                uint8_t* __restrict__ out_sf, const int4* __restrict__ tiles, int rows, int heads,
                                float scale) {
    qv_tc_v2::fwd_impl_v2<64, true>(q, k, v, out_q, out_sf, tiles, rows, heads, scale);
}

// Scalar fallback attention for non-sm_110 GPUs and unit tests.
template <int HD>
__device__ void qv_attention(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                             const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, int rows,
                             int heads, int s0, int n, float scale) {
    constexpr int T = 64;
    __shared__ __nv_bfloat16 ks[T][HD];
    __shared__ __nv_bfloat16 vs[T][HD];
    const int head = blockIdx.y;
    const int qi = blockIdx.x * T + threadIdx.x;
    const bool live = qi < n;
    const long long base = static_cast<long long>(head) * rows + s0;
    float qr[HD], acc[HD];
    float m = -INFINITY, l = 0.0f;
    if (live) {
        const __nv_bfloat16* qp = q + (base + qi) * HD;
        for (int d = 0; d < HD; ++d) {
            qr[d] = bf(qp[d]) * scale;
            acc[d] = 0.0f;
        }
    }
    for (int t0 = 0; t0 < n; t0 += T) {
        const int count = min(T, n - t0);
        __syncthreads();
        for (int i = threadIdx.x; i < count * HD; i += blockDim.x) {
            const int r = i / HD, d = i % HD;
            ks[r][d] = k[(base + t0 + r) * HD + d];
            vs[r][d] = v[(base + t0 + r) * HD + d];
        }
        __syncthreads();
        if (!live) continue;
        for (int r = 0; r < count; ++r) {
            float s = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) s += qr[d] * bf(ks[r][d]);
            const float mn = fmaxf(m, s);
            const float corr = __expf(m - mn);
            const float p = __expf(s - mn);
            l = l * corr + p;
#pragma unroll
            for (int d = 0; d < HD; ++d) acc[d] = acc[d] * corr + p * bf(vs[r][d]);
            m = mn;
        }
    }
    if (!live) return;
    const float il = 1.0f / l;
    __nv_bfloat16* op = out + static_cast<long long>(s0 + qi) * heads * HD + head * HD;
    for (int d = 0; d < HD; ++d) op[d] = __float2bfloat16_rn(acc[d] * il);
}

extern "C" __global__ void __launch_bounds__(64) tf_qv_attention72(const __nv_bfloat16* __restrict__ q,
                                                                   const __nv_bfloat16* __restrict__ k,
                                                                   const __nv_bfloat16* __restrict__ v,
                                                                   __nv_bfloat16* __restrict__ out, int rows,
                                                                   int heads, int s0, int n, float scale) {
    qv_attention<72>(q, k, v, out, rows, heads, s0, n, scale);
}

extern "C" __global__ void __launch_bounds__(64) tf_qv_attention64(const __nv_bfloat16* __restrict__ q,
                                                                   const __nv_bfloat16* __restrict__ k,
                                                                   const __nv_bfloat16* __restrict__ v,
                                                                   __nv_bfloat16* __restrict__ out, int rows,
                                                                   int heads, int s0, int n, float scale) {
    qv_attention<64>(q, k, v, out, rows, heads, s0, n, scale);
}

__device__ __forceinline__ float gelu_val(float x, int tanh_form) {
    if (tanh_form) {
        const float kBeta = 0.7978845608028654f;  // sqrt(2 / pi)
        return 0.5f * x * (1.0f + tanhf(kBeta * (x + 0.044715f * x * x * x)));
    }
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}

// Legacy FP32-acc bias + GELU.
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_gelu(const float* __restrict__ acc,
                                                                  const __nv_bfloat16* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ y, int D, int tanh_form) {
    const long long row = blockIdx.x;
    const float* ar = acc + row * D;
    __nv_bfloat16* yr = y + row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float x = rnd(ar[i] + bf(bias[i]));
        yr[i] = __float2bfloat16_rn(gelu_val(x, tanh_form));
    }
}

// Fast vectorized BF16 GELU (bias already fused in cuBLASLt), 8 bf16 per thread via uint4.
extern "C" __global__ void __launch_bounds__(256) tf_qv_gelu_bf16(const __nv_bfloat16* __restrict__ x_in,
                                                                  __nv_bfloat16* __restrict__ y, long long total,
                                                                  int tanh_form) {
    const long long vecs = total >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x_in);
    uint4* y4 = reinterpret_cast<uint4*>(y);
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < vecs;
         i += (long long)gridDim.x * blockDim.x) {
        const uint4 raw = x4[i];
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
        uint32_t ow[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = __uint_as_float(w[k] << 16);
            const float b = __uint_as_float(w[k] & 0xFFFF0000u);
            ow[k] = bf2_pack(gelu_val(a, tanh_form), gelu_val(b, tanh_form));
        }
        y4[i] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
    const long long tail = vecs << 3;
    for (long long i = tail + blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        y[i] = __float2bfloat16_rn(gelu_val(bf(x_in[i]), tanh_form));
    }
}

// Legacy FP32-acc bias + residual add.
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_residual(const float* __restrict__ acc,
                                                                      const __nv_bfloat16* __restrict__ bias,
                                                                      __nv_bfloat16* __restrict__ x, int D) {
    const long long row = blockIdx.x;
    const float* ar = acc + row * D;
    __nv_bfloat16* xr = x + row * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float y = rnd(ar[i] + bf(bias[i]));
        xr[i] = __float2bfloat16_rn(bf(xr[i]) + y);
    }
}

// Fast vectorized BF16 residual add: x += y (bias already fused in cuBLASLt), 8 bf16 per thread via uint4.
extern "C" __global__ void __launch_bounds__(256) tf_qv_residual_bf16(const __nv_bfloat16* __restrict__ y,
                                                                      __nv_bfloat16* __restrict__ x, long long total) {
    const long long vecs = total >> 3;
    const uint4* y4 = reinterpret_cast<const uint4*>(y);
    uint4* x4 = reinterpret_cast<uint4*>(x);
    for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < vecs;
         i += (long long)gridDim.x * blockDim.x) {
        const uint4 a = x4[i], b = y4[i];
        uint32_t r0 = a.x, r1 = a.y, r2 = a.z, r3 = a.w;
#if TF_QV_TC
        asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(b.x));
        asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(b.y));
        asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(b.z));
        asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(b.w));
#else
        r0 = bf2_pack(__uint_as_float(a.x << 16) + __uint_as_float(b.x << 16),
                      __uint_as_float(a.x & 0xFFFF0000u) + __uint_as_float(b.x & 0xFFFF0000u));
        r1 = bf2_pack(__uint_as_float(a.y << 16) + __uint_as_float(b.y << 16),
                      __uint_as_float(a.y & 0xFFFF0000u) + __uint_as_float(b.y & 0xFFFF0000u));
        r2 = bf2_pack(__uint_as_float(a.z << 16) + __uint_as_float(b.z << 16),
                      __uint_as_float(a.z & 0xFFFF0000u) + __uint_as_float(b.z & 0xFFFF0000u));
        r3 = bf2_pack(__uint_as_float(a.w << 16) + __uint_as_float(b.w << 16),
                      __uint_as_float(a.w & 0xFFFF0000u) + __uint_as_float(b.w & 0xFFFF0000u));
#endif
        x4[i] = make_uint4(r0, r1, r2, r3);
    }
    const long long tail = vecs << 3;
    for (long long i = tail + blockIdx.x * (long long)blockDim.x + threadIdx.x; i < total;
         i += (long long)gridDim.x * blockDim.x) {
        x[i] = __float2bfloat16_rn(bf(x[i]) + bf(y[i]));
    }
}

// Legacy y = bf16(acc + b): merger's last Linear when epilogue unfused.
extern "C" __global__ void __launch_bounds__(256) tf_qv_bias_cast(const float* __restrict__ acc,
                                                                  const __nv_bfloat16* __restrict__ bias,
                                                                  __nv_bfloat16* __restrict__ y, int D) {
    const long long row = blockIdx.x;
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[row * D + i] = __float2bfloat16_rn(acc[row * D + i] + bf(bias[i]));
}

// Dynamic MXFP8 quantization (BF16 [m, k] -> row-major E4M3 [m, k_pad] + swizzled 128x4 UE8M0) for opt-in MXFP8 ViT GEMMs.
// Supports any k % 8 == 0 by zero-padding columns k..k_pad-1 where k_pad = (k + 127) & ~127.
__device__ __forceinline__ size_t qv_sf_swizzle_off(long long row, int col, int cp) {
    return ((((size_t)(row >> 7) * (size_t)(cp >> 2) + (size_t)(col >> 2)) << 9) +
            ((size_t)(row & 31) << 4) + ((size_t)((row >> 5) & 3) << 2) + (size_t)(col & 3));
}

__device__ __forceinline__ uint4 qv_bf16x8_add(uint4 a, uint4 b) {
    uint32_t r0 = a.x, r1 = a.y, r2 = a.z, r3 = a.w;
#if TF_QV_TC
    asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(b.x));
    asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(b.y));
    asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(b.z));
    asm("add.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(b.w));
#else
    r0 = bf2_pack(__uint_as_float(a.x << 16) + __uint_as_float(b.x << 16),
                  __uint_as_float(a.x & 0xFFFF0000u) + __uint_as_float(b.x & 0xFFFF0000u));
    r1 = bf2_pack(__uint_as_float(a.y << 16) + __uint_as_float(b.y << 16),
                  __uint_as_float(a.y & 0xFFFF0000u) + __uint_as_float(b.y & 0xFFFF0000u));
    r2 = bf2_pack(__uint_as_float(a.z << 16) + __uint_as_float(b.z << 16),
                  __uint_as_float(a.z & 0xFFFF0000u) + __uint_as_float(b.z & 0xFFFF0000u));
    r3 = bf2_pack(__uint_as_float(a.w << 16) + __uint_as_float(b.w << 16),
                  __uint_as_float(a.w & 0xFFFF0000u) + __uint_as_float(b.w & 0xFFFF0000u));
#endif
    return make_uint4(r0, r1, r2, r3);
}

// Fused residual add (x += acc, in-place BF16) + single-pass register-cached LayerNorm -> BF16 y (bit-exact to unfused).
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                 const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                 __nv_bfloat16* __restrict__ y, int D, float eps) {
    __shared__ float part_s[8];
    __shared__ float part_q[8];
    const long long row = blockIdx.x;
    const __nv_bfloat16* ar = acc + row * D;
    __nv_bfloat16* xr = x + row * D;
    __nv_bfloat16* yr = y + row * D;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;

    if ((D & 7) == 0 && D <= 2048 && blockDim.x == 256) {
        const int Dv = D >> 3;
        const bool active = threadIdx.x < Dv;
        float vals[8];
        float s = 0.0f;
        if (active) {
            const uint4 x_new = qv_bf16x8_add(reinterpret_cast<const uint4*>(xr)[threadIdx.x],
                                              reinterpret_cast<const uint4*>(ar)[threadIdx.x]);
            reinterpret_cast<uint4*>(xr)[threadIdx.x] = x_new;
            vals[0] = __uint_as_float(x_new.x << 16);        vals[1] = __uint_as_float(x_new.x & 0xFFFF0000u);
            vals[2] = __uint_as_float(x_new.y << 16);        vals[3] = __uint_as_float(x_new.y & 0xFFFF0000u);
            vals[4] = __uint_as_float(x_new.z << 16);        vals[5] = __uint_as_float(x_new.z & 0xFFFF0000u);
            vals[6] = __uint_as_float(x_new.w << 16);        vals[7] = __uint_as_float(x_new.w & 0xFFFF0000u);
#pragma unroll
            for (int k = 0; k < 8; ++k) s += vals[k];
        }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) part_s[warp] = s;
        __syncthreads();
        float mean = 0.0f;
        for (int i = 0; i < warps; ++i) mean += part_s[i];
        mean /= static_cast<float>(D);

        float v = 0.0f;
        if (active) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = vals[k] - mean;
                vals[k] = d;
                v += d * d;
            }
        }
        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) part_q[warp] = v;
        __syncthreads();
        float var = 0.0f;
        for (int i = 0; i < warps; ++i) var += part_q[i];
        const float r = rsqrtf(var / static_cast<float>(D) + eps);

        if (active) {
            const uint4 wv = reinterpret_cast<const uint4*>(w)[threadIdx.x];
            const uint4 bv = reinterpret_cast<const uint4*>(b)[threadIdx.x];
            const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
            uint32_t ow[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float y0 = vals[2 * k] * r * __uint_as_float(ww[k] << 16) + __uint_as_float(bw[k] << 16);
                const float y1 = vals[2 * k + 1] * r * __uint_as_float(ww[k] & 0xFFFF0000u) +
                                 __uint_as_float(bw[k] & 0xFFFF0000u);
                ow[k] = bf2_pack(y0, y1);
            }
            reinterpret_cast<uint4*>(yr)[threadIdx.x] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        }
        return;
    }

    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const __nv_bfloat16 xn = __float2bfloat16_rn(bf(xr[i]) + bf(ar[i]));
        xr[i] = xn;
        s += bf(xn);
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part_s[warp] = s;
    __syncthreads();
    float mean = 0.0f;
    for (int i = 0; i < warps; ++i) mean += part_s[i];
    mean /= static_cast<float>(D);
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = bf(xr[i]) - mean;
        v += d * d;
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part_q[warp] = v;
    __syncthreads();
    float var = 0.0f;
    for (int i = 0; i < warps; ++i) var += part_q[i];
    const float r = rsqrtf(var / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        yr[i] = __float2bfloat16_rn((bf(xr[i]) - mean) * r * bf(w[i]) + bf(b[i]));
}

// Shared device helper for fused (optional residual add) + LayerNorm + inline warp-group 32-elem MXFP8 quant.
// Requires D <= 2048, D % 128 == 0, blockDim.x == 256, gridDim.x == (m + 127) & ~127.
template <bool ADD_RES>
__device__ __forceinline__ void qv_ln_mx8_impl(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                                               const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                               uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int m, int D,
                                               float eps) {
    __shared__ float part_s[8];
    __shared__ float part_q[8];
    const long long row = blockIdx.x;
    const int k32 = D >> 5;
    const int cp = (k32 + 3) & ~3;
    if (row >= m) {
        if (threadIdx.x < k32) out_sf[qv_sf_swizzle_off(row, threadIdx.x, cp)] = 127u;
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int Dv = D >> 3;
    const bool active = threadIdx.x < Dv;
    __nv_bfloat16* xr = x + row * D;
    float vals[8];
    float s = 0.0f;
    if (active) {
        uint4 x_raw = reinterpret_cast<const uint4*>(xr)[threadIdx.x];
        if constexpr (ADD_RES) {
            x_raw = qv_bf16x8_add(x_raw, reinterpret_cast<const uint4*>(acc + row * D)[threadIdx.x]);
            reinterpret_cast<uint4*>(xr)[threadIdx.x] = x_raw;
        }
        vals[0] = __uint_as_float(x_raw.x << 16);        vals[1] = __uint_as_float(x_raw.x & 0xFFFF0000u);
        vals[2] = __uint_as_float(x_raw.y << 16);        vals[3] = __uint_as_float(x_raw.y & 0xFFFF0000u);
        vals[4] = __uint_as_float(x_raw.z << 16);        vals[5] = __uint_as_float(x_raw.z & 0xFFFF0000u);
        vals[6] = __uint_as_float(x_raw.w << 16);        vals[7] = __uint_as_float(x_raw.w & 0xFFFF0000u);
#pragma unroll
        for (int k = 0; k < 8; ++k) s += vals[k];
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) part_s[warp] = s;
    __syncthreads();
    float mean = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) mean += part_s[i];
    mean /= static_cast<float>(D);

    float v = 0.0f;
    if (active) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float d = vals[k] - mean;
            vals[k] = d;
            v += d * d;
        }
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) part_q[warp] = v;
    __syncthreads();
    float var = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) var += part_q[i];
    const float r = rsqrtf(var / static_cast<float>(D) + eps);

    float f[8];
    float amax = 0.0f;
    if (active) {
        const uint4 wv = reinterpret_cast<const uint4*>(w)[threadIdx.x];
        const uint4 bv = reinterpret_cast<const uint4*>(b)[threadIdx.x];
        const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f[2 * k] = vals[2 * k] * r * __uint_as_float(ww[k] << 16) + __uint_as_float(bw[k] << 16);
            f[2 * k + 1] = vals[2 * k + 1] * r * __uint_as_float(ww[k] & 0xFFFF0000u) +
                           __uint_as_float(bw[k] & 0xFFFF0000u);
        }
        amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                     fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    }
    // 4 consecutive threads hold an exact 32-element MXFP8 block in registers; shuffle across all lanes unconditionally.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    if (active) {
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        if (amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        }
        const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
        *reinterpret_cast<uint2*>(out_q + row * D + threadIdx.x * 8) =
            make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                       static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        if ((threadIdx.x & 3) == 0) out_sf[qv_sf_swizzle_off(row, threadIdx.x >> 2, cp)] = static_cast<uint8_t>(e);
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_ln_mx8(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                 const __nv_bfloat16* __restrict__ b, uint8_t* __restrict__ out_q,
                 uint8_t* __restrict__ out_sf, int m, int D, float eps) {
    qv_ln_mx8_impl<false>(nullptr, x, w, b, out_q, out_sf, m, D, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln_mx8(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                     const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                     uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int m, int D, float eps) {
    qv_ln_mx8_impl<true>(acc, x, w, b, out_q, out_sf, m, D, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_quant_mxfp8(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                      uint8_t* __restrict__ out_sf, int m, int k) {
    const int k_pad = (k + 127) & ~127;
    const int k32 = k_pad >> 5;
    const int cp = k32;  // already a multiple of 4 since k_pad % 128 == 0
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned mask = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = static_cast<int>(blk % k32);
        const long long row = blk / k32;
        const int c0 = col * 32 + q * 8;
        const bool valid = row < m;
        const uint4 raw = (valid && c0 < k) ? *reinterpret_cast<const uint4*>(x + row * k + c0)
                                            : make_uint4(0u, 0u, 0u, 0u);
        float f[8];
        f[0] = __uint_as_float(raw.x << 16);        f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        f[2] = __uint_as_float(raw.y << 16);        f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        f[4] = __uint_as_float(raw.z << 16);        f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        f[6] = __uint_as_float(raw.w << 16);        f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                           fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        if (valid && amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        }
        if (valid) {
            const uint16_t p0 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p1 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p2 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p3 = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            *reinterpret_cast<uint2*>(out_q + row * k_pad + c0) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
        if (q == 0) out_sf[qv_sf_swizzle_off(row, col, cp)] = static_cast<uint8_t>(e);
    }
}

// V16.6 zero-barrier 1-warp-per-row (8 rows / 256-thread CTA) LayerNorm + optional residual add + optional MXFP8 quant.
// Eliminates the 112/256 dead threads and 40.4% __syncthreads() barrier stall on D=1152 (and D=1024).
// Stores packed BF16 uint4 x_buf[5] (20 regs instead of 40 FP32 regs) -> 0 spills, 0 B SMEM, 0 barriers, bit-exact!
template <bool ADD_RES, bool OUT_MX8>
__device__ __forceinline__ void qv_ln_v2_impl(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                              void* __restrict__ out_main, uint8_t* __restrict__ out_sf, int m, int D,
                                              float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long row = static_cast<long long>(blockIdx.x) * 8 + warp;
    const int k32 = D >> 5;
    const int cp = (k32 + 3) & ~3;
    if constexpr (OUT_MX8) {
        const int rp = (m + 127) & ~127;
        if (row >= rp) return;
        if (row >= m) {
            for (int col = lane; col < k32; col += 32) {
                out_sf[qv_sf_swizzle_off(row, col, cp)] = 127u;
            }
            return;
        }
    } else {
        if (row >= m) return;
    }

    const int Dv = D >> 3;  // 144 for D=1152, 128 for D=1024 (requires D <= 1280 and D % 32 == 0)
    __nv_bfloat16* xr = x + row * D;
    const uint4* ar4 = ADD_RES ? reinterpret_cast<const uint4*>(acc + row * D) : nullptr;
    uint4* xr4 = reinterpret_cast<uint4*>(xr);
    uint4 x_buf[5];

    float s = 0.0f;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int vi = it * 32 + lane;
        if (vi < Dv) {
            uint4 raw = xr4[vi];
            if constexpr (ADD_RES) {
                raw = qv_bf16x8_add(raw, ar4[vi]);
                xr4[vi] = raw;
            }
            x_buf[it] = raw;
            s += __uint_as_float(raw.x << 16) + __uint_as_float(raw.x & 0xFFFF0000u) +
                 __uint_as_float(raw.y << 16) + __uint_as_float(raw.y & 0xFFFF0000u) +
                 __uint_as_float(raw.z << 16) + __uint_as_float(raw.z & 0xFFFF0000u) +
                 __uint_as_float(raw.w << 16) + __uint_as_float(raw.w & 0xFFFF0000u);
        }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / static_cast<float>(D);

    float v = 0.0f;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int vi = it * 32 + lane;
        if (vi < Dv) {
            const uint4 raw = x_buf[it];
            const float d0 = __uint_as_float(raw.x << 16) - mean;
            const float d1 = __uint_as_float(raw.x & 0xFFFF0000u) - mean;
            const float d2 = __uint_as_float(raw.y << 16) - mean;
            const float d3 = __uint_as_float(raw.y & 0xFFFF0000u) - mean;
            const float d4 = __uint_as_float(raw.z << 16) - mean;
            const float d5 = __uint_as_float(raw.z & 0xFFFF0000u) - mean;
            const float d6 = __uint_as_float(raw.w << 16) - mean;
            const float d7 = __uint_as_float(raw.w & 0xFFFF0000u) - mean;
            v += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        }
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float r = rsqrtf(v / static_cast<float>(D) + eps);

    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    if constexpr (OUT_MX8) {
        uint8_t* out_q_row = reinterpret_cast<uint8_t*>(out_main) + row * D;
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int vi = it * 32 + lane;
            float f[8];
            float amax = 0.0f;
            if (vi < Dv) {
                const uint4 raw = x_buf[it];
                const uint4 wv = w4[vi];
                const uint4 bv = b4[vi];
                const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f[2 * k] = (__uint_as_float(rw[k] << 16) - mean) * r * __uint_as_float(ww[k] << 16) +
                               __uint_as_float(bw[k] << 16);
                    f[2 * k + 1] = (__uint_as_float(rw[k] & 0xFFFF0000u) - mean) * r *
                                       __uint_as_float(ww[k] & 0xFFFF0000u) +
                                   __uint_as_float(bw[k] & 0xFFFF0000u);
                }
                amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                             fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (vi < Dv) {
                uint32_t e = 127u;
                float inv_scale = 1.0f;
                if (amax > 0.0f) {
                    const float ratio = amax * (1.0f / 448.0f);
                    const uint32_t bits = __float_as_uint(ratio);
                    e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
                    if (e < 1u) e = 1u;
                    if (e > 254u) e = 254u;
                    inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
                }
                const uint16_t p0 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p1 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p2 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p3 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                *reinterpret_cast<uint2*>(out_q_row + vi * 8) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if ((lane & 3) == 0) out_sf[qv_sf_swizzle_off(row, vi >> 2, cp)] = static_cast<uint8_t>(e);
            }
        }
    } else {
        uint4* yr4 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_main) + row * D);
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int vi = it * 32 + lane;
            if (vi < Dv) {
                const uint4 raw = x_buf[it];
                const uint4 wv = w4[vi];
                const uint4 bv = b4[vi];
                const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
                uint32_t ow[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float y0 = (__uint_as_float(rw[k] << 16) - mean) * r * __uint_as_float(ww[k] << 16) +
                                     __uint_as_float(bw[k] << 16);
                    const float y1 = (__uint_as_float(rw[k] & 0xFFFF0000u) - mean) * r *
                                         __uint_as_float(ww[k] & 0xFFFF0000u) +
                                     __uint_as_float(bw[k] & 0xFFFF0000u);
                    ow[k] = bf2_pack(y0, y1);
                }
                yr4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_ln_mx8_v2(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                    const __nv_bfloat16* __restrict__ b, uint8_t* __restrict__ out_q,
                    uint8_t* __restrict__ out_sf, int m, int D, float eps) {
    qv_ln_v2_impl<false, true>(nullptr, x, w, b, out_q, out_sf, m, D, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln_mx8_v2(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                        const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                        uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int m, int D, float eps) {
    qv_ln_v2_impl<true, true>(acc, x, w, b, out_q, out_sf, m, D, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln_v2(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                    __nv_bfloat16* __restrict__ y, int m, int D, float eps) {
    qv_ln_v2_impl<true, false>(acc, x, w, b, y, nullptr, m, D, eps);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_layernorm_v2(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                       const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ y, int m, int D, float eps) {
    qv_ln_v2_impl<false, false>(nullptr, x, w, b, y, nullptr, m, D, eps);
}

// V16.6 fused GELU + padded-K dynamic MXFP8 quantization (BF16 [m, k] -> E4M3 [m, k_pad] + swizzled 128x4 UE8M0).
// Supports k % 8 == 0 (e.g. fc1 intermediate=4304 -> k_pad=4352, merger=4608 -> k_pad=4608).
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_gelu_quant_mxfp8(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_q,
                           uint8_t* __restrict__ out_sf, int m, int k, int tanh_form) {
    const int k_pad = (k + 127) & ~127;
    const int k32 = k_pad >> 5;
    const int cp = k32;
    const int rp = (m + 127) & ~127;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned mask = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = static_cast<int>(blk % k32);
        const long long row = blk / k32;
        const int c0 = col * 32 + q * 8;
        const bool valid = row < m;
        float f[8];
        if (valid && c0 < k) {
            const uint4 raw = *reinterpret_cast<const uint4*>(x + row * k + c0);
            f[0] = gelu_val(__uint_as_float(raw.x << 16), tanh_form);
            f[1] = gelu_val(__uint_as_float(raw.x & 0xFFFF0000u), tanh_form);
            f[2] = gelu_val(__uint_as_float(raw.y << 16), tanh_form);
            f[3] = gelu_val(__uint_as_float(raw.y & 0xFFFF0000u), tanh_form);
            f[4] = gelu_val(__uint_as_float(raw.z << 16), tanh_form);
            f[5] = gelu_val(__uint_as_float(raw.z & 0xFFFF0000u), tanh_form);
            f[6] = gelu_val(__uint_as_float(raw.w << 16), tanh_form);
            f[7] = gelu_val(__uint_as_float(raw.w & 0xFFFF0000u), tanh_form);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = 0.0f;
        }
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                           fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        if (valid && amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        }
        if (valid) {
            const uint16_t p0 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p1 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p2 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p3 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            *reinterpret_cast<uint2*>(out_q + row * k_pad + c0) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
        if (q == 0) out_sf[qv_sf_swizzle_off(row, col, cp)] = static_cast<uint8_t>(e);
    }
}

// V16.6 one-time weight quantizer for attn.proj with per-head 32-aligned zero padding ([n, heads*72] -> [n, heads*96]).
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_quant_mxfp8_headpad(const __nv_bfloat16* __restrict__ w, uint8_t* __restrict__ out_q,
                              uint8_t* __restrict__ out_sf, int n, int heads, int hd) {
    const int hd_pad = (hd + 31) & ~31;
    const int k_pad = ((heads * hd_pad) + 127) & ~127;
    const int k32 = k_pad >> 5;
    const int cp = k32;
    const int rp = (n + 127) & ~127;
    const int k_in = heads * hd;
    const long long total_threads = static_cast<long long>(rp) * k32 * 4;
    const unsigned mask = 0xffffffffu;
    for (long long tid = blockIdx.x * (long long)blockDim.x + threadIdx.x; tid < total_threads;
         tid += (long long)gridDim.x * blockDim.x) {
        const int q = static_cast<int>(tid & 3);
        const long long blk = tid >> 2;
        const int col = static_cast<int>(blk % k32);
        const long long row = blk / k32;
        const int c0 = col * 32 + q * 8;
        const int h = c0 / hd_pad;
        const int d = c0 - h * hd_pad;
        const bool valid = row < n;
        const uint4 raw = (valid && h < heads && d < hd)
                              ? *reinterpret_cast<const uint4*>(w + row * k_in + h * hd + d)
                              : make_uint4(0u, 0u, 0u, 0u);
        float f[8];
        f[0] = __uint_as_float(raw.x << 16);        f[1] = __uint_as_float(raw.x & 0xFFFF0000u);
        f[2] = __uint_as_float(raw.y << 16);        f[3] = __uint_as_float(raw.y & 0xFFFF0000u);
        f[4] = __uint_as_float(raw.z << 16);        f[5] = __uint_as_float(raw.z & 0xFFFF0000u);
        f[6] = __uint_as_float(raw.w << 16);        f[7] = __uint_as_float(raw.w & 0xFFFF0000u);
        float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                           fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2));
        uint32_t e = 127u;
        float inv_scale = 1.0f;
        if (valid && amax > 0.0f) {
            const float ratio = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(ratio);
            e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
            if (e < 1u) e = 1u;
            if (e > 254u) e = 254u;
            inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
        }
        if (valid) {
            const uint16_t p0 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p1 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p2 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            const uint16_t p3 = static_cast<uint16_t>(
                __nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
            *reinterpret_cast<uint2*>(out_q + row * k_pad + c0) =
                make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                           static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
        }
        if (q == 0) out_sf[qv_sf_swizzle_off(row, col, cp)] = static_cast<uint8_t>(e);
    }
}

// ============================================================================
// Bit-exact Torch fixed-point GPU resize + fused normalize + merge-order patchify -> BF16.
// ============================================================================
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_resize_h_u8(const uint8_t* __restrict__ src, int src_stride, int src_h, uint8_t* __restrict__ dst,
                      int dst_w, const int* __restrict__ first, const int* __restrict__ count,
                      const int* __restrict__ weights, int tap_size, int bits) {
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 8 + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    const int lo = first[x];
    const int cnt = count[x];
    const int* wt = weights + (long long)x * tap_size;
    const uint8_t* row = src + (long long)y * src_stride + (long long)lo * 3;
    uint8_t r, g, b;
    if (bits <= 15) {
        int a0 = (bits > 0) ? (1 << (bits - 1)) : 0;
        int a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            const int kv = wt[j];
            a0 += static_cast<int>(row[j * 3 + 0]) * kv;
            a1 += static_cast<int>(row[j * 3 + 1]) * kv;
            a2 += static_cast<int>(row[j * 3 + 2]) * kv;
        }
        const int s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    } else {
        long long a0 = (bits > 0) ? (1LL << (bits - 1)) : 0LL;
        long long a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            const long long kv = wt[j];
            a0 += static_cast<long long>(row[j * 3 + 0]) * kv;
            a1 += static_cast<long long>(row[j * 3 + 1]) * kv;
            a2 += static_cast<long long>(row[j * 3 + 2]) * kv;
        }
        const long long s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    }
    uint8_t* out = dst + ((long long)y * dst_w + x) * 3;
    out[0] = r;
    out[1] = g;
    out[2] = b;
}

__device__ __forceinline__ void qv_vert_rgb(const uint8_t* __restrict__ mid, int stride, int x, int y,
                                            const int* __restrict__ first, const int* __restrict__ count,
                                            const int* __restrict__ weights, int tap_size, int bits, uint8_t& r,
                                            uint8_t& g, uint8_t& b) {
    if (tap_size == 0) {
        const uint8_t* p = mid + (long long)y * stride + (long long)x * 3;
        r = p[0];
        g = p[1];
        b = p[2];
        return;
    }
    const int lo = first[y];
    const int cnt = count[y];
    const int* wt = weights + (long long)y * tap_size;
    if (bits <= 15) {
        int a0 = (bits > 0) ? (1 << (bits - 1)) : 0;
        int a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            const int kv = wt[j];
            const uint8_t* p = mid + (long long)(lo + j) * stride + (long long)x * 3;
            a0 += static_cast<int>(p[0]) * kv;
            a1 += static_cast<int>(p[1]) * kv;
            a2 += static_cast<int>(p[2]) * kv;
        }
        const int s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    } else {
        long long a0 = (bits > 0) ? (1LL << (bits - 1)) : 0LL;
        long long a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            const long long kv = wt[j];
            const uint8_t* p = mid + (long long)(lo + j) * stride + (long long)x * 3;
            a0 += static_cast<long long>(p[0]) * kv;
            a1 += static_cast<long long>(p[1]) * kv;
            a2 += static_cast<long long>(p[2]) * kv;
        }
        const long long s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_resize_v_patchify_bf16(const uint8_t* __restrict__ mid0, int stride0,
                                 const uint8_t* __restrict__ mid1, int stride1,
                                 __nv_bfloat16* __restrict__ dst_px, int gh, int gw,
                                 const int* __restrict__ v_first, const int* __restrict__ v_count,
                                 const int* __restrict__ v_weights, int v_size, int v_bits,
                                 const __nv_bfloat16* __restrict__ lut_bf16) {
    (void)gh;
    const int patch_row = blockIdx.x;
    const int bw = gw >> 1;
    const int merge_blk = patch_row >> 2;
    const int sub = patch_row & 3;
    const int block_y = merge_blk / bw;
    const int block_x = merge_blk % bw;
    const int merge_y = sub >> 1;
    const int merge_x = sub & 1;
    const int top = (block_y * 2 + merge_y) * 16;
    const int left = (block_x * 2 + merge_x) * 16;
    const int tid = threadIdx.x;
    const int dy = tid >> 4;
    const int dx = tid & 15;
    const int y = top + dy;
    const int x = left + dx;
    uint8_t r0, g0, b0, r1, g1, b1;
    qv_vert_rgb(mid0, stride0, x, y, v_first, v_count, v_weights, v_size, v_bits, r0, g0, b0);
    if (mid1 == mid0) {
        r1 = r0;
        g1 = g0;
        b1 = b0;
    } else {
        qv_vert_rgb(mid1, stride1, x, y, v_first, v_count, v_weights, v_size, v_bits, r1, g1, b1);
    }
    __nv_bfloat16* out = dst_px + (long long)patch_row * 1536;
    out[0 * 512 + 0 * 256 + tid] = lut_bf16[0 * 256 + r0];
    out[0 * 512 + 1 * 256 + tid] = lut_bf16[0 * 256 + r1];
    out[1 * 512 + 0 * 256 + tid] = lut_bf16[1 * 256 + g0];
    out[1 * 512 + 1 * 256 + tid] = lut_bf16[1 * 256 + g1];
    out[2 * 512 + 0 * 256 + tid] = lut_bf16[2 * 256 + b0];
    out[2 * 512 + 1 * 256 + tid] = lut_bf16[2 * 256 + b1];
}

// A prompt chunk's image rows from the tower's features, each repeated over `copies` streams; text rows stay.
extern "C" __global__ void tf_qv_splice(const __nv_bfloat16* features, const int* src,
                                       __nv_bfloat16* out, int at, int n, int width, int copies) {
    const int row = blockIdx.x, logical = at + row, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (logical >= n || col >= width * copies) return;
    const int from = src[logical];
    if (from >= 0) out[static_cast<long long>(row) * width * copies + col] =
        features[static_cast<long long>(from) * width + col % width];
}

// ============================================================================
// Thor Forge V19 Video > 100 FPS Kernels (Opt-In, Zero Spill, sm_110a tcgen05)
//   A1: Direct GPU NV12 -> RGB -> Fixed-Point Resize + Patchify BF16
//   B1: Fused Table-Driven 2D RoPE + tcgen05 BF16 Flash Attention (+ MXFP8 epilogue)
//   B2: Native sm_110a tcgen05 MXFP8 FC1 + Bias + GELU + Inline Pad + MXFP8 Epilogue
//   B3: 1-Warp/Row LayerNorm + Residual + Consumer-Only discard.global.L2
//   B5: Opt-In Full FP8 e4m3 (516 TF) Fused 2D RoPE Attention + MXFP8 Epilogue
// ============================================================================

// --- Stage A1: Direct GPU NV12 (BT.601/BT.709/BT.2020, limited/full) -> RGB -> Resize + Patchify BF16 ---
__device__ __forceinline__ void qv_nv12_sample_rgb(const uint8_t* __restrict__ src_y,
                                                   const uint8_t* __restrict__ src_uv, int y_pitch, int uv_pitch,
                                                   int src_w, int src_h, int x, int y, int color_space, int full_range,
                                                   uint8_t& r, uint8_t& g, uint8_t& b) {
    const float Y = static_cast<float>(src_y[static_cast<long long>(y) * y_pitch + x]);
    const int cw = (src_w + 1) >> 1;
    const int ch = (src_h + 1) >> 1;
    const float fx = fminf(fmaxf(0.5f * static_cast<float>(x) - 0.25f, 0.0f), static_cast<float>(cw - 1));
    const float fy = fminf(fmaxf(0.5f * static_cast<float>(y) - 0.25f, 0.0f), static_cast<float>(ch - 1));
    const int x0 = static_cast<int>(fx);
    const int y0 = static_cast<int>(fy);
    const int x1 = (x0 + 1 < cw) ? (x0 + 1) : x0;
    const int y1 = (y0 + 1 < ch) ? (y0 + 1) : y0;
    const float wx = fx - static_cast<float>(x0);
    const float wy = fy - static_cast<float>(y0);

    const uint8_t* uv_r0 = src_uv + static_cast<long long>(y0) * uv_pitch;
    const uint8_t* uv_r1 = src_uv + static_cast<long long>(y1) * uv_pitch;
    const float u00 = static_cast<float>(uv_r0[x0 * 2 + 0]);
    const float v00 = static_cast<float>(uv_r0[x0 * 2 + 1]);
    const float u10 = static_cast<float>(uv_r0[x1 * 2 + 0]);
    const float v10 = static_cast<float>(uv_r0[x1 * 2 + 1]);
    const float u01 = static_cast<float>(uv_r1[x0 * 2 + 0]);
    const float v01 = static_cast<float>(uv_r1[x0 * 2 + 1]);
    const float u11 = static_cast<float>(uv_r1[x1 * 2 + 0]);
    const float v11 = static_cast<float>(uv_r1[x1 * 2 + 1]);

    const float u0 = u00 + wx * (u10 - u00);
    const float u1 = u01 + wx * (u11 - u01);
    const float v0 = v00 + wx * (v10 - v00);
    const float v1 = v01 + wx * (v11 - v01);
    const float U = u0 + wy * (u1 - u0);
    const float V = v0 + wy * (v1 - v0);

    float yf, uf, vf;
    if (full_range) {
        yf = Y;
        uf = U - 128.0f;
        vf = V - 128.0f;
    } else {
        yf = (Y - 16.0f) * (255.0f / 219.0f);
        uf = (U - 128.0f) * (255.0f / 224.0f);
        vf = (V - 128.0f) * (255.0f / 224.0f);
    }

    float rv, gu, gv, bu;
    if (color_space == 1) {
        // BT.709
        rv = 1.5748f;
        gu = -0.187324f;
        gv = -0.468124f;
        bu = 1.8556f;
    } else if (color_space == 2) {
        // BT.2020 NCL
        rv = 1.4746f;
        gu = -0.164553f;
        gv = -0.571353f;
        bu = 1.8814f;
    } else {
        // BT.601 (default)
        rv = 1.402f;
        gu = -0.344136f;
        gv = -0.714136f;
        bu = 1.772f;
    }

    const int ri = __float2int_rn(yf + rv * vf);
    const int gi = __float2int_rn(yf + gu * uf + gv * vf);
    const int bi = __float2int_rn(yf + bu * uf);
    r = static_cast<uint8_t>(ri < 0 ? 0 : (ri > 255 ? 255 : ri));
    g = static_cast<uint8_t>(gi < 0 ? 0 : (gi > 255 ? 255 : gi));
    b = static_cast<uint8_t>(bi < 0 ? 0 : (bi > 255 ? 255 : bi));
}

// 2-pass horizontal stage for NV12 when dst_w != src_w (feeds existing tf_qv_resize_v_patchify_bf16).
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_nv12_resize_h_u8(const uint8_t* __restrict__ src_y, const uint8_t* __restrict__ src_uv, int y_pitch,
                           int uv_pitch, int src_w, int src_h, int color_space, int full_range,
                           uint8_t* __restrict__ dst, int dst_w, const int* __restrict__ first,
                           const int* __restrict__ count, const int* __restrict__ weights, int tap_size, int bits) {
    const int x = blockIdx.x * 32 + threadIdx.x;
    const int y = blockIdx.y * 8 + threadIdx.y;
    if (x >= dst_w || y >= src_h) return;
    uint8_t r, g, b;
    if (tap_size == 0) {
        qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, x, y, color_space, full_range, r, g, b);
    } else {
        const int lo = first[x];
        const int cnt = count[x];
        const int* wt = weights + static_cast<long long>(x) * tap_size;
        if (bits <= 15) {
            int a0 = (bits > 0) ? (1 << (bits - 1)) : 0;
            int a1 = a0, a2 = a0;
            for (int j = 0; j < cnt; ++j) {
                uint8_t sr, sg, sb;
                qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, lo + j, y, color_space, full_range,
                                   sr, sg, sb);
                const int kv = wt[j];
                a0 += static_cast<int>(sr) * kv;
                a1 += static_cast<int>(sg) * kv;
                a2 += static_cast<int>(sb) * kv;
            }
            const int s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
            r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
            g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
            b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
        } else {
            long long a0 = (bits > 0) ? (1LL << (bits - 1)) : 0LL;
            long long a1 = a0, a2 = a0;
            for (int j = 0; j < cnt; ++j) {
                uint8_t sr, sg, sb;
                qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, lo + j, y, color_space, full_range,
                                   sr, sg, sb);
                const long long kv = wt[j];
                a0 += static_cast<long long>(sr) * kv;
                a1 += static_cast<long long>(sg) * kv;
                a2 += static_cast<long long>(sb) * kv;
            }
            const long long s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
            r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
            g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
            b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
        }
    }
    uint8_t* out = dst + (static_cast<long long>(y) * dst_w + x) * 3;
    out[0] = r;
    out[1] = g;
    out[2] = b;
}

__device__ __forceinline__ void qv_nv12_vert_rgb(const uint8_t* __restrict__ src_y, const uint8_t* __restrict__ src_uv,
                                                 int y_pitch, int uv_pitch, int src_w, int src_h, int x, int y,
                                                 int color_space, int full_range, const int* __restrict__ first,
                                                 const int* __restrict__ count, const int* __restrict__ weights,
                                                 int tap_size, int bits, uint8_t& r, uint8_t& g, uint8_t& b) {
    if (tap_size == 0) {
        qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, x, y, color_space, full_range, r, g, b);
        return;
    }
    const int lo = first[y];
    const int cnt = count[y];
    const int* wt = weights + static_cast<long long>(y) * tap_size;
    if (bits <= 15) {
        int a0 = (bits > 0) ? (1 << (bits - 1)) : 0;
        int a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            uint8_t sr, sg, sb;
            qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, x, lo + j, color_space, full_range, sr,
                               sg, sb);
            const int kv = wt[j];
            a0 += static_cast<int>(sr) * kv;
            a1 += static_cast<int>(sg) * kv;
            a2 += static_cast<int>(sb) * kv;
        }
        const int s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    } else {
        long long a0 = (bits > 0) ? (1LL << (bits - 1)) : 0LL;
        long long a1 = a0, a2 = a0;
        for (int j = 0; j < cnt; ++j) {
            uint8_t sr, sg, sb;
            qv_nv12_sample_rgb(src_y, src_uv, y_pitch, uv_pitch, src_w, src_h, x, lo + j, color_space, full_range, sr,
                               sg, sb);
            const long long kv = wt[j];
            a0 += static_cast<long long>(sr) * kv;
            a1 += static_cast<long long>(sg) * kv;
            a2 += static_cast<long long>(sb) * kv;
        }
        const long long s0 = a0 >> bits, s1 = a1 >> bits, s2 = a2 >> bits;
        r = static_cast<uint8_t>(s0 < 0 ? 0 : (s0 > 255 ? 255 : s0));
        g = static_cast<uint8_t>(s1 < 0 ? 0 : (s1 > 255 ? 255 : s1));
        b = static_cast<uint8_t>(s2 < 0 ? 0 : (s2 > 255 ? 255 : s2));
    }
}

// 1-pass direct NV12 -> vertical filter (or 1:1) -> normalize + merge-order patchify BF16 (used when dst_w == src_w,
// e.g. 640x360 -> 640x352 and 1024x576 -> 1024x576: ZERO intermediate RGB buffer traffic!).
extern "C" __global__ void __launch_bounds__(256)
    tf_qv_nv12_resize_patchify_bf16(const uint8_t* __restrict__ y0, const uint8_t* __restrict__ uv0, int y_pitch0,
                                    int uv_pitch0, const uint8_t* __restrict__ y1, const uint8_t* __restrict__ uv1,
                                    int y_pitch1, int uv_pitch1, int src_w, int src_h, int color_space, int full_range,
                                    __nv_bfloat16* __restrict__ dst_px, int gh, int gw, const int* __restrict__ v_first,
                                    const int* __restrict__ v_count, const int* __restrict__ v_weights, int v_size,
                                    int v_bits, const __nv_bfloat16* __restrict__ lut_bf16) {
    (void)gh;
    const int patch_row = blockIdx.x;
    const int bw = gw >> 1;
    const int merge_blk = patch_row >> 2;
    const int sub = patch_row & 3;
    const int block_y = merge_blk / bw;
    const int block_x = merge_blk % bw;
    const int merge_y = sub >> 1;
    const int merge_x = sub & 1;
    const int top = (block_y * 2 + merge_y) * 16;
    const int left = (block_x * 2 + merge_x) * 16;
    const int tid = threadIdx.x;
    const int dy = tid >> 4;
    const int dx = tid & 15;
    const int y = top + dy;
    const int x = left + dx;
    uint8_t r0, g0, b0, r1, g1, b1;
    qv_nv12_vert_rgb(y0, uv0, y_pitch0, uv_pitch0, src_w, src_h, x, y, color_space, full_range, v_first, v_count,
                     v_weights, v_size, v_bits, r0, g0, b0);
    if (y1 == y0 && uv1 == uv0) {
        r1 = r0;
        g1 = g0;
        b1 = b0;
    } else {
        qv_nv12_vert_rgb(y1, uv1, y_pitch1, uv_pitch1, src_w, src_h, x, y, color_space, full_range, v_first, v_count,
                         v_weights, v_size, v_bits, r1, g1, b1);
    }
    __nv_bfloat16* out = dst_px + static_cast<long long>(patch_row) * 1536;
    out[0 * 512 + 0 * 256 + tid] = lut_bf16[0 * 256 + r0];
    out[0 * 512 + 1 * 256 + tid] = lut_bf16[0 * 256 + r1];
    out[1 * 512 + 0 * 256 + tid] = lut_bf16[1 * 256 + g0];
    out[1 * 512 + 1 * 256 + tid] = lut_bf16[1 * 256 + g1];
    out[2 * 512 + 0 * 256 + tid] = lut_bf16[2 * 256 + b0];
    out[2 * 512 + 1 * 256 + tid] = lut_bf16[2 * 256 + b1];
}

// --- Stage B3: Consumer-Only discard.global.L2 LayerNorm + Standalone Dead-Scratch Eviction ---
__device__ __forceinline__ void qv_discard_l2_128(const void* p) {
#if __CUDA_ARCH__ >= 800
    asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
#else
    (void)p;
#endif
}

template <bool ADD_RES, bool OUT_MX8>
__device__ __forceinline__ void qv_ln_v3_impl(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                                              const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                                              void* __restrict__ out_main, uint8_t* __restrict__ out_sf, int m, int D,
                                              float eps, int discard_acc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long row = static_cast<long long>(blockIdx.x) * 8 + warp;
    const int k32 = D >> 5;
    const int cp = (k32 + 3) & ~3;
    if constexpr (OUT_MX8) {
        const int rp = (m + 127) & ~127;
        if (row >= rp) return;
        if (row >= m) {
            for (int col = lane; col < k32; col += 32) {
                out_sf[qv_sf_swizzle_off(row, col, cp)] = 127u;
            }
            return;
        }
    } else {
        if (row >= m) return;
    }

    const int Dv = D >> 3;  // 144 for D=1152, 128 for D=1024 (requires D <= 1280 and D % 32 == 0)
    __nv_bfloat16* xr = x + row * D;
    const __nv_bfloat16* ar = ADD_RES ? (acc + row * D) : nullptr;
    const uint4* ar4 = ADD_RES ? reinterpret_cast<const uint4*>(ar) : nullptr;
    uint4* xr4 = reinterpret_cast<uint4*>(xr);
    uint4 x_buf[5];

    float s = 0.0f;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int vi = it * 32 + lane;
        if (vi < Dv) {
            uint4 raw = xr4[vi];
            if constexpr (ADD_RES) {
                raw = qv_bf16x8_add(raw, ar4[vi]);
                xr4[vi] = raw;
            }
            x_buf[it] = raw;
            s += __uint_as_float(raw.x << 16) + __uint_as_float(raw.x & 0xFFFF0000u) +
                 __uint_as_float(raw.y << 16) + __uint_as_float(raw.y & 0xFFFF0000u) +
                 __uint_as_float(raw.z << 16) + __uint_as_float(raw.z & 0xFFFF0000u) +
                 __uint_as_float(raw.w << 16) + __uint_as_float(raw.w & 0xFFFF0000u);
        }
    }
    if constexpr (ADD_RES) {
        // Consumer-only L2 eviction of dead `acc` row AFTER every lane in the warp finished reading `ar4[vi]`.
        if (discard_acc) {
            __syncwarp();
            const uintptr_t base_addr = reinterpret_cast<uintptr_t>(ar);
            const int n_lines = (D * 2) >> 7;  // 18 for D=1152 (2304B), 16 for D=1024 (2048B)
            if ((base_addr & 127u) == 0u && ((D * 2) & 127) == 0 && lane < n_lines) {
                qv_discard_l2_128(reinterpret_cast<const uint8_t*>(ar) + lane * 128);
            }
        }
    }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / static_cast<float>(D);

    float v = 0.0f;
#pragma unroll
    for (int it = 0; it < 5; ++it) {
        const int vi = it * 32 + lane;
        if (vi < Dv) {
            const uint4 raw = x_buf[it];
            const float d0 = __uint_as_float(raw.x << 16) - mean;
            const float d1 = __uint_as_float(raw.x & 0xFFFF0000u) - mean;
            const float d2 = __uint_as_float(raw.y << 16) - mean;
            const float d3 = __uint_as_float(raw.y & 0xFFFF0000u) - mean;
            const float d4 = __uint_as_float(raw.z << 16) - mean;
            const float d5 = __uint_as_float(raw.z & 0xFFFF0000u) - mean;
            const float d6 = __uint_as_float(raw.w << 16) - mean;
            const float d7 = __uint_as_float(raw.w & 0xFFFF0000u) - mean;
            v += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7;
        }
    }
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const float r = rsqrtf(v / static_cast<float>(D) + eps);

    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    const uint4* b4 = reinterpret_cast<const uint4*>(b);
    if constexpr (OUT_MX8) {
        uint8_t* out_q_row = reinterpret_cast<uint8_t*>(out_main) + row * D;
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int vi = it * 32 + lane;
            float f[8];
            float amax = 0.0f;
            if (vi < Dv) {
                const uint4 raw = x_buf[it];
                const uint4 wv = w4[vi];
                const uint4 bv = b4[vi];
                const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    f[2 * k] = (__uint_as_float(rw[k] << 16) - mean) * r * __uint_as_float(ww[k] << 16) +
                               __uint_as_float(bw[k] << 16);
                    f[2 * k + 1] = (__uint_as_float(rw[k] & 0xFFFF0000u) - mean) * r *
                                       __uint_as_float(ww[k] & 0xFFFF0000u) +
                                   __uint_as_float(bw[k] & 0xFFFF0000u);
                }
                amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                             fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            if (vi < Dv) {
                uint32_t e = 127u;
                float inv_scale = 1.0f;
                if (amax > 0.0f) {
                    const float ratio = amax * (1.0f / 448.0f);
                    const uint32_t bits = __float_as_uint(ratio);
                    e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
                    if (e < 1u) e = 1u;
                    if (e > 254u) e = 254u;
                    inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
                }
                const uint16_t p0 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[0] * inv_scale, f[1] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p1 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[2] * inv_scale, f[3] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p2 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[4] * inv_scale, f[5] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                const uint16_t p3 = static_cast<uint16_t>(
                    __nv_cvt_float2_to_fp8x2(make_float2(f[6] * inv_scale, f[7] * inv_scale), __NV_SATFINITE, __NV_E4M3));
                *reinterpret_cast<uint2*>(out_q_row + vi * 8) =
                    make_uint2(static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16),
                               static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16));
                if ((lane & 3) == 0) {
                    out_sf[qv_sf_swizzle_off(row, vi >> 2, cp)] = static_cast<uint8_t>(e);
                }
            }
        }
    } else {
        uint4* yr4 = reinterpret_cast<uint4*>(reinterpret_cast<__nv_bfloat16*>(out_main) + row * D);
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int vi = it * 32 + lane;
            if (vi < Dv) {
                const uint4 raw = x_buf[it];
                const uint4 wv = w4[vi];
                const uint4 bv = b4[vi];
                const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w};
                const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
                const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
                uint32_t ow[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float y0 = (__uint_as_float(rw[k] << 16) - mean) * r * __uint_as_float(ww[k] << 16) +
                                     __uint_as_float(bw[k] << 16);
                    const float y1 = (__uint_as_float(rw[k] & 0xFFFF0000u) - mean) * r *
                                         __uint_as_float(ww[k] & 0xFFFF0000u) +
                                     __uint_as_float(bw[k] & 0xFFFF0000u);
                    ow[k] = bf2_pack(y0, y1);
                }
                yr4[vi] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln_v3(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                    const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                    __nv_bfloat16* __restrict__ y, int m, int D, float eps, int discard_acc) {
    qv_ln_v3_impl<true, false>(acc, x, w, b, y, nullptr, m, D, eps, discard_acc);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_res_ln_mx8_v3(const __nv_bfloat16* __restrict__ acc, __nv_bfloat16* __restrict__ x,
                        const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ b,
                        uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int m, int D, float eps,
                        int discard_acc) {
    qv_ln_v3_impl<true, true>(acc, x, w, b, out_q, out_sf, m, D, eps, discard_acc);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_qv_discard_l2(void* __restrict__ ptr, long long nbytes) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t start = (base + 127u) & ~static_cast<uintptr_t>(127u);
    const uintptr_t end = (base + static_cast<uintptr_t>(nbytes)) & ~static_cast<uintptr_t>(127u);
    if (end <= start) return;
    const long long nlines = static_cast<long long>((end - start) >> 7);
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < nlines; i += stride) {
        qv_discard_l2_128(reinterpret_cast<const void*>(start + static_cast<uintptr_t>(i << 7)));
    }
}

// --- Stage B1, B2, B5: Native sm_110a tcgen05 V19 Kernels ---
namespace qv_v19 {

#if TF_QV_TC
using qv_tc::bar_arrive;
using qv_tc::bar_init;
using qv_tc::bar_wait;
using qv_tc::commit_e;
using qv_tc::cp16z;
using qv_tc::cp_commit;
using qv_tc::cp_wait0;
using qv_tc::cp_wait1;
__device__ __forceinline__ void cp_wait2() { asm volatile("cp.async.wait_group 2;\n" ::: "memory"); }
__device__ __forceinline__ float gelu_fast(float x, int tanh_form) {
    if (tanh_form) {
        const float u = fminf(fmaxf(0.7978845608028654f * (x + 0.044715f * x * x * x), -10.0f), 10.0f);
        return __fdividef(x, 1.0f + qv_tc::ex2_approx(u * -2.8853900817779268f));
    }
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865476f));
}
using qv_tc::ex2_approx;
using qv_tc::idesc_bf16;
using qv_tc::ld16;
using qv_tc::ld32;
using qv_tc::mma_s;
using qv_tc::mma_t;
using qv_tc::proxy_fence;
using qv_tc::sdesc128_km;
using qv_tc::sdesc128_mn;
using qv_tc::st16;
using qv_tc::st32;
using qv_tc::st_wait;
using qv_tc::su32;
using qv_tc::tc_after;
using qv_tc::tc_before;
using qv_tc::tm_alloc;
using qv_tc::tm_dealloc;
using qv_tc_v2::quant32_to_e4m3;
using qv_tc_v2::quant8_pad32_to_e4m3;
using qv_tc_v2::sf_swizzle_off;
#endif

__device__ __forceinline__ uint64_t sdesc_sf(uint32_t addr) {
    return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (static_cast<uint64_t>(128u >> 4) << 16) |
           (static_cast<uint64_t>(128u >> 4) << 32) | (1ull << 46);
}

__device__ __forceinline__ uint64_t sdesc64_km(uint32_t addr) {
    return static_cast<uint64_t>((addr & 0x3FFFFu) >> 4) | (1ull << 16) |
           (static_cast<uint64_t>(512u >> 4) << 32) | (1ull << 46) | (4ull << 61);
}

__device__ constexpr uint32_t idesc_mxf8(uint32_t n, uint32_t sf_id) {
    return ((sf_id & 3u) << 4) | ((n >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | ((sf_id & 3u) << 29);
}

__device__ constexpr uint32_t idesc_fp8(uint32_t n, uint32_t b_major = 0) {
    return (1u << 4) | (b_major << 16) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}

#if TF_QV_TC
__device__ __forceinline__ void cp_sf_e(uint32_t tmem_col, uint64_t sdesc) {
    asm volatile(
        "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
        "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n" ::"r"(tmem_col),
        "l"(sdesc)
        : "memory");
}

__device__ __forceinline__ void mma_mxf8_e(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa,
                                           uint32_t sfb, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %6, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void mma_f8_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
        "r"(a), "l"(b), "r"(idesc), "r"(acc)
        : "memory");
}

__device__ __forceinline__ void mma_f8_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
    asm volatile(
        "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t"
        "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
        "l"(a), "l"(b), "r"(idesc), "r"(acc)
        : "memory");
}
#endif

__device__ __forceinline__ uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
    const uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
    const uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__device__ __forceinline__ float2 qv_rope_cs(int coord, int inv_i, const float2* __restrict__ ROPE_CS,
                                             const float* __restrict__ INV) {
    (void)INV;
    return __ldg(ROPE_CS + (coord & 255) * 18 + inv_i);
}

__device__ __forceinline__ void qv_rot_bf2(uint32_t lo_w, uint32_t hi_w, float2 cs0, float2 cs1, uint32_t& out_lo,
                                           uint32_t& out_hi) {
    const float q0a = __uint_as_float(lo_w << 16);
    const float q0b = __uint_as_float(lo_w & 0xFFFF0000u);
    const float q1a = __uint_as_float(hi_w << 16);
    const float q1b = __uint_as_float(hi_w & 0xFFFF0000u);
    out_lo = bf2_pack(q0a * cs0.x - q1a * cs0.y, q0b * cs1.x - q1b * cs1.y);
    out_hi = bf2_pack(q1a * cs0.x + q0a * cs0.y, q1b * cs1.x + q0b * cs1.y);
}

// ============================================================================
// Stage B1: Fused 2D RoPE + tcgen05 BF16 Flash Attention (HD=72 and HD=64).
// Reads directly from raw cuBLASLt QKV [rows, 3*D], HW [rows, 2], and 9 KB L1-resident ROPE_CS [256, 18].
// Eliminates tf_qv_qkv_rope_bf16_v2 launch AND 17.10 MB q/k/v DRAM scratch buffers!
// ============================================================================
template <int HD, bool OUT_MX8>
__device__ __forceinline__ void fwd_impl_v3_rope(const __nv_bfloat16* __restrict__ QKV, const int* __restrict__ HW,
                                                 const float2* __restrict__ ROPE_CS, const float* __restrict__ INV,
                                                 void* __restrict__ OUT, uint8_t* __restrict__ OUT_SF,
                                                 const int4* __restrict__ TILES, int rows, int heads, float scale) {
#if TF_QV_TC
    constexpr int BT = 64;
    constexpr int HALF = HD >> 1;                    // 36 for 72, 32 for 64
    constexpr int PAIRS = HALF >> 1;                 // 18 for 72, 16 for 64
    constexpr int HD_CHUNKS = (HD + 63) / 64;        // 2 for 72, 1 for 64
    constexpr int QK_KSTEPS = (HD + 15) / 16;        // 5 for 72, 4 for 64
    constexpr int PV_N = (HD + 15) & ~15;            // 80 for 72, 64 for 64
    constexpr int HD_MX_PAD = (HD == 72) ? 96 : 64;  // per-head 32-aligned cols for fused MXFP8 epilogue
    constexpr int KS = 2;
    constexpr int VS = 2;
    constexpr int CHUNK_B = BT * 64 * 2;             // 8192 B
    constexpr int K_STG = HD_CHUNKS * CHUNK_B;       // 16384 B for 72, 8192 B for 64
    constexpr int V_STG = K_STG;
    constexpr int P_BUF = 128 * BT * 2;              // 16384 B
    constexpr int S_K = 0;
    constexpr int S_V = S_K + KS * K_STG;
    constexpr int S_P = S_V + VS * V_STG;
    constexpr int S_BAR = S_P + 2 * P_BUF;           // 98304 B (72) or 65536 B (64)
    constexpr int NBAR = 1 + 2 * KS + 2 * VS + 8;

    constexpr uint32_t T_O = 0;
    constexpr uint32_t T_S0 = 80;
    constexpr uint32_t T_S1 = 144;
    constexpr uint32_t T_Q = 208;

    extern __shared__ __align__(128) unsigned char sm_f[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y;
    const int4 tile_desc = TILES[blockIdx.x];
    const int s0 = tile_desc.x;
    const int seg_len = tile_desc.y;
    const int q_off = tile_desc.z;
    const int ntiles = (seg_len + BT - 1) / BT;
    if (ntiles <= 0) return;

    const int D = heads * HD;
    const long long qkv_stride = static_cast<long long>(3 * D);

    const uint32_t base = su32(sm_f);
    const uint32_t b_qr = base + S_BAR;
    const uint32_t b_kf = b_qr + 8;
    const uint32_t b_ke = b_kf + 8 * KS;
    const uint32_t b_vf = b_ke + 8 * KS;
    const uint32_t b_ve = b_vf + 8 * VS;
    const uint32_t b_sf = b_ve + 8 * VS;
    const uint32_t b_se = b_sf + 16;
    const uint32_t b_pf = b_se + 16;
    const uint32_t b_or = b_pf + 16;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);

    if (tid == 0) {
        bar_init(b_qr, 4);
        for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 2); bar_init(b_ke + 8 * i, 1); }
        for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 2); bar_init(b_ve + 8 * i, 1); }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_sf + 8 * i, 1);
            bar_init(b_se + 8 * i, 4);
            bar_init(b_pf + 8 * i, 4);
            bar_init(b_or + 8 * i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 6) tm_alloc(su32(slot), 256);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp < 4) {
        const int qi = q_off + tid;
        const bool valid = qi < seg_len;
        const uint32_t lane_off = static_cast<uint32_t>(32 * warp) << 16;
        const uint32_t tO = tm + lane_off + T_O;
        const uint32_t tQ = tm + lane_off + T_Q;

        // Fused Q load from QKV + in-register 2D RoPE -> TMEM T_Q (zero extra registers!).
        {
            uint32_t v0[32];
            uint32_t v1[16];
            if (valid) {
                const long long grow = static_cast<long long>(s0 + qi);
                const __nv_bfloat16* qp = QKV + grow * qkv_stride + head * HD;
                const int ph = HW[grow * 2];
                const int pw = HW[grow * 2 + 1];
#pragma unroll
                for (int g4 = 0; g4 < 8; ++g4) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + g4 * 8);
                    v0[4 * g4 + 0] = w.x; v0[4 * g4 + 1] = w.y; v0[4 * g4 + 2] = w.z; v0[4 * g4 + 3] = w.w;
                }
                if constexpr (HD == 72) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + 64);
                    v1[0] = w.x; v1[1] = w.y; v1[2] = w.z; v1[3] = w.w;
#pragma unroll
                    for (int i = 4; i < 16; ++i) v1[i] = 0u;
#pragma unroll
                    for (int p = 0; p < 18; ++p) {
                        const int j0 = p << 1;
                        const int coord = (j0 < 18) ? ph : pw;
                        const int inv_i = (j0 < 18) ? j0 : (j0 - 18);
                        const float2 cs0 = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                        const float2 cs1 = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                        const uint32_t hi_w = (p < 14) ? v0[p + 18] : v1[p - 14];
                        uint32_t rlo, rhi;
                        qv_rot_bf2(v0[p], hi_w, cs0, cs1, rlo, rhi);
                        v0[p] = rlo;
                        if (p < 14) v0[p + 18] = rhi;
                        else v1[p - 14] = rhi;
                    }
                } else {
#pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        const int j0 = p << 1;
                        const int coord = (j0 < 16) ? ph : pw;
                        const int inv_i = (j0 < 16) ? j0 : (j0 - 16);
                        const float2 cs0 = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                        const float2 cs1 = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                        uint32_t rlo, rhi;
                        qv_rot_bf2(v0[p], v0[p + 16], cs0, cs1, rlo, rhi);
                        v0[p] = rlo;
                        v0[p + 16] = rhi;
                    }
                }
            } else {
#pragma unroll
                for (int i = 0; i < 32; ++i) v0[i] = 0u;
                if constexpr (HD == 72) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) v1[i] = 0u;
                }
            }
            st32(tQ, v0);
            if constexpr (HD == 72) st16(tQ + 32, v1);
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_qr);
        }

        const float scale_log2 = scale * 1.4426950408889634f;
        float m_run = -INFINITY;
        float l_run = 0.0f;

        for (int tile = 0; tile < ntiles; ++tile) {
            const int sb = tile & 1;
            const uint32_t tS = tm + lane_off + (sb ? T_S1 : T_S0);
            bar_wait(b_sf + 8 * sb, (tile >> 1) & 1);
            tc_after();
            uint32_t raw[2][32];
            ld32(tS + 0, raw[0]);
            ld32(tS + 32, raw[1]);
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_se + 8 * sb);

            const int rem = min(BT, seg_len - tile * BT);
            float tm_max = -INFINITY;
            if (rem == BT) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = __fmul_rn(__uint_as_float(raw[q][i]), scale_log2);
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = (q * 32 + i < rem) ? __fmul_rn(__uint_as_float(raw[q][i]), scale_log2)
                                                            : -INFINITY;
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            }
            const float next_m = fmaxf(m_run, tm_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(m_run, next_m));
            float sum_p = 0.0f;
            unsigned char* p_row = sm_f + S_P + sb * P_BUF + tid * 128;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int q = c >> 2;
                const int b0 = (c & 3) * 8;
                uint32_t w[4];
#pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const float p0 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair]), next_m));
                    const float p1 = ex2_approx(__fsub_rn(__uint_as_float(raw[q][b0 + 2 * pair + 1]), next_m));
                    sum_p = __fadd_rn(__fadd_rn(sum_p, p0), p1);
                    w[pair] = bf2_pack(p0, p1);
                }
                *reinterpret_cast<uint4*>(p_row + ((c ^ (tid & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
            }
            l_run = __fmaf_rn(l_run, alpha, sum_p);
            m_run = next_m;

            if (tile > 0) {
                const int pb = (tile - 1) & 1;
                bar_wait(b_or + 8 * pb, ((tile - 1) >> 1) & 1);
                tc_after();
                if (__any_sync(0xffffffffu, alpha != 1.0f)) {
                    for (int c = 0; c < 2; ++c) {
                        uint32_t ov[32];
                        ld32(tO + 32 * c, ov);
#pragma unroll
                        for (int i = 0; i < 32; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st32(tO + 32 * c, ov);
                    }
                    if constexpr (HD == 72) {
                        uint32_t ov[16];
                        ld16(tO + 64, ov);
#pragma unroll
                        for (int i = 0; i < 16; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), alpha));
                        st16(tO + 64, ov);
                    }
                    st_wait();
                }
                tc_before();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_pf + 8 * sb);
        }

        // Epilogue: normalize O / l_run -> BF16 or fused MXFP8 + swizzled UE8M0.
        {
            const int lb = (ntiles - 1) & 1;
            bar_wait(b_or + 8 * lb, ((ntiles - 1) >> 1) & 1);
            tc_after();
            const float inv_l = 1.0f / l_run;
            if constexpr (!OUT_MX8) {
                __nv_bfloat16* out_row =
                    reinterpret_cast<__nv_bfloat16*>(OUT) + (static_cast<long long>(s0 + qi) * heads + head) * HD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
#pragma unroll
                        for (int g4 = 0; g4 < 4; ++g4) {
                            uint32_t w[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int idx = 8 * g4 + 2 * p;
                                w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[idx]), inv_l),
                                                __fmul_rn(__uint_as_float(ov[idx + 1]), inv_l));
                            }
                            *reinterpret_cast<uint4*>(out_row + 32 * c + 8 * g4) = make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint32_t w[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[2 * p]), inv_l),
                                            __fmul_rn(__uint_as_float(ov[2 * p + 1]), inv_l));
                        }
                        *reinterpret_cast<uint4*>(out_row + 64) = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
            } else {
                const int k_pad = ((heads * HD_MX_PAD) + 127) & ~127;
                const int cp = k_pad >> 5;
                const int rp = (rows + 127) & ~127;
                const int blk_per_head = HD_MX_PAD >> 5;
                const long long grow = static_cast<long long>(s0 + qi);
                uint8_t* out_q_row = reinterpret_cast<uint8_t*>(OUT) + grow * k_pad + head * HD_MX_PAD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 0) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 16) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + c, cp)] = sf;
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant8_pad32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 64) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 80) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + 2, cp)] = sf;
                    }
                }
                if (s0 + seg_len == rows && q_off + 128 >= seg_len) {
                    const int pad_row = rows + tid;
                    if (pad_row < rp) {
#pragma unroll
                        for (int b = 0; b < blk_per_head; ++b) {
                            OUT_SF[sf_swizzle_off(pad_row, head * blk_per_head + b, cp)] = 127u;
                        }
                    }
                }
            }
        }
    } else if (warp < 6) {
        // Warps 4..5: Mechanism 3A â€” async cp.async.cg raw K & V overlapped + warp-loaded HW + 4-row pipelined in-place SMEM RoPE!
        const int lw = warp - 4;
        const int r_in_4 = lane >> 3;
        const int col8 = lane & 7;
        const int qw = lane >> 3;
        const int in_qw = lane & 7;
        const int r16 = (qw >> 1) * 8 + ((in_qw >> 1) * 2) + (qw & 1);
        const int c2 = lane & 1;
        const __nv_bfloat16* kbase = QKV + static_cast<long long>(s0) * qkv_stride + D + head * HD;
        const __nv_bfloat16* vbase = QKV + static_cast<long long>(s0) * qkv_stride + 2 * D + head * HD;

        auto issue_raw_kv = [&](uint32_t dst_stage, const __nv_bfloat16* kv_base, int tile_idx) {
            const int row0 = tile_idx * BT + lw * 32;
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                const int n = lw * 32 + step * 4 + r_in_4;
                const int kv_i = row0 + step * 4 + r_in_4;
                const bool ok = kv_i < seg_len;
                const __nv_bfloat16* rp = kv_base + static_cast<long long>(ok ? kv_i : 0) * qkv_stride;
                cp16z(dst_stage + n * 128 + ((col8 ^ (n & 7)) << 4), rp + col8 * 8, ok);
            }
            if constexpr (HD == 72) {
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const int n = lw * 32 + step * 16 + r16;
                    const int kv_i = row0 + step * 16 + r16;
                    const bool ok = kv_i < seg_len;
                    const __nv_bfloat16* rp = kv_base + static_cast<long long>(ok ? kv_i : 0) * qkv_stride;
                    // CRITICAL: c2 == 1 (cols 72..79) must ALWAYS zero-pad (rp+72 belongs to head+1!).
                    cp16z(dst_stage + CHUNK_B + n * 128 + ((c2 ^ (n & 7)) << 4), rp + 64, ok && (c2 == 0));
                }
            }
            cp_commit();
        };

        auto rotate_k_smem = [&](unsigned char* dst_stage, int tile_idx) {
            const int row0 = tile_idx * BT + lw * 32;
            const int kv_lane = row0 + lane;
            const int2 hw_lane = (kv_lane < seg_len)
                                     ? *reinterpret_cast<const int2*>(HW + static_cast<long long>(s0 + kv_lane) * 2)
                                     : make_int2(0, 0);
            if constexpr (HD == 64) {
                const int sub = lane >> 4;
                const int p = lane & 15;
                const int j0 = p << 1;
                const int c_lo = j0;
                const int c_hi = j0 + 32;
                const int inv_i = (j0 < 16) ? j0 : (j0 - 16);
                const bool use_w = (j0 >= 16);
                for (int g = 0; g < 4; ++g) {
                    uint32_t klo[4], khi[4];
                    float2 cs0[4], cs1[4];
                    int off_lo[4], off_hi[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int r = (g * 4 + u) * 2 + sub;
                        const int n = lw * 32 + r;
                        const int sw = n & 7;
                        const int ph_r = __shfl_sync(0xffffffffu, hw_lane.x, r);
                        const int pw_r = __shfl_sync(0xffffffffu, hw_lane.y, r);
                        const int coord = use_w ? pw_r : ph_r;
                        cs0[u] = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                        cs1[u] = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                        off_lo[u] = n * 128 + (((c_lo >> 3) ^ sw) << 4) + ((c_lo & 7) << 1);
                        off_hi[u] = n * 128 + (((c_hi >> 3) ^ sw) << 4) + ((c_hi & 7) << 1);
                        klo[u] = *reinterpret_cast<const uint32_t*>(dst_stage + off_lo[u]);
                        khi[u] = *reinterpret_cast<const uint32_t*>(dst_stage + off_hi[u]);
                    }
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t rlo, rhi;
                        qv_rot_bf2(klo[u], khi[u], cs0[u], cs1[u], rlo, rhi);
                        *reinterpret_cast<uint32_t*>(dst_stage + off_lo[u]) = rlo;
                        *reinterpret_cast<uint32_t*>(dst_stage + off_hi[u]) = rhi;
                    }
                }
            } else {
                const int j0 = lane << 1;
                const int c_lo = j0;
                const int c_hi = j0 + 36;
                const int inv_i = (j0 < 18) ? j0 : (j0 - 18);
                const bool use_w = (j0 >= 18);
                const bool active = lane < PAIRS;
                const int lo_blk = c_lo >> 3;
                const int lo_rem = (c_lo & 7) << 1;
                const bool hi_in_c0 = c_hi < 64;
                const int hi_blk = hi_in_c0 ? (c_hi >> 3) : 0;
                const int hi_rem = hi_in_c0 ? ((c_hi & 7) << 1) : ((c_hi - 64) << 1);
                const int hi_chunk = hi_in_c0 ? 0 : CHUNK_B;
                for (int g = 0; g < 8; ++g) {
                    uint32_t klo[4], khi[4];
                    float2 cs0[4], cs1[4];
                    int off_lo[4], off_hi[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        const int r = g * 4 + u;
                        const int n = lw * 32 + r;
                        const int sw = n & 7;
                        const int ph_r = __shfl_sync(0xffffffffu, hw_lane.x, r);
                        const int pw_r = __shfl_sync(0xffffffffu, hw_lane.y, r);
                        const int coord = use_w ? pw_r : ph_r;
                        if (active) {
                            cs0[u] = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                            cs1[u] = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                            off_lo[u] = n * 128 + ((lo_blk ^ sw) << 4) + lo_rem;
                            off_hi[u] = hi_chunk + n * 128 + ((hi_blk ^ sw) << 4) + hi_rem;
                            klo[u] = *reinterpret_cast<const uint32_t*>(dst_stage + off_lo[u]);
                            khi[u] = *reinterpret_cast<const uint32_t*>(dst_stage + off_hi[u]);
                        }
                    }
                    if (active) {
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            uint32_t rlo, rhi;
                            qv_rot_bf2(klo[u], khi[u], cs0[u], cs1[u], rlo, rhi);
                            *reinterpret_cast<uint32_t*>(dst_stage + off_lo[u]) = rlo;
                            *reinterpret_cast<uint32_t*>(dst_stage + off_hi[u]) = rhi;
                        }
                    }
                }
            }
        };

        bar_wait(b_ke + 0, 1);
        issue_raw_kv(base + S_K, kbase, 0);
        cp_wait0();
        __syncwarp();
        rotate_k_smem(sm_f + S_K, 0);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 0);

        for (int tile = 0; tile < ntiles; ++tile) {
            const int v_slot = tile % VS;
            bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
            issue_raw_kv(base + S_V + v_slot * V_STG, vbase, tile);

            if (tile + 1 < ntiles) {
                const int nt = tile + 1;
                const int nk_slot = nt % KS;
                bar_wait(b_ke + 8 * nk_slot, ((nt / KS) & 1) ^ 1);
                issue_raw_kv(base + S_K + nk_slot * K_STG, kbase, nt);
                cp_wait1();
                proxy_fence();
                __syncwarp();
                if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
                cp_wait0();
                __syncwarp();
                rotate_k_smem(sm_f + S_K + nk_slot * K_STG, nt);
                proxy_fence();
                __syncwarp();
                if (lane == 0) bar_arrive(b_kf + 8 * nk_slot);
            } else {
                cp_wait0();
                proxy_fence();
                __syncwarp();
                if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
            }
        }
    } else {
        // Warp 6: dedicated tcgen05 MMA warp (identical to fwd_impl_v2).
        const uint32_t id_qk = idesc_bf16(BT, 0);
        const uint32_t id_pv = idesc_bf16(PV_N, 1);
        bar_wait(b_qr, 0);
        tc_after();
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS, sb = tile & 1;
            bar_wait(b_se + 8 * sb, ((tile >> 1) & 1) ^ 1);
            bar_wait(b_kf + 8 * k_slot, (tile / KS) & 1);
            tc_after();
            const uint32_t tS = tm + (sb ? T_S1 : T_S0);
            const uint32_t ks_addr = base + S_K + k_slot * K_STG;
#pragma unroll
            for (int k = 0; k < QK_KSTEPS; ++k) {
                mma_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * CHUNK_B + (k & 3) * 32), id_qk,
                      k > 0 ? 1u : 0u);
            }
            commit_e(b_ke + 8 * k_slot);
            commit_e(b_sf + 8 * sb);

            if (tile > 0) {
                const int ptile = tile - 1;
                const int pb = ptile & 1, v_slot = ptile % VS;
                bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
                bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
                tc_after();
                const uint32_t p_addr = base + S_P + pb * P_BUF;
                const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
                for (int k = 0; k < BT / 16; ++k) {
                    mma_s(tm + T_O, sdesc128_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u),
                          id_pv, (ptile > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_ve + 8 * v_slot);
                commit_e(b_or + 8 * pb);
            }
        }
        {
            const int ptile = ntiles - 1;
            const int pb = ptile & 1, v_slot = ptile % VS;
            bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
            bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
            tc_after();
            const uint32_t p_addr = base + S_P + pb * P_BUF;
            const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
            for (int k = 0; k < BT / 16; ++k) {
                mma_s(tm + T_O, sdesc128_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 2048, CHUNK_B, 1024u), id_pv,
                      (ptile > 0 || k > 0) ? 1u : 0u);
            }
            commit_e(b_ve + 8 * v_slot);
            commit_e(b_or + 8 * pb);
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 6) tm_dealloc(tm, 256);
#else
    __trap();
#endif
}

// ============================================================================
// Stage B5 (Opt-In Separate Flag TF_THOR_V19_VIT_ATTN_FP8=1):
// Full FP8 e4m3 (516 TF kind::f8f6f4) Fused 2D RoPE Attention + MXFP8 Epilogue.
// Per-token dynamic Q, K, V scales + per-row adaptive P*v_scale online softmax -> 50.25 KiB SMEM, 2 CTAs/SM!
// ============================================================================
template <int HD, bool OUT_MX8>
__device__ __forceinline__ void fwd_impl_v3_rope_fp8(const __nv_bfloat16* __restrict__ QKV, const int* __restrict__ HW,
                                                     const float2* __restrict__ ROPE_CS, const float* __restrict__ INV,
                                                     void* __restrict__ OUT, uint8_t* __restrict__ OUT_SF,
                                                     const int4* __restrict__ TILES, int rows, int heads, float scale) {
#if TF_QV_TC
    constexpr int BT = 64;
    constexpr int PAIRS = (HD >> 2);                 // 18 for 72, 16 for 64
    constexpr int QK_KSTEPS = (HD + 31) / 32;        // 3 for 72 (96B), 2 for 64 (64B)
    constexpr int PV_N = (HD + 15) & ~15;            // 80 for 72, 64 for 64
    constexpr int HD_MX_PAD = (HD == 72) ? 96 : 64;
    constexpr int KS = 2;
    constexpr int VS = 2;
    constexpr int KV_STG = BT * 128;                 // 8192 B (64 rows x 128B E4M3)
    constexpr int P_BUF = 128 * BT;                  // 8192 B (128 rows x 64B E4M3)
    constexpr int S_K = 0;
    constexpr int S_V = S_K + KS * KV_STG;           // 16384
    constexpr int S_P = S_V + VS * KV_STG;           // 32768
    constexpr int S_KSC = S_P + 2 * P_BUF;           // 49152 (4 * 64 * 4 = 1024 B, 4-buffered -> zero race with b_ke!)
    constexpr int S_VSC = S_KSC + 4 * BT * 4;        // 50176 (2 * 64 * 4 = 512 B)
    constexpr int S_BAR = S_VSC + VS * BT * 4;       // 50688 B (~49.5 KiB!)
    constexpr int NBAR = 1 + 2 * KS + 2 * VS + 8;

    constexpr uint32_t T_O = 0;     // 80 cols (0..79)
    constexpr uint32_t T_S0 = 80;   // 64 cols (80..143)
    constexpr uint32_t T_S1 = 144;  // 64 cols (144..207)
    constexpr uint32_t T_Q = 208;   // 24 cols (208..231, holds 96 E4M3 bytes!)

    extern __shared__ __align__(128) unsigned char sm_f[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int head = blockIdx.y;
    const int4 tile_desc = TILES[blockIdx.x];
    const int s0 = tile_desc.x;
    const int seg_len = tile_desc.y;
    const int q_off = tile_desc.z;
    const int ntiles = (seg_len + BT - 1) / BT;
    if (ntiles <= 0) return;

    const int D = heads * HD;
    const long long qkv_stride = static_cast<long long>(3 * D);

    const uint32_t base = su32(sm_f);
    const uint32_t b_qr = base + S_BAR;
    const uint32_t b_kf = b_qr + 8;
    const uint32_t b_ke = b_kf + 8 * KS;
    const uint32_t b_vf = b_ke + 8 * KS;
    const uint32_t b_ve = b_vf + 8 * VS;
    const uint32_t b_sf = b_ve + 8 * VS;
    const uint32_t b_se = b_sf + 16;
    const uint32_t b_pf = b_se + 16;
    const uint32_t b_or = b_pf + 16;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);
    float* s_ksc = reinterpret_cast<float*>(sm_f + S_KSC);
    float* s_vsc = reinterpret_cast<float*>(sm_f + S_VSC);

    if (tid == 0) {
        bar_init(b_qr, 4);
        for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 2); bar_init(b_ke + 8 * i, 1); }
        for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 2); bar_init(b_ve + 8 * i, 1); }
        for (int i = 0; i < 2; ++i) {
            bar_init(b_sf + 8 * i, 1);
            bar_init(b_se + 8 * i, 4);
            bar_init(b_pf + 8 * i, 4);
            bar_init(b_or + 8 * i, 1);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 6) tm_alloc(su32(slot), 256);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp < 4) {
        const int qi = q_off + tid;
        const bool valid = qi < seg_len;
        const uint32_t lane_off = static_cast<uint32_t>(32 * warp) << 16;
        const uint32_t tO = tm + lane_off + T_O;
        const uint32_t tQ = tm + lane_off + T_Q;

        // Fused Q load + 2D RoPE + per-token dynamic E4M3 quantization -> TMEM T_Q (24 cols = 96B).
        float q_sc = 1.0f;
        {
            uint32_t qbuf[32];
            uint32_t qhi_tail[4] = {0u, 0u, 0u, 0u};
            if (valid) {
                const long long grow = static_cast<long long>(s0 + qi);
                const __nv_bfloat16* qp = QKV + grow * qkv_stride + head * HD;
                const int ph = HW[grow * 2];
                const int pw = HW[grow * 2 + 1];
#pragma unroll
                for (int g4 = 0; g4 < 8; ++g4) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + g4 * 8);
                    qbuf[4 * g4 + 0] = w.x; qbuf[4 * g4 + 1] = w.y; qbuf[4 * g4 + 2] = w.z; qbuf[4 * g4 + 3] = w.w;
                }
                if constexpr (HD == 72) {
                    const uint4 w = *reinterpret_cast<const uint4*>(qp + 64);
                    qhi_tail[0] = w.x; qhi_tail[1] = w.y; qhi_tail[2] = w.z; qhi_tail[3] = w.w;
                }
                float amax = 0.0f;
#pragma unroll
                for (int p = 0; p < PAIRS; ++p) {
                    const int j0 = p << 1;
                    const int coord = (j0 < PAIRS) ? ph : pw;
                    const int inv_i = (j0 < PAIRS) ? j0 : (j0 - PAIRS);
                    const float2 cs0 = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                    const float2 cs1 = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                    const uint32_t lo_w = qbuf[p];
                    const uint32_t hi_w = (HD == 72) ? ((p < 14) ? qbuf[p + 18] : qhi_tail[p - 14]) : qbuf[p + 16];
                    const float a0 = __uint_as_float(lo_w << 16), a1 = __uint_as_float(lo_w & 0xFFFF0000u);
                    const float b0 = __uint_as_float(hi_w << 16), b1 = __uint_as_float(hi_w & 0xFFFF0000u);
                    const float r0 = a0 * cs0.x - b0 * cs0.y;
                    const float r1 = a1 * cs1.x - b1 * cs1.y;
                    const float r2 = b0 * cs0.x + a0 * cs0.y;
                    const float r3 = b1 * cs1.x + a1 * cs1.y;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))));
                    qbuf[p] = bf2_pack(r0, r1);
                    if constexpr (HD == 72) {
                        if (p < 14) qbuf[p + 18] = bf2_pack(r2, r3);
                        else qhi_tail[p - 14] = bf2_pack(r2, r3);
                    } else {
                        qbuf[p + 16] = bf2_pack(r2, r3);
                    }
                }
                q_sc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
                // Compute q8_0 / q8_1 inside valid, then execute warp-synchronous st16 UNCONDITIONALLY!
            }
            uint32_t q8_0[16];
            uint32_t q8_1[16];
            if (valid) {
                const float inv_q = 1.0f / q_sc;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const uint32_t w0 = qbuf[2 * i], w1 = qbuf[2 * i + 1];
                    q8_0[i] = f4_to_e4m3x4(__uint_as_float(w0 << 16) * inv_q,
                                           __uint_as_float(w0 & 0xFFFF0000u) * inv_q,
                                           __uint_as_float(w1 << 16) * inv_q,
                                           __uint_as_float(w1 & 0xFFFF0000u) * inv_q);
                }
                if constexpr (HD == 72) {
                    q8_1[0] = f4_to_e4m3x4(__uint_as_float(qhi_tail[0] << 16) * inv_q,
                                           __uint_as_float(qhi_tail[0] & 0xFFFF0000u) * inv_q,
                                           __uint_as_float(qhi_tail[1] << 16) * inv_q,
                                           __uint_as_float(qhi_tail[1] & 0xFFFF0000u) * inv_q);
                    q8_1[1] = f4_to_e4m3x4(__uint_as_float(qhi_tail[2] << 16) * inv_q,
                                           __uint_as_float(qhi_tail[2] & 0xFFFF0000u) * inv_q,
                                           __uint_as_float(qhi_tail[3] << 16) * inv_q,
                                           __uint_as_float(qhi_tail[3] & 0xFFFF0000u) * inv_q);
#pragma unroll
                    for (int i = 2; i < 16; ++i) q8_1[i] = 0u;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) { q8_0[i] = 0u; q8_1[i] = 0u; }
            }
            st16(tQ, q8_0);
            if constexpr (HD == 72) st16(tQ + 16, q8_1);
            st_wait();
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(b_qr);
        }

        const float q_scale_log2 = q_sc * scale * 1.4426950408889634f;
        float m_run = -INFINITY;
        float l_run = 0.0f;
        float o_scale = 1e-30f;
        const int sw64 = (tid >> 1) & 3;

        for (int tile = 0; tile < ntiles; ++tile) {
            const int sb = tile & 1;
            const int v_slot = tile % VS;
            const uint32_t tS = tm + lane_off + (sb ? T_S1 : T_S0);
            bar_wait(b_sf + 8 * sb, (tile >> 1) & 1);
            bar_wait(b_vf + 8 * v_slot, (tile / VS) & 1);
            tc_after();
            uint32_t raw[2][32];
            ld32(tS + 0, raw[0]);
            ld32(tS + 32, raw[1]);
            tc_before();

            const float* ksc_tile = s_ksc + (tile & 3) * BT;
            const float* vsc_tile = s_vsc + v_slot * BT;
            const int rem = min(BT, seg_len - tile * BT);
            float tm_max = -INFINITY;
            if (rem == BT) {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float sv = __fmul_rn(__fmul_rn(__uint_as_float(raw[q][i]), q_scale_log2),
                                                   ksc_tile[q * 32 + i]);
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            } else {
#pragma unroll
                for (int q = 0; q < 2; ++q) {
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const int ki = q * 32 + i;
                        const float sv = (ki < rem) ? __fmul_rn(__fmul_rn(__uint_as_float(raw[q][i]), q_scale_log2),
                                                                ksc_tile[ki])
                                                    : -INFINITY;
                        raw[q][i] = __float_as_uint(sv);
                        tm_max = fmaxf(tm_max, sv);
                    }
                }
            }
            // Arrive b_se AFTER reading s_ksc[tile & 3] -> guarantees tile+4 loader cannot overwrite s_ksc[tile & 3]!
            __syncwarp();
            if (lane == 0) bar_arrive(b_se + 8 * sb);
            const float next_m = fmaxf(m_run, tm_max);
            const float alpha = (m_run == -INFINITY) ? 0.0f : ex2_approx(__fsub_rn(m_run, next_m));
            float sum_p = 0.0f;
            float max_pv = 0.0f;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float pv = ex2_approx(__fsub_rn(__uint_as_float(raw[q][i]), next_m));
                    sum_p = __fadd_rn(sum_p, pv);
                    const float pw = __fmul_rn(pv, vsc_tile[q * 32 + i]);
                    raw[q][i] = __float_as_uint(pw);
                    max_pv = fmaxf(max_pv, pw);
                }
            }
            const float p_sc_t = fmaxf(max_pv * (1.0f / 448.0f), 1e-30f);
            const float new_o_scale = (tile == 0) ? p_sc_t : fmaxf(__fmul_rn(o_scale, alpha), p_sc_t);
            const float o_mult = (tile == 0) ? 0.0f : (__fmul_rn(o_scale, alpha) / new_o_scale);
            const float inv_o = 1.0f / new_o_scale;

            unsigned char* p_row = sm_f + S_P + sb * P_BUF + tid * 64;
#pragma unroll
            for (int col4 = 0; col4 < 4; ++col4) {
                const int q = col4 >> 1;
                const int b0 = (col4 & 1) * 16;
                uint32_t qv[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int i0 = b0 + g * 4;
                    qv[g] = f4_to_e4m3x4(__fmul_rn(__uint_as_float(raw[q][i0 + 0]), inv_o),
                                         __fmul_rn(__uint_as_float(raw[q][i0 + 1]), inv_o),
                                         __fmul_rn(__uint_as_float(raw[q][i0 + 2]), inv_o),
                                         __fmul_rn(__uint_as_float(raw[q][i0 + 3]), inv_o));
                }
                *reinterpret_cast<uint4*>(p_row + ((col4 ^ sw64) << 4)) = make_uint4(qv[0], qv[1], qv[2], qv[3]);
            }
            l_run = __fmaf_rn(l_run, alpha, sum_p);
            m_run = next_m;
            o_scale = new_o_scale;

            if (tile > 0) {
                const int pb = (tile - 1) & 1;
                bar_wait(b_or + 8 * pb, ((tile - 1) >> 1) & 1);
                tc_after();
                if (__any_sync(0xffffffffu, o_mult != 1.0f)) {
                    for (int c = 0; c < 2; ++c) {
                        uint32_t ov[32];
                        ld32(tO + 32 * c, ov);
#pragma unroll
                        for (int i = 0; i < 32; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), o_mult));
                        st32(tO + 32 * c, ov);
                    }
                    if constexpr (HD == 72) {
                        uint32_t ov[16];
                        ld16(tO + 64, ov);
#pragma unroll
                        for (int i = 0; i < 16; ++i) ov[i] = __float_as_uint(__fmul_rn(__uint_as_float(ov[i]), o_mult));
                        st16(tO + 64, ov);
                    }
                    st_wait();
                }
                tc_before();
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_pf + 8 * sb);
        }

        // Epilogue: normalize O * (o_scale / l_run) -> BF16 or fused MXFP8 + swizzled UE8M0.
        {
            const int lb = (ntiles - 1) & 1;
            bar_wait(b_or + 8 * lb, ((ntiles - 1) >> 1) & 1);
            tc_after();
            const float inv_l = o_scale / l_run;
            if constexpr (!OUT_MX8) {
                __nv_bfloat16* out_row =
                    reinterpret_cast<__nv_bfloat16*>(OUT) + (static_cast<long long>(s0 + qi) * heads + head) * HD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
#pragma unroll
                        for (int g4 = 0; g4 < 4; ++g4) {
                            uint32_t w[4];
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                const int idx = 8 * g4 + 2 * p;
                                w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[idx]), inv_l),
                                                __fmul_rn(__uint_as_float(ov[idx + 1]), inv_l));
                            }
                            *reinterpret_cast<uint4*>(out_row + 32 * c + 8 * g4) = make_uint4(w[0], w[1], w[2], w[3]);
                        }
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint32_t w[4];
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            w[p] = bf2_pack(__fmul_rn(__uint_as_float(ov[2 * p]), inv_l),
                                            __fmul_rn(__uint_as_float(ov[2 * p + 1]), inv_l));
                        }
                        *reinterpret_cast<uint4*>(out_row + 64) = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
            } else {
                const int k_pad = ((heads * HD_MX_PAD) + 127) & ~127;
                const int cp = k_pad >> 5;
                const int rp = (rows + 127) & ~127;
                const int blk_per_head = HD_MX_PAD >> 5;
                const long long grow = static_cast<long long>(s0 + qi);
                uint8_t* out_q_row = reinterpret_cast<uint8_t*>(OUT) + grow * k_pad + head * HD_MX_PAD;
                for (int c = 0; c < 2; ++c) {
                    uint32_t ov[32];
                    ld32(tO + 32 * c, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 0) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 32 * c + 16) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + c, cp)] = sf;
                    }
                }
                if constexpr (HD == 72) {
                    uint32_t ov[16];
                    ld16(tO + 64, ov);
                    if (valid) {
                        uint4 q0, q1;
                        const uint8_t sf = quant8_pad32_to_e4m3(ov, inv_l, q0, q1);
                        *reinterpret_cast<uint4*>(out_q_row + 64) = q0;
                        *reinterpret_cast<uint4*>(out_q_row + 80) = q1;
                        OUT_SF[sf_swizzle_off(grow, head * blk_per_head + 2, cp)] = sf;
                    }
                }
                if (s0 + seg_len == rows && q_off + 128 >= seg_len) {
                    const int pad_row = rows + tid;
                    if (pad_row < rp) {
#pragma unroll
                        for (int b = 0; b < blk_per_head; ++b) {
                            OUT_SF[sf_swizzle_off(pad_row, head * blk_per_head + b, cp)] = 127u;
                        }
                    }
                }
            }
        }
    } else if (warp < 6) {
        // Warps 4..5: on-the-fly K (+2D RoPE) and V dynamic E4M3 quantization into 128B-swizzled SMEM.
        const int lw = warp - 4;
        const __nv_bfloat16* kbase = QKV + static_cast<long long>(s0) * qkv_stride + D + head * HD;
        const __nv_bfloat16* vbase = QKV + static_cast<long long>(s0) * qkv_stride + 2 * D + head * HD;

        auto load_k_fp8 = [&](int k_slot, int tile_idx) {
            unsigned char* dst = sm_f + S_K + k_slot * KV_STG;
            float* dst_sc = s_ksc + (tile_idx & 3) * BT;
            const int row0 = tile_idx * BT + lw * 32;
            const int kv_lane = row0 + lane;
            const int2 hw_lane = (kv_lane < seg_len)
                                     ? *reinterpret_cast<const int2*>(HW + static_cast<long long>(s0 + kv_lane) * 2)
                                     : make_int2(0, 0);
            const int j0 = lane << 1;
            const int c_lo = j0;
            const int c_hi = j0 + (HD >> 1);
            const int inv_i = (j0 < PAIRS) ? j0 : (j0 - PAIRS);
            const bool use_w = (j0 >= PAIRS);
            const bool active = lane < PAIRS;
            for (int g = 0; g < 8; ++g) {
                uint32_t klo[4] = {0u, 0u, 0u, 0u};
                uint32_t khi[4] = {0u, 0u, 0u, 0u};
                float2 cs0[4], cs1[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = g * 4 + u;
                    const int kv_i = row0 + r;
                    const int ph_r = __shfl_sync(0xffffffffu, hw_lane.x, r);
                    const int pw_r = __shfl_sync(0xffffffffu, hw_lane.y, r);
                    const int coord = use_w ? pw_r : ph_r;
                    if (active && kv_i < seg_len) {
                        const __nv_bfloat16* kp = kbase + static_cast<long long>(kv_i) * qkv_stride;
                        cs0[u] = qv_rope_cs(coord, inv_i, ROPE_CS, INV);
                        cs1[u] = qv_rope_cs(coord, inv_i + 1, ROPE_CS, INV);
                        klo[u] = *reinterpret_cast<const uint32_t*>(kp + c_lo);
                        khi[u] = *reinterpret_cast<const uint32_t*>(kp + c_hi);
                    }
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = g * 4 + u;
                    const int n = lw * 32 + r;
                    const int kv_i = row0 + r;
                    const int sw = n & 7;
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                    float amax = 0.0f;
                    if (active && kv_i < seg_len) {
                        const float a0 = __uint_as_float(klo[u] << 16), a1 = __uint_as_float(klo[u] & 0xFFFF0000u);
                        const float b0 = __uint_as_float(khi[u] << 16), b1 = __uint_as_float(khi[u] & 0xFFFF0000u);
                        r0 = a0 * cs0[u].x - b0 * cs0[u].y;
                        r1 = a1 * cs1[u].x - b1 * cs1[u].y;
                        r2 = b0 * cs0[u].x + a0 * cs0[u].y;
                        r3 = b1 * cs1[u].x + a1 * cs1[u].y;
                        amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                    }
                    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float k_sc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
                    const float inv_k = 1.0f / k_sc;
                    if (lane == 0) dst_sc[n] = k_sc;
                    if (active) {
                        const uint16_t e_lo = static_cast<uint16_t>(
                            __nv_cvt_float2_to_fp8x2(make_float2(r0 * inv_k, r1 * inv_k), __NV_SATFINITE, __NV_E4M3));
                        const uint16_t e_hi = static_cast<uint16_t>(
                            __nv_cvt_float2_to_fp8x2(make_float2(r2 * inv_k, r3 * inv_k), __NV_SATFINITE, __NV_E4M3));
                        *reinterpret_cast<uint16_t*>(dst + n * 128 + (((c_lo >> 4) ^ sw) << 4) + (c_lo & 15)) = e_lo;
                        *reinterpret_cast<uint16_t*>(dst + n * 128 + (((c_hi >> 4) ^ sw) << 4) + (c_hi & 15)) = e_hi;
                    } else if constexpr (HD == 72) {
                        if (lane == PAIRS) {
                            *reinterpret_cast<uint64_t*>(dst + n * 128 + ((4 ^ sw) << 4) + 8) = 0ull;
                        } else if (lane == PAIRS + 1) {
                            *reinterpret_cast<uint4*>(dst + n * 128 + ((5 ^ sw) << 4)) = make_uint4(0u, 0u, 0u, 0u);
                        }
                    }
                }
            }
        };

        auto load_v_fp8 = [&](int v_slot, int tile_idx) {
            unsigned char* dst = sm_f + S_V + v_slot * KV_STG;
            float* dst_sc = s_vsc + v_slot * BT;
            const int row0 = tile_idx * BT + lw * 32;
            constexpr int VECS = HD >> 3;  // 9 for 72, 8 for 64
            const bool active = lane < VECS;
            const int c16 = lane >> 1;
            const int b8 = (lane & 1) << 3;
            for (int g = 0; g < 8; ++g) {
                uint4 wv[4];
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int kv_i = row0 + g * 4 + u;
                    wv[u] = (active && kv_i < seg_len)
                                ? *reinterpret_cast<const uint4*>(vbase + static_cast<long long>(kv_i) * qkv_stride +
                                                                  lane * 8)
                                : make_uint4(0u, 0u, 0u, 0u);
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = g * 4 + u;
                    const int n = lw * 32 + r;
                    const int sw = n & 7;
                    float f[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    float amax = 0.0f;
                    if (active) {
                        const uint4 w = wv[u];
                        f[0] = __uint_as_float(w.x << 16); f[1] = __uint_as_float(w.x & 0xFFFF0000u);
                        f[2] = __uint_as_float(w.y << 16); f[3] = __uint_as_float(w.y & 0xFFFF0000u);
                        f[4] = __uint_as_float(w.z << 16); f[5] = __uint_as_float(w.z & 0xFFFF0000u);
                        f[6] = __uint_as_float(w.w << 16); f[7] = __uint_as_float(w.w & 0xFFFF0000u);
                        amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                                     fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
                    }
                    for (int o = 8; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    const float v_sc = fmaxf(amax * (1.0f / 448.0f), 1e-30f);
                    const float inv_v = 1.0f / v_sc;
                    if (lane == 0) dst_sc[n] = v_sc;
                    if (active) {
                        const uint32_t q0 = f4_to_e4m3x4(f[0] * inv_v, f[1] * inv_v, f[2] * inv_v, f[3] * inv_v);
                        const uint32_t q1 = f4_to_e4m3x4(f[4] * inv_v, f[5] * inv_v, f[6] * inv_v, f[7] * inv_v);
                        *reinterpret_cast<uint2*>(dst + n * 128 + ((c16 ^ sw) << 4) + b8) = make_uint2(q0, q1);
                    } else if constexpr (HD == 72) {
                        if (lane == VECS) {
                            *reinterpret_cast<uint64_t*>(dst + n * 128 + ((4 ^ sw) << 4) + 8) = 0ull;
                        }
                    }
                }
            }
        };

        bar_wait(b_ke + 0, 1);
        load_k_fp8(0, 0);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 0);

        for (int tile = 0; tile < ntiles; ++tile) {
            const int v_slot = tile % VS;
            bar_wait(b_ve + 8 * v_slot, ((tile / VS) & 1) ^ 1);
            load_v_fp8(v_slot, tile);
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(b_vf + 8 * v_slot);

            if (tile + 1 < ntiles) {
                const int nt = tile + 1;
                const int nk_slot = nt % KS;
                bar_wait(b_ke + 8 * nk_slot, ((nt / KS) & 1) ^ 1);
                load_k_fp8(nk_slot, nt);
                proxy_fence();
                __syncwarp();
                if (lane == 0) bar_arrive(b_kf + 8 * nk_slot);
            }
        }
    } else {
        // Warp 6: 516 TF FP8 e4m3 tcgen05 MMA warp (QK: M=128,N=64,K=32; PV: M=128,N=PV_N,K=32).
        const uint32_t id_qk = idesc_fp8(BT, 0);
        const uint32_t id_pv = idesc_fp8(PV_N, 1);
        bar_wait(b_qr, 0);
        tc_after();
        for (int tile = 0; tile < ntiles; ++tile) {
            const int k_slot = tile % KS, sb = tile & 1;
            bar_wait(b_se + 8 * sb, ((tile >> 1) & 1) ^ 1);
            bar_wait(b_kf + 8 * k_slot, (tile / KS) & 1);
            tc_after();
            const uint32_t tS = tm + (sb ? T_S1 : T_S0);
            const uint32_t ks_addr = base + S_K + k_slot * KV_STG;
#pragma unroll
            for (int k = 0; k < QK_KSTEPS; ++k) {
                mma_f8_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + k * 32), id_qk, k > 0 ? 1u : 0u);
            }
            commit_e(b_ke + 8 * k_slot);
            commit_e(b_sf + 8 * sb);

            if (tile > 0) {
                const int ptile = tile - 1;
                const int pb = ptile & 1, v_slot = ptile % VS;
                bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
                bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
                tc_after();
                const uint32_t p_addr = base + S_P + pb * P_BUF;
                const uint32_t v_addr = base + S_V + v_slot * KV_STG;
#pragma unroll
                for (int k = 0; k < BT / 32; ++k) {
                    mma_f8_s(tm + T_O, sdesc64_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 4096, 8192u, 1024u), id_pv,
                             (ptile > 0 || k > 0) ? 1u : 0u);
                }
                commit_e(b_ve + 8 * v_slot);
                commit_e(b_or + 8 * pb);
            }
        }
        {
            const int ptile = ntiles - 1;
            const int pb = ptile & 1, v_slot = ptile % VS;
            bar_wait(b_pf + 8 * pb, (ptile >> 1) & 1);
            bar_wait(b_vf + 8 * v_slot, (ptile / VS) & 1);
            tc_after();
            const uint32_t p_addr = base + S_P + pb * P_BUF;
            const uint32_t v_addr = base + S_V + v_slot * KV_STG;
#pragma unroll
            for (int k = 0; k < BT / 32; ++k) {
                mma_f8_s(tm + T_O, sdesc64_km(p_addr + k * 32), sdesc128_mn(v_addr + k * 4096, 8192u, 1024u), id_pv,
                         (ptile > 0 || k > 0) ? 1u : 0u);
            }
            commit_e(b_ve + 8 * v_slot);
            commit_e(b_or + 8 * pb);
        }
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 6) tm_dealloc(tm, 256);
#else
    __trap();
#endif
}

}  // namespace qv_v19

// --- Stage B1 Exported Entry Points ---
extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention72_tc_v3_rope(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                 const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                 __nv_bfloat16* __restrict__ out, const int4* __restrict__ tiles, int rows, int heads,
                                 float scale) {
    qv_v19::fwd_impl_v3_rope<72, false>(qkv, hw, rope_cs, inv, out, nullptr, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention72_tc_v3_rope_mx8(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                     const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                     uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                     const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_v19::fwd_impl_v3_rope<72, true>(qkv, hw, rope_cs, inv, out_q, out_sf, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention64_tc_v3_rope(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                 const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                 __nv_bfloat16* __restrict__ out, const int4* __restrict__ tiles, int rows, int heads,
                                 float scale) {
    qv_v19::fwd_impl_v3_rope<64, false>(qkv, hw, rope_cs, inv, out, nullptr, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention64_tc_v3_rope_mx8(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                     const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                     uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                     const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_v19::fwd_impl_v3_rope<64, true>(qkv, hw, rope_cs, inv, out_q, out_sf, tiles, rows, heads, scale);
}

// --- Stage B5 Exported Entry Points (Separate Flag TF_THOR_V19_VIT_ATTN_FP8=1) ---
extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention72_tc_v3_rope_fp8_mx8(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                         const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                         uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                         const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_v19::fwd_impl_v3_rope_fp8<72, true>(qkv, hw, rope_cs, inv, out_q, out_sf, tiles, rows, heads, scale);
}

extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_attention64_tc_v3_rope_fp8_mx8(const __nv_bfloat16* __restrict__ qkv, const int* __restrict__ hw,
                                         const float2* __restrict__ rope_cs, const float* __restrict__ inv,
                                         uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf,
                                         const int4* __restrict__ tiles, int rows, int heads, float scale) {
    qv_v19::fwd_impl_v3_rope_fp8<64, true>(qkv, hw, rope_cs, inv, out_q, out_sf, tiles, rows, heads, scale);
}

// ============================================================================
// Stage B2: Native sm_110a tcgen05 MXFP8 FC1 + Bias + GELU + Inline Pad -> MXFP8 + Swizzled UE8M0.
// Geometry: BM=128, BN=128, BK=128, STAGES=3, 256 TMEM cols, 99.25 KiB SMEM -> 2 CTAs/SM!
// Grid: (N_pad / 128, (M + 127) / 128), Block: 224 (4 epilogue + 2 cp.async loaders + 1 tcgen05 MMA).
// Eliminates the 15.9 GB BF16 FC1 intermediate (`mid`) and standalone `tf_qv_gelu_quant_mxfp8` pass!
// ============================================================================
extern "C" __global__ void __launch_bounds__(224, 2)
    tf_qv_fc1_gelu_mx8_tc(const uint8_t* __restrict__ A, const uint8_t* __restrict__ A_SF,
                          const uint8_t* __restrict__ B, const uint8_t* __restrict__ B_SF,
                          const __nv_bfloat16* __restrict__ BIAS, uint8_t* __restrict__ OUT_Q,
                          uint8_t* __restrict__ OUT_SF, int M, int N, int N_pad, int K, int tanh_form) {
#if TF_QV_TC
    using namespace qv_v19;
    constexpr int STAGES = 3;
    constexpr int S_A = 0;
    constexpr int S_B = 16384;          // 128 x 128 B
    constexpr int S_SFA = 32768;        // 512 B
    constexpr int S_SFB = 33280;        // 512 B
    constexpr int STG_B = 33792;        // 33 KiB (128B aligned)
    constexpr int S_BAR = STAGES * STG_B;  // 101376 B
    constexpr int NBAR = 2 * STAGES + 1;   // 7 barriers

    constexpr uint32_t T_C = 0;         // 128 cols (0..127)
    constexpr uint32_t T_SFA = 128;     // 12 cols (128..139, 4 per stage)
    constexpr uint32_t T_SFB = 144;     // 12 cols (144..155, 4 per stage)

    extern __shared__ __align__(128) unsigned char sm_f[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    // L2-swizzled CTA rasterization (GROUP_M = 4): 4 adjacent M-tiles share B weight tile in L2!
    const int num_n = gridDim.x;
    const int num_m = gridDim.y;
    const int lin = blockIdx.y * num_n + blockIdx.x;
    constexpr int GM = 4;
    const int grp_sz = GM * num_n;
    const int grp = lin / grp_sz;
    const int first_m = grp * GM;
    const int gm_cur = min(GM, num_m - first_m);
    const int in_grp = lin - grp * grp_sz;
    const int m_tile = first_m + (in_grp % gm_cur);
    const int n_tile = in_grp / gm_cur;

    const int m0 = m_tile * 128;
    const int n0 = n_tile * 128;
    const int nk128 = K >> 7;
    if (nk128 <= 0) return;

    const uint32_t base = su32(sm_f);
    const uint32_t b_full = base + S_BAR;
    const uint32_t b_empty = b_full + 8 * STAGES;
    const uint32_t b_done = b_empty + 8 * STAGES;
    uint32_t* slot = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);

    if (tid == 0) {
        for (int i = 0; i < STAGES; ++i) {
            bar_init(b_full + 8 * i, 2);
            bar_init(b_empty + 8 * i, 1);
        }
        bar_init(b_done, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    if (warp == 6) tm_alloc(su32(slot), 256);
    tc_before();
    __syncthreads();
    tc_after();
    const uint32_t tm = *slot;

    if (warp < 4) {
        // Epilogue warps 0..3: 1 thread per M-row computes Bias+GELU+MXFP8 -> stages into bank-conflict-free SMEM
        // (128 rows x 144 B = 18.4 KiB inside already-free sm_f[0..18431]), then streams 100%-coalesced 128B uint4 stores!
        const int row = m0 + tid;
        const int rp = (M + 127) & ~127;
        const int cp_out = N_pad >> 5;
        const uint32_t tl = tm + (static_cast<uint32_t>(32 * warp) << 16) + T_C;

        bar_wait(b_done, 0);
        tc_after();

        const bool valid = row < M;
        unsigned char* sm_out_row = sm_f + tid * 144;
        for (int blk = 0; blk < 4; ++blk) {
            const int c0 = n0 + blk * 32;
            uint32_t ov[32];
            // CRITICAL: tcgen05.ld.sync.aligned MUST be executed unconditionally by all 32 lanes!
            ld32(tl + blk * 32, ov);
            if (valid) {
                float amax = 0.0f;
                if (c0 + 32 <= N) {
                    const uint4* b4 = reinterpret_cast<const uint4*>(BIAS + c0);
#pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        const uint4 bv = b4[g];
                        const uint32_t bw[4] = {bv.x, bv.y, bv.z, bv.w};
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int j = g * 8 + p * 2;
                            const float y0 = gelu_fast(__uint_as_float(ov[j + 0]) + __uint_as_float(bw[p] << 16),
                                                       tanh_form);
                            const float y1 = gelu_fast(
                                __uint_as_float(ov[j + 1]) + __uint_as_float(bw[p] & 0xFFFF0000u), tanh_form);
                            ov[j + 0] = __float_as_uint(y0);
                            ov[j + 1] = __float_as_uint(y1);
                            amax = fmaxf(amax, fmaxf(fabsf(y0), fabsf(y1)));
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int col = c0 + j;
                        const float y = (col < N) ? gelu_fast(__uint_as_float(ov[j]) + bf(BIAS[col]), tanh_form) : 0.0f;
                        ov[j] = __float_as_uint(y);
                        amax = fmaxf(amax, fabsf(y));
                    }
                }
                uint32_t e = 127u;
                float inv_scale = 1.0f;
                if (amax > 0.0f) {
                    const float ratio = amax * (1.0f / 448.0f);
                    const uint32_t bits = __float_as_uint(ratio);
                    e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
                    if (e < 1u) e = 1u;
                    if (e > 254u) e = 254u;
                    inv_scale = (e <= 253u) ? __uint_as_float((254u - e) << 23) : ldexpf(1.0f, -127);
                }
                uint32_t q[8];
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    q[g] = f4_to_e4m3x4(__uint_as_float(ov[4 * g + 0]) * inv_scale,
                                        __uint_as_float(ov[4 * g + 1]) * inv_scale,
                                        __uint_as_float(ov[4 * g + 2]) * inv_scale,
                                        __uint_as_float(ov[4 * g + 3]) * inv_scale);
                }
                *reinterpret_cast<uint4*>(sm_out_row + blk * 32 + 0) = make_uint4(q[0], q[1], q[2], q[3]);
                *reinterpret_cast<uint4*>(sm_out_row + blk * 32 + 16) = make_uint4(q[4], q[5], q[6], q[7]);
                OUT_SF[qv_sf_swizzle_off(row, c0 >> 5, cp_out)] = static_cast<uint8_t>(e);
            } else if (row < rp) {
                OUT_SF[qv_sf_swizzle_off(row, c0 >> 5, cp_out)] = 127u;
            }
        }
        // Sync epilogue warps 0..3 ONLY (named barrier 1, 128 threads), then 100%-coalesced 128B uint4 stores!
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        const int col16 = tid & 7;   // 8 lanes = 128 B contiguous row!
        const int r_base = tid >> 3; // 0..15 (16 rows per step x 8 steps = 128 rows)
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 16 + r_base;
            const int gm = m0 + r;
            if (gm < M) {
                const uint4 val = *reinterpret_cast<const uint4*>(sm_f + r * 144 + col16 * 16);
                *reinterpret_cast<uint4*>(OUT_Q + static_cast<long long>(gm) * N_pad + n0 + col16 * 16) = val;
            }
        }
    } else if (warp < 6) {
        // Warps 4..5: 3-stage OVERLAPPED cp.async.cg pipeline (keeps 2 stages in-flight via cp_wait2/cp_wait1!)
        const int lw = warp - 4;
        const int r_in_4 = lane >> 3;  // 0..3
        const int col8 = lane & 7;     // 0..7
        const int sf_row_stride = nk128;

        // Single unified 3-stage overlapped cp.async loop (ZERO register spills, 2 stages always in flight!)
        for (int it = 0; it < nk128 + 2; ++it) {
            if (it < nk128) {
                const int st = it % STAGES;
                bar_wait(b_empty + 8 * st, ((it / STAGES) & 1) ^ 1);
                const uint32_t stg = base + st * STG_B;
                const int k0 = it << 7;
#pragma unroll 4
                for (int step = 0; step < 16; ++step) {
                    const int r = lw * 64 + step * 4 + r_in_4;
                    const int gm = m0 + r;
                    const bool ok_a = gm < M;
                    const uint8_t* ap = A + static_cast<long long>(ok_a ? gm : 0) * K + k0 + col8 * 16;
                    cp16z(stg + S_A + r * 128 + ((col8 ^ (r & 7)) << 4), ap, ok_a);

                    const int gn = n0 + r;
                    const bool ok_b = gn < N;
                    const uint8_t* bp = B + static_cast<long long>(ok_b ? gn : 0) * K + k0 + col8 * 16;
                    cp16z(stg + S_B + r * 128 + ((col8 ^ (r & 7)) << 4), bp, ok_b);
                }
                if (lw == 0) {
                    const uint8_t* sfa_p = A_SF + static_cast<long long>(m_tile * sf_row_stride + it) * 512 + lane * 16;
                    cp16z(stg + S_SFA + lane * 16, sfa_p, true);
                } else {
                    const uint8_t* sfb_p = B_SF + static_cast<long long>(n_tile * sf_row_stride + it) * 512 + lane * 16;
                    cp16z(stg + S_SFB + lane * 16, sfb_p, true);
                }
                cp_commit();
            }
            const int done_k = it - 2;
            if (done_k >= 0) {
                const int rem = nk128 - 1 - done_k;
                if (it < nk128) cp_wait2();
                else if (rem == 1) cp_wait1();
                else cp_wait0();
                proxy_fence();
                __syncwarp();
                if (lane == 0) bar_arrive(b_full + 8 * (done_k % STAGES));
            }
        }
    } else {
        // Warp 6: dedicated 516 TF sm_110a MXFP8 tcgen05 MMA warp.
        const uint32_t id[4] = {idesc_mxf8(128, 0), idesc_mxf8(128, 1), idesc_mxf8(128, 2), idesc_mxf8(128, 3)};
        for (int k128 = 0; k128 < nk128; ++k128) {
            const int st = k128 % STAGES;
            bar_wait(b_full + 8 * st, (k128 / STAGES) & 1);
            tc_after();
            const uint32_t stg = base + st * STG_B;
            const uint32_t tsfa = tm + T_SFA + static_cast<uint32_t>(st * 4);
            const uint32_t tsfb = tm + T_SFB + static_cast<uint32_t>(st * 4);
            cp_sf_e(tsfa, sdesc_sf(stg + S_SFA));
            cp_sf_e(tsfb, sdesc_sf(stg + S_SFB));
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint64_t ad = sdesc128_km(stg + S_A + static_cast<uint32_t>(s * 32));
                const uint64_t bd = sdesc128_km(stg + S_B + static_cast<uint32_t>(s * 32));
                mma_mxf8_e(tm + T_C, ad, bd, id[s], tsfa, tsfb, (k128 > 0 || s > 0) ? 1u : 0u);
            }
            commit_e(b_empty + 8 * st);
        }
        commit_e(b_done);
    }

    tc_before();
    __syncthreads();
    tc_after();
    if (warp == 6) tm_dealloc(tm, 256);
#else
    __trap();
#endif
}
