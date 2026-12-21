// SPDX-License-Identifier: Apache-2.0
// V27 Track B1: GPU-Fused DSpark-24 Q3 Unary Shortlist + O(1) Histogram Top-256->Top-32 + Batched Markov.
// Credit: ALDRISE (@robertjala, Apache-2.0, src/w9_draft.cuh, src/w82_dspark_fused.cuh).
// Strictly sm_110a native: zero cp.async.cg.L2::cache_hint (0 odd-UR LDGSTS), STACK:0 LOCAL:0, CUDA-graph safe.
#pragma once

namespace thor_dspark_v27 {

static constexpr int V27_SLOT_K = 32;
static constexpr int V27_TREE_MAX_NODES = 24;
static constexpr int V27_TREE_MAX_DEPTH = 15;

// Exact ABI twin of `V27DraftSlot` in `zig/src/families/flashnext/cuda_v27_tree.zig`.
struct alignas(16) V27DraftSlot {
    int32_t sub[V27_SLOT_K];    // Top-32 sub-vocab indices
    float   score[V27_SLOT_K];  // Top-32 unary logits (with ext_bias applied)
    float   mx;                 // Exact full-vocab unary max
    float   tail;               // Exact exp-sum of the remaining (V_sub - 32) unary logits relative to mx
    uint32_t _pad[2];
};
static_assert(sizeof(V27DraftSlot) == 272, "V27DraftSlot ABI must be 272 bytes");

__device__ __forceinline__ uint64_t v27_warp_max_u64(uint64_t pk) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t o2 = __shfl_xor_sync(0xffffffffu, pk, o);
        if (o2 > pk) pk = o2;
    }
    return pk;
}

// Bit-exact WideEngram-56 + context-modulated INT8 Markov query vector (matches tf_dspark16_w20_shortlist_k).
__device__ __forceinline__ float v27_engram56_query_vec(
    const float* __restrict__ d_hp_row,
    const float* __restrict__ d_q34_row,
    const float* __restrict__ d_q56_row,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0, const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0, const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0, const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0, const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    int32_t t5, int32_t t4, int32_t t3, int32_t t2, int32_t t1,
    int tid, float s_e34[256], float s_e56[256], float s_k34[64], float s_k56[64],
    float s_sw[10], int8_t s_ei8[256]
) {
    const int wid = tid >> 5, lane = tid & 31;
    const int32_t t1_cl = max(0, min(DS_VOCAB_SIZE - 1, t1));
    const float p1 = __bfloat162float(sel_pred_cb[static_cast<int64_t>(t1_cl) * 256 + tid]);
    float e_r = __bfloat162float(__float2bfloat16_rn(p1 * d_hp_row[tid]));

    if (e3_0 && eng_k_proj && d_q34_row) {
        const uint64_t sm34 = static_cast<uint64_t>(slots_34 - 1);
        const uint64_t sm56 = static_cast<uint64_t>(slots_56 - 1);
        const uint64_t a1 = static_cast<uint64_t>(t1) & 0x3FFFFULL;
        const uint64_t a2 = static_cast<uint64_t>(t2) & 0x3FFFFULL;
        const uint64_t a3 = static_cast<uint64_t>(t3) & 0x3FFFFULL;
        const uint64_t a4 = static_cast<uint64_t>(t4) & 0x3FFFFULL;
        const uint64_t a5 = static_cast<uint64_t>(t5) & 0x3FFFFULL;

        const uint64_t key2 = (a2 << 18) | a1;
        const uint64_t key3 = (a3 << 36) | key2;
        const uint64_t key4 = ds_eng_chain62(key3, a4, 0x243F6A8885A308D3ULL, 0x13198A2E03707345ULL);
        const uint64_t key5 = ds_eng_chain62(key4, a5, 0x2B7E151628AED2A7ULL, 0x3C6EF372FE94F82BULL);

        const uint64_t h3a = ds_eng_mix62(key2 ^ 0x1A2B3C4D5E6F7081ULL, 0x2545F4914F6CDD1DULL, 0x369DEA0F31A53F85ULL, sm34);
        const uint64_t h3b = ds_eng_mix62(key2 ^ 0x2938475610293847ULL, 0x1D8E4E27C47D124FULL, 0x27BB2EE687B0B0FDULL, sm34);
        const uint64_t h4a = ds_eng_mix62(key3 ^ 0x3141592653589793ULL, 0x21F0AAAD1B873593ULL, 0x1E35A7BD29A5B7C5ULL, sm34);
        const uint64_t h4b = ds_eng_mix62(key3 ^ 0x0F1E2D3C4B5A6978ULL, 0x3243F6A8885A308DULL, 0x13198A2E03707345ULL, sm34);
        const uint64_t h5a = ds_eng_mix62(key4 ^ 0x1428571428571429ULL, 0x2A5B7C9D1E3F5071ULL, 0x3719283746556473ULL, sm56);
        const uint64_t h5b = ds_eng_mix62(key4 ^ 0x2F1E0D9C8B7A6957ULL, 0x19B8A79685746351ULL, 0x2C3D4E5F60718293ULL, sm56);
        const uint64_t h6a = ds_eng_mix62(key5 ^ 0x336699CCFF001123ULL, 0x2718281828459045ULL, 0x1618033988749895ULL, sm56);
        const uint64_t h6b = ds_eng_mix62(key5 ^ 0x0D1E2F3A4B5C6D79ULL, 0x3579BDF13579BDF1ULL, 0x1F2E3D4C5B6A7987ULL, sm56);

        const float v34 = 0.5f * (
            (__bfloat162float(e3_0[h3a * 256 + tid]) + __bfloat162float(e3_1[h3b * 256 + tid])) +
            (__bfloat162float(e4_0[h4a * 256 + tid]) + __bfloat162float(e4_1[h4b * 256 + tid])));
        const float v56 = (e5_0 && eng_k_proj_56 && d_q56_row) ? (0.5f * (
            (__bfloat162float(e5_0[h5a * 256 + tid]) + __bfloat162float(e5_1[h5b * 256 + tid])) +
            (__bfloat162float(e6_0[h6a * 256 + tid]) + __bfloat162float(e6_1[h6b * 256 + tid])))) : 0.0f;
        s_e34[tid] = v34;
        s_e56[tid] = v56;
        __syncthreads();

        if (tid < 64) {
            const __nv_bfloat16* kr = eng_k_proj + tid * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e34[c], fmaf(kf.y, s_e34[c + 1], sum));
            }
            s_k34[tid] = sum;
        } else if (tid < 128 && e5_0 && eng_k_proj_56 && d_q56_row) {
            const int g = tid - 64;
            const __nv_bfloat16* kr = eng_k_proj_56 + g * 256;
            float sum = 0.0f;
            for (int c = 0; c < 256; c += 2) {
                const float2 kf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(kr + c));
                sum = fmaf(kf.x, s_e56[c], fmaf(kf.y, s_e56[c + 1], sum));
            }
            s_k56[g] = sum;
        }
        __syncthreads();

        if (wid == 0) {
            const float q0 = d_q34_row[lane], q1 = d_q34_row[lane + 32];
            const float k0 = s_k34[lane],     k1 = s_k34[lane + 32];
            const float qr = rsqrtf(ds_warp_sum(q0 * q0 + q1 * q1) * (1.0f / 64.0f) + 1e-6f);
            const float kr = rsqrtf(ds_warp_sum(k0 * k0 + k1 * k1) * (1.0f / 64.0f) + 1e-6f);
            const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
            if (lane == 0) s_sw[8] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale + gate_bias);
        } else if (wid == 1) {
            if (e5_0 && eng_k_proj_56 && d_q56_row) {
                const float q0 = d_q56_row[lane], q1 = d_q56_row[lane + 32];
                const float k0 = s_k56[lane],     k1 = s_k56[lane + 32];
                const float qr = rsqrtf(ds_warp_sum(q0 * q0 + q1 * q1) * (1.0f / 64.0f) + 1e-6f);
                const float kr = rsqrtf(ds_warp_sum(k0 * k0 + k1 * k1) * (1.0f / 64.0f) + 1e-6f);
                const float dot = ds_warp_sum((q0 * qr) * (k0 * kr) + (q1 * qr) * (k1 * kr));
                if (lane == 0) s_sw[9] = ds_sigmoid((dot * (1.0f / 64.0f)) * gate_scale_56 + gate_bias_56);
            } else if (lane == 0) {
                s_sw[9] = 0.0f;
            }
        }
        __syncthreads();
        const float eng_r = __bfloat162float(__float2bfloat16_rn(s_sw[8] * v34 + s_sw[9] * v56));
        e_r = __bfloat162float(__float2bfloat16_rn(e_r + eng_r));
    }

    const float am = ds_warp_max(fabsf(e_r));
    if (lane == 0) s_sw[wid] = am;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? s_sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) s_sw[0] = fmaxf(mx * (1.0f / 127.0f), 1e-8f);
    }
    __syncthreads();
    const float esc = s_sw[0];
    s_ei8[tid] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(e_r * (1.0f / esc)))));
    __syncthreads();
    return esc;
}

// Fused 8-warp (256 vocab rows/CTA) 3-bit Had-32 LM head -> per-block Top-4 + blk_max + blk_sum.
// Eliminates base_bf16 DRAM write/read (9.04 MB/round at BS=24, V=98K) and shortlist_blk_top8 launch.
template <int M_TILES, bool USE_CA = false>
__device__ __forceinline__ void ds_v27_lm_head_q3_unary_sl_impl(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, float ws2, int V_mk, float ext_bias,
    int n_blk_group, int m_off
) {
    if (m_off >= M) return;
    const int m_rem = M - m_off;
    const int m_tile = (m_rem < M_TILES * 8) ? m_rem : (M_TILES * 8);
    const __half2* X_base = X_had_h2 + static_cast<int64_t>(m_off) * 1024;
    const float* Xsc_base = X_sc ? (X_sc + m_off) : nullptr;

    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const int n_blk = n_blk_group * 8 + wid;
    const bool valid_w = (n_blk * 32 < N);

    constexpr int SX_M = M_TILES * 8;
    __shared__ __half2 sLUT3[64];
    __shared__ __half2 s_W[8][32][8]; // 8 KB, reused as float tile[8][256] in epilogue
    __shared__ __half2 s_X[SX_M][64];
    ds_init_lm3_lut_h2(sLUT3, tid);
    __syncthreads();

    const int sw_lane = (lane >> 2) & 1;
    const int ld_r = lane & 15;
    const int ld_c = ((lane >> 4) ^ ((ld_r >> 2) & 1)) * 4;
    const int xb_r = lane & 7;
    const int xb_c0 = (((lane >> 3) & 1) ^ ((xb_r >> 2) & 1)) * 4;

    float c0_0 = 0.0f, c0_1 = 0.0f, c0_2 = 0.0f, c0_3 = 0.0f;
    float c1_0 = 0.0f, c1_1 = 0.0f, c1_2 = 0.0f, c1_3 = 0.0f;
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;
    float e0_0 = 0.0f, e0_1 = 0.0f, e0_2 = 0.0f, e0_3 = 0.0f;
    float e1_0 = 0.0f, e1_1 = 0.0f, e1_2 = 0.0f, e1_3 = 0.0f;

    const int64_t qb = static_cast<int64_t>(n_blk) * 16 * 3 * 32;
    const int64_t sb = static_cast<int64_t>(n_blk) * 16 * 32;

#pragma unroll 1
    for (int sg = 0; sg < 16; ++sg) {
        uint4 q0 = make_uint4(0, 0, 0, 0), q1 = make_uint4(0, 0, 0, 0), q2 = make_uint4(0, 0, 0, 0);
        uint32_t sp = 0u;
        if (valid_w) {
            const int64_t qoff = qb + static_cast<int64_t>(sg) * 96 + lane;
            q0 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 0 * 32) : ds_ld_cs_u4(W_q3 + qoff + 0 * 32);
            q1 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 1 * 32) : ds_ld_cs_u4(W_q3 + qoff + 1 * 32);
            q2 = USE_CA ? ds_ld_ca_u4(W_q3 + qoff + 2 * 32) : ds_ld_cs_u4(W_q3 + qoff + 2 * 32);
            sp = USE_CA ? ds_ld_ca_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane)
                        : ds_ld_cs_u32(W_s3 + sb + static_cast<int64_t>(sg) * 32 + lane);
        }
        for (int idx = tid; idx < SX_M * 16; idx += 256) {
            const int m = idx >> 4, g4 = (idx >> 2) & 3, c4 = idx & 3;
            const int dst_c4 = (c4 & 2) | ((c4 & 1) ^ ((m >> 2) & 1));
            const uint4 xv = (m < m_tile)
                ? reinterpret_cast<const uint4*>(X_base + static_cast<int64_t>(m) * 1024 + sg * 64 + g4 * 16)[c4]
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
                const __half2 sc = __float2half2_rn(ds_decode_fp8_e4m3(static_cast<uint8_t>((sp >> (8 * g4)) & 0xFFu)));
                const int xoff = g4 * 16;
                {
                    __half2 wh[8];
                    ds_unpack16_u3_lut_lo(u0, u1, sLUT3, wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + xb_c0]);
                    if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
                {
                    __half2 wh[8];
                    ds_unpack16_u3_lut_hi(u0, u1, u2, sLUT3, wh);
#pragma unroll
                    for (int i = 0; i < 8; ++i) wh[i] = __hmul2(wh[i], sc);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][sw_lane * 4])[0]       = *reinterpret_cast<const uint4*>(&wh[0]);
                    reinterpret_cast<uint4*>(&s_W[wid][lane][(sw_lane ^ 1) * 4])[0] = *reinterpret_cast<const uint4*>(&wh[4]);
                    __syncwarp();
                    uint32_t a0, a1, a2, a3, b0, b1, b0_hi = 0u, b1_hi = 0u, b0_2 = 0u, b1_2 = 0u;
                    ds_ldmatrix_x2(b0, b1, &s_X[xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 2) ds_ldmatrix_x2(b0_hi, b1_hi, &s_X[8 + xb_r][xoff + 8 + xb_c0]);
                    if constexpr (M_TILES >= 3) ds_ldmatrix_x2(b0_2, b1_2, &s_X[16 + xb_r][xoff + 8 + xb_c0]);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e0_0, e0_1, e0_2, e0_3, a0, a1, a2, a3, b0_2, b1_2);
                    ds_ldmatrix_x4(a0, a1, a2, a3, &s_W[wid][16 + ld_r][ld_c]);
                    ds_mma_m16n8k16_f32_f16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, b0, b1);
                    if constexpr (M_TILES >= 2) ds_mma_m16n8k16_f32_f16(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0_hi, b1_hi);
                    if constexpr (M_TILES >= 3) ds_mma_m16n8k16_f32_f16(e1_0, e1_1, e1_2, e1_3, a0, a1, a2, a3, b0_2, b1_2);
                }
            }
        }
        __syncthreads();
    }

    static_assert(sizeof(s_W) == 8 * 256 * sizeof(float), "s_W epilogue alias");
    float* const tile = reinterpret_cast<float*>(&s_W[0][0][0]);
    const int n_blks = (N + 255) >> 8;
    const int v0 = n_blk_group * 256;
    const int gid = lane >> 2, t4 = lane & 3;

    auto flush_w = [&](int m_base, int m_cnt,
                       float r0_0, float r0_1, float r0_2, float r0_3,
                       float r1_0, float r1_1, float r1_2, float r1_3) {
        const int sl = t4 * 2;
        const int row = wid * 32 + gid;
        auto put = [&](int m, int r, float f) { tile[m * 256 + (r ^ (m << 2))] = f; };
        put(sl, row,      r0_0); put(sl + 1, row,      r0_1);
        put(sl, row +  8, r0_2); put(sl + 1, row +  8, r0_3);
        put(sl, row + 16, r1_0); put(sl + 1, row + 16, r1_1);
        put(sl, row + 24, r1_2); put(sl + 1, row + 24, r1_3);
        __syncthreads();
        if (wid < m_cnt) {
            const int m_loc = m_base + wid;
            const int m_abs = m_off + m_loc;
            const float xsc = Xsc_base ? Xsc_base[m_loc] : 1.0f;
            const float sc = ws2 * xsc;
            const int64_t dst = static_cast<int64_t>(m_abs) * n_blks + n_blk_group;
            float v[8];
            float mx = -1e30f;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int tok = v0 + g * 32 + lane;
                if (tok < N) {
                    const float z = tile[wid * 256 + g * 32 + (lane ^ (wid << 2))];
                    const float u = __bfloat162float(__float2bfloat16_rn(z * sc));
                    v[g] = u + ((tok >= V_mk) ? ext_bias : 0.0f);
                    mx = fmaxf(mx, v[g]);
                } else {
                    v[g] = -1e30f;
                }
            }
            mx = ds_warp_max(mx);
            uint32_t key[8];
            float sum = 0.0f;
#pragma unroll
            for (int g = 0; g < 8; ++g) {
                key[g] = ds_f32_to_ord(v[g]);
                if (v[g] > -1e20f) sum += __expf(v[g] - mx);
            }
            sum = ds_warp_sum(sum);
            if (lane == 0) { blk_max[dst] = mx; blk_sum[dst] = sum; }
#pragma unroll 1
            for (int rank = 0; rank < 4; ++rank) {
                uint32_t best = 0u;
#pragma unroll
                for (int g = 0; g < 8; ++g) best = max(best, key[g]);
                best = __reduce_max_sync(0xffffffffu, best);
                uint32_t id = 256u;
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (key[g] == best) id = min(id, static_cast<uint32_t>(g * 32 + lane));
                }
                id = __reduce_min_sync(0xffffffffu, id);
                if (lane == 0) {
                    const bool ok = (id < 256u) && (v0 + static_cast<int>(id) < N);
                    blk_id[4 * dst + rank]  = ok ? (v0 + static_cast<int>(id)) : 0;
                    blk_val[4 * dst + rank] = ok ? ds_ord_to_f32(best) : -1e30f;
                }
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    if (static_cast<uint32_t>(g * 32 + lane) == id) key[g] = 0u;
                }
            }
        }
        __syncthreads();
    };
    flush_w(0, min(8, m_tile), c0_0, c0_1, c0_2, c0_3, c1_0, c1_1, c1_2, c1_3);
    if constexpr (M_TILES >= 2) {
        if (m_tile > 8) flush_w(8, min(8, m_tile - 8), d0_0, d0_1, d0_2, d0_3, d1_0, d1_1, d1_2, d1_3);
    }
    if constexpr (M_TILES >= 3) {
        if (m_tile > 16) flush_w(16, min(8, m_tile - 16), e0_0, e0_1, e0_2, e0_3, e1_0, e1_1, e1_2, e1_3);
    }
}

} // namespace thor_dspark_v27

extern "C" {

__global__ void __launch_bounds__(256, 2)
tf_dspark16_v27_lm_head_unary_sl_m8(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, float ws2, int V_mk, float ext_bias
) {
    thor_dspark_v27::ds_v27_lm_head_q3_unary_sl_impl<1, false>(
        X_had_h2, X_sc, W_q3, W_s3, blk_id, blk_val, blk_max, blk_sum, M, N, ws2, V_mk, ext_bias, blockIdx.x, 0);
}

__global__ void __launch_bounds__(256, 2)
tf_dspark16_v27_lm_head_unary_sl_m16(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, float ws2, int V_mk, float ext_bias
) {
    thor_dspark_v27::ds_v27_lm_head_q3_unary_sl_impl<2, false>(
        X_had_h2, X_sc, W_q3, W_s3, blk_id, blk_val, blk_max, blk_sum, M, N, ws2, V_mk, ext_bias, blockIdx.x, 0);
}

__global__ void __launch_bounds__(256, 2)
tf_dspark16_v27_lm_head_unary_sl_m24(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, float ws2, int V_mk, float ext_bias
) {
    thor_dspark_v27::ds_v27_lm_head_q3_unary_sl_impl<3, false>(
        X_had_h2, X_sc, W_q3, W_s3, blk_id, blk_val, blk_max, blk_sum, M, N, ws2, V_mk, ext_bias, blockIdx.x, 0);
}

// Batched Grid: ((M + 15) / 16, (N + 255) / 256, 1), Block: 256.
__global__ void __launch_bounds__(256, 2)
tf_dspark16_v27_lm_head_unary_sl_batch(
    const __half2* __restrict__ X_had_h2, const float* __restrict__ X_sc,
    const uint4* __restrict__ W_q3, const uint32_t* __restrict__ W_s3,
    int32_t* __restrict__ blk_id, float* __restrict__ blk_val,
    float* __restrict__ blk_max, float* __restrict__ blk_sum,
    int M, int N, float ws2, int V_mk, float ext_bias
) {
    thor_dspark_v27::ds_v27_lm_head_q3_unary_sl_impl<2, true>(
        X_had_h2, X_sc, W_q3, W_s3, blk_id, blk_val, blk_max, blk_sum,
        M, N, ws2, V_mk, ext_bias, blockIdx.y, blockIdx.x * 16);
}

// O(1) 256-bin histogram Top-256 + deterministic ballot + Stage-A/B warp Top-32 -> V27DraftSlot.
} // extern "C"
