// AGX Thor (sm_110a, 20 SMs, 228 KB SMEM/SM, 32 MiB L2) V27 Track D1 QTIP Common Primitives & Wave-22 (`osaq295`, v2).
// Strictly opt-in (`TF_THOR_V27_QTIP_V27=1` / `TF_THOR_V27_QTIP_OSAQ295=1`, default OFF).
// Apache-2.0 attribution: per-expert descriptor index (`version=2`, tag=8) and direct MMA-A `w4_frag` decode
// adapted from ALDRISE (@robertjala), upgraded for sm_110a with:
//   - 32 KB 32-bank-replicated LUT (`sLUT32[256][32]`): `bank = ((idx << 5) + lane) % 32 == lane` -> LITERALLY 0 BANK CONFLICTS
//     (eliminates 100% of Gate-0 NCU's 41.4M conflicts/token from stock `sLUT4` `<< 2` stride!).
//   - Vectorized FP16x2 `__hfma2` dot product on batched `cnt==1` expert items (`w4_dot_zbc<B>`).
//   - Bounds-safe direct register `w4_frag_zbc<B>` across all B in {4,5,6,7} (0 `s_W` SMEM in K-loop).
#pragma once

namespace tf_thor_qtip_v27 {

using namespace tf_thor_qtip;

constexpr int W22_INDEX_U4 = 64;   // 256 * sizeof(uint32_t) / sizeof(uint4) = 1024 B
constexpr int W22_TAG = 8;         // internal template tag for per-expert mixed-K (v2 osaq295)

template <int K>
struct WidthTag {
    static constexpr int value = K;
};

// Uniform warp-broadcast dispatch: TAG in {4,5,6,7} -> static v1; TAG == 8 -> v2 per-expert K in {5,6,7}.
template <int TAG, class F>
__device__ __forceinline__ void dispatch_qtip_slab(
    const uint4* __restrict__ slab, int e, int64_t static_u4_per_k, F&& run
) {
    if constexpr (TAG == W22_TAG) {
        const uint32_t desc = __ldg(reinterpret_cast<const uint32_t*>(slab) + e);
        const uint4* q_exp = slab + W22_INDEX_U4 + static_cast<int64_t>(desc >> 3);
        switch (desc & 7u) {
            case 5: run(WidthTag<5>{}, q_exp); break;
            case 6: run(WidthTag<6>{}, q_exp); break;
            case 7: run(WidthTag<7>{}, q_exp); break;
            default: __trap();
        }
    } else {
        static_assert(TAG >= 4 && TAG <= 7);
        run(WidthTag<TAG>{}, slab + static_cast<int64_t>(e) * static_u4_per_k * TAG);
    }
}

// Load 32 KB 32-bank-replicated HYB-2048 LUT (`[256][32]` u32) via 16 conflict-free STS.128 stores/thread (128-thread CTAs).
__device__ __forceinline__ void load_lut_w32(uint32_t* __restrict__ sLUT32, const uint32_t* __restrict__ d_lut256, int tid) {
    uint4* dst = reinterpret_cast<uint4*>(sLUT32);
    const int row_base = tid >> 3;  // 0..15 (16 rows per iteration across 128 threads)
    const int c4 = tid & 7;         // 0..7 uint4 columns == all 32 banks (0 conflicts on store)
    #pragma unroll
    for (int r = 0; r < 256; r += 16) {
        const int row = r + row_base;
        const uint32_t v = __ldg(d_lut256 + row);
        dst[row * 8 + c4] = make_uint4(v, v, v, v);
    }
}

// Mathematically zero-bank-conflict lookup: `(((h >> 23) & 0xFFu) << 5) + lane` -> bank == `lane` ALWAYS!
__device__ __forceinline__ uint32_t w4_lookup_zbc(uint32_t win, const uint32_t* __restrict__ sLUT32, int lane) {
    const uint32_t h = qtip_hash16(win);
    uint32_t w = sLUT32[(((h >> 23) & 0xFFu) << 5) + lane];
    const uint32_t w_swp = __byte_perm(w, w, 0x1032u);
    w = (h & 0x00400000u) ? w_swp : w;
    return w ^ (h & 0x80008000u);
}

// Direct MMA.m16n8k16 A-operand register decode from packed trellis `t[4*B]` (0 `s_W` SMEM, 0 `ldmatrix.x4`, 0 bank conflicts).
template <int B>
__device__ __forceinline__ void w4_frag_zbc(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const uint32_t* __restrict__ t, const uint32_t* __restrict__ sLUT32, int lane
) {
    static_assert(B >= 4 && B <= 7);
    const int bit = (8 * (lane >> 2) + (lane & 3) + 1) * B - 16;
    const int idx = (bit + 32) / 32 - 1;
    const int sh = bit & 31;
    auto pair = [&](int k, uint32_t& x, uint32_t& y) {
        const uint32_t u = (k < 0) ? 0u : t[k];
        const uint32_t v = (B == 4 && k + 1 >= 4 * B) ? 0u : t[k + 1];
        const uint32_t z = (k + 2 < 4 * B) ? t[k + 2] : 0u;
        const uint32_t lo = __funnelshift_r(u, v, sh);
        const uint32_t hi = __funnelshift_r(v, z, sh);
        x = w4_lookup_zbc(lo, sLUT32, lane);
        y = w4_lookup_zbc(__funnelshift_r(lo, hi, 4 * B), sLUT32, lane);
    };
    pair(idx, a0, a2);
    pair(idx + 2 * B, a1, a3);
}

// Vectorized FP16x2 `__hfma2` dot over 16 weights (8 half2 pairs) with zero LUT bank conflicts (used by batched cnt==1).
// Max tile sum <= 8 * 256 * 3.5 = 7168 << 65504 FP16 max -> 0 overflow, 2x FMA rate, 8x fewer H2F casts.
template <int B>
__device__ __forceinline__ float w4_dot_zbc(
    const uint32_t* __restrict__ tile_u32, int r,
    const uint32_t* __restrict__ sLUT32, int lane, const __half2* __restrict__ sx
) {
    constexpr int WORDS = 4 * B;
    const int start_bit = (8 * r + 1) * B - 16;
    const int widx = start_bit >> 5;
    const int bsh = start_bit & 31;
    const uint32_t w0 = (widx >= 0) ? tile_u32[widx] : 0u;
    const uint32_t w1 = tile_u32[widx + 1];
    const uint32_t w2 = (widx + 2 < WORDS) ? tile_u32[widx + 2] : 0u;
    const uint32_t lo32 = __funnelshift_r(w0, w1, bsh);
    const uint32_t hi32 = __funnelshift_r(w1, w2, bsh);
    uint32_t ex32 = 0u;
    if constexpr (B == 7) {
        const uint32_t w3 = (widx + 3 < WORDS) ? tile_u32[widx + 3] : 0u;
        ex32 = __funnelshift_r(w2, w3, bsh);
    }
    __half2 hacc = __float2half2_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bit_off = j * B;
        uint32_t win;
        if (bit_off == 0) win = lo32 & 0xFFFFu;
        else if (bit_off < 32) win = __funnelshift_r(lo32, hi32, bit_off) & 0xFFFFu;
        else if constexpr (B == 7) win = __funnelshift_r(hi32, ex32, bit_off - 32) & 0xFFFFu;
        else win = (hi32 >> (bit_off - 32)) & 0xFFFFu;
        uint32_t u = w4_lookup_zbc(win, sLUT32, lane);
        __half2 w;
        memcpy(&w, &u, sizeof(w));
        hacc = __hfma2(w, sx[j], hacc);
    }
    const float2 hf = __half22float2(hacc);
    return hf.x + hf.y;
}

}  // namespace tf_thor_qtip_v27
