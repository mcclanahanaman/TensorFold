// V25 A1 decode-saturation kernels (default OFF, gated by TF_THOR_V25_QMMF_SPLITK).
// Included inside namespace tf_qmmf in qmmf.cu.
// Plain cp.async.cg (EF=false) avoids CUDA 13.2 sm_110a cp.async+L2::cache_hint LDGSTS desc[UR_odd] miscompilation.
#pragma once

template <int MODE, int BM, int BN, int STAGES, bool F32, bool CLUSTER>
__device__ __forceinline__ void qmmf_v25_body(
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs,
        float scale, void* __restrict__ out, float* __restrict__ part,
        int M, int N, int K, int SK, int npad, int ldx, int group, int local_tile) {
    (void)npad;
    constexpr int WM = 1, WN = 4;
    using T = Tile<MODE, BM, BN, WM, WN, STAGES>;
    static_assert(BN == 32 || BN == 64, "V25 A1 supports BN=32 and BN=64");
    static_assert(STAGES >= 2 && STAGES <= 4, "V25 A1 supports STAGES in [2, 4]");

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WN;
    const int wn = warp % WN;

    const int KG = K / GS;
            const int per = KG / SK;
    const int2 at = tile_of(local_tile, M, N, BM, BN, group);
    const int m0 = at.x;
    const int n0 = at.y;
        const int slice = static_cast<int>(blockIdx.z);
    const int g0 = slice * per;

    auto stage = [&](int s) { return buf + s * T::STAGE; };
    auto load = [&](int s, int g, int what) {
        unsigned char* p = stage(s);
        if (what & 1) {
            for (int c = tid; c < BM * T::CHUNKS; c += T::THREADS) {
                const int r = c / T::CHUNKS;
                const int ch = c % T::CHUNKS;
                const int row = min(m0 + r, M - 1);
                cp16z(p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16,
                      x + static_cast<size_t>(row) * ldx + static_cast<size_t>(g) * GS + ch * 8,
                      m0 + r < M);
            }
        }
        if (!(what & 2)) return;
        unsigned char* pw = p + T::X;
        constexpr int TILE_BYTES = MODE == FP4 ? 64 * GS / 2 : MODE == BF16 ? 64 * GS * 2 : 64 * GS;
        if constexpr (BN == 32) {
            const int half = (n0 % 64) / 32;
            const size_t w_base = (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES + half * (TILE_BYTES / 2);
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + w_base + c * 16);
            if constexpr (T::S > 0) {
                unsigned char* ps = pw + T::W;
                const size_t s_base = (static_cast<size_t>(n0 / 64) * KG + g) * (2 * T::S) + half * T::S;
                for (int c = tid; c < T::S / 16; c += T::THREADS)
                    cp16(ps + c * 16, bs + s_base + c * 16);
            }
        } else {
            const size_t w_base = (static_cast<size_t>(n0 / 64) * KG + g) * TILE_BYTES;
            for (int c = tid; c < T::W / 16; c += T::THREADS)
                cp16(pw + c * 16, w + w_base + c * 16);
            if constexpr (T::S > 0) {
                unsigned char* ps = pw + T::W;
                const size_t s_base = (static_cast<size_t>(n0 / 64) * KG + g) * T::S;
                for (int c = tid; c < T::S / 16; c += T::THREADS)
                    cp16(ps + c * 16, bs + s_base + c * 16);
            }
        }
    };

    float acc[T::MT][T::NT][4];
#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // Weight-first PDL prologue: stream weights while prior kernel finishes, then wait before reading X.
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
        if (s < per) load(s, g0 + s, 2);
    qmm_frag::grid_wait();
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s, 1);
        commit();
    }

    for (int it = 0; it < per; ++it) {
        wait<STAGES - 2>();
        __syncthreads();
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next, 3);
        commit();

        const unsigned char* p = stage(it % STAGES);
        const unsigned char* pw = p + T::X;
        const uint8_t* ps = p + T::X + T::W;
        float d[T::MT][T::NT][4];
        uint4 wq[T::NT];
        uint32_t sq[T::NT][2];
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int jj = wn * T::NT + j;
            const int col = wn * (BN / WN) + j * 8 + (lane & 3) * 2;
            if constexpr (MODE == FP4 || MODE == FP8G) {
                const uint2 v = *reinterpret_cast<const uint2*>(ps + col * 4);
                sq[j][0] = v.x;
                sq[j][1] = v.y;
            } else if constexpr (MODE == MXFP8) {
                const uint32_t v = *reinterpret_cast<const uint32_t*>(ps + col * 2);
                sq[j][0] = v & 0xFFFFu;
                sq[j][1] = v >> 16;
            }
            if constexpr (MODE == FP4) {
                const uint2 u = reinterpret_cast<const uint2*>(pw)[jj * 32 + lane];
                wq[j] = make_uint4(u.x, u.y, 0u, 0u);
            } else if constexpr (MODE != BF16) {
                wq[j] = reinterpret_cast<const uint4*>(pw)[jj * 32 + lane];
            }
        }
#pragma unroll
        for (int kt = 0; kt < GS / 16; ++kt) {
            uint32_t a[T::MT][4];
#pragma unroll
            for (int i = 0; i < T::MT; ++i) {
                const int r = wm * (BM / WM) + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int ch = kt * 2 + (lane >> 4);
                ldmatrix4(a[i], p + r * T::ROW + swz<T::CHUNKS>(r, ch) * 16);
            }
#pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                uint32_t b0, b1;
                if constexpr (MODE == FP4) {
                    const uint32_t word = kt < 2 ? wq[j].x : wq[j].y;
#if TF_FP_NATIVE
                    tf_common::e2m1_pairs(word, kt & 1, b0, b1);
#else
                    b0 = fp4pair(word, (kt & 1) * 8);
                    b1 = fp4pair(word, (kt & 1) * 8 + 4);
#endif
                } else if constexpr (MODE == BF16) {
                    const uint2 v = reinterpret_cast<const uint2*>(pw)[((wn * T::NT + j) * 4 + kt) * 32 + lane];
                    b0 = v.x;
                    b1 = v.y;
                } else {
                    const uint32_t word = comp(wq[j], kt);
                    fp8pairs(word, b0, b1);
                }
#pragma unroll
                for (int i = 0; i < T::MT; ++i) {
                    if constexpr (MODE == FP8 || MODE == BF16) mma(acc[i][j], a[i], b0, b1);
                    else if (MODE == FP4 || (MODE == MXFP8 && (kt & 1) == 0) || (MODE == FP8G && kt == 0))
                        mma0(d[i][j], a[i], b0, b1);
                    else mma(d[i][j], a[i], b0, b1);
                }
            }
            if constexpr (MODE == FP4 || MODE == MXFP8 || MODE == FP8G) {
                if (MODE == FP4 || (MODE == MXFP8 && (kt & 1)) || (MODE == FP8G && kt == GS / 16 - 1)) {
                    const int blk = MODE == FP4 ? kt : kt / 2;
#pragma unroll
                    for (int j = 0; j < T::NT; ++j) {
                        float s0, s1;
                        if constexpr (MODE == FP8G) {
                            s0 = __uint_as_float(sq[j][0]);
                            s1 = __uint_as_float(sq[j][1]);
                        } else if constexpr (MODE == FP4) {
                            s0 = e4m3f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                            s1 = e4m3f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                        } else {
                            s0 = e8m0f(static_cast<uint8_t>(sq[j][0] >> (8 * blk)));
                            s1 = e8m0f(static_cast<uint8_t>(sq[j][1] >> (8 * blk)));
                        }
#pragma unroll
                        for (int i = 0; i < T::MT; ++i)
#pragma unroll
                            for (int e = 0; e < 4; ++e) acc[i][j][e] = __fmaf_rn(d[i][j][e], (e & 1) ? s1 : s0, acc[i][j][e]);
                    }
                }
            }
        }
    }
    wait<0>();
    __syncthreads();
    if constexpr (CLUSTER) {
#if __CUDA_ARCH__ < 900
        __trap();
#else
        auto cluster = cooperative_groups::this_cluster();
        float* mine = reinterpret_cast<float*>(buf);
        if (slice != 0) {
#pragma unroll
            for (int i = 0; i < T::MT; ++i)
#pragma unroll
                for (int j = 0; j < T::NT; ++j)
#pragma unroll
                    for (int e = 0; e < 4; ++e) mine[((i * T::NT + j) * 4 + e) * T::THREADS + tid] = acc[i][j][e];
        }
        cluster.sync();
        if (slice == 0) {
            for (int peer = 1; peer < SK; ++peer) {
                const float* theirs = cluster.map_shared_rank(mine, peer);
#pragma unroll
                for (int i = 0; i < T::MT; ++i)
#pragma unroll
                    for (int j = 0; j < T::NT; ++j)
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            acc[i][j][e] = acc[i][j][e] + theirs[((i * T::NT + j) * 4 + e) * T::THREADS + tid];
            }
        }
        cluster.sync();
        if (slice != 0) return;
#endif
    }

#pragma unroll
    for (int i = 0; i < T::MT; ++i)
#pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int col = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                if (!CLUSTER && SK > 1) {
                    float* dst = part + (static_cast<size_t>(slice) * M + row) * N + col;
                    if (col < N) dst[0] = acc[i][j][2 * h];
                    if (col + 1 < N) dst[1] = acc[i][j][2 * h + 1];
                    continue;
                }
                const float v0 = acc[i][j][2 * h] * scale;
                const float v1 = acc[i][j][2 * h + 1] * scale;
                if constexpr (F32) {
                    float* dst = reinterpret_cast<float*>(out) + static_cast<size_t>(row) * N + col;
                    if (col < N) dst[0] = v0;
                    if (col + 1 < N) dst[1] = v1;
                } else {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + static_cast<size_t>(row) * N + col;
                    if (col + 1 < N && (N & 1) == 0)
                        *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                    else {
                        if (col < N) dst[0] = __float2bfloat16_rn(v0);
                        if (col + 1 < N) dst[1] = __float2bfloat16_rn(v1);
                    }
                }
            }
        }
}

#define TF_V25_MX8(NAME, BN, STAGES, F32) \
extern "C" __global__ void __launch_bounds__(128) NAME( \
        const __nv_bfloat16* __restrict__ x, const unsigned char* __restrict__ w, const uint8_t* __restrict__ bs, \
        float scale, void* __restrict__ out, float* __restrict__ part, \
        int M, int N, int K, int SK, int npad, int ldx, int group) { \
    qmm_frag::grid_launch(); \
    qmmf_v25_body<MXFP8, 16, BN, STAGES, F32, false>( \
        x, w, bs, scale, out, part, M, N, K, SK, npad, ldx, group, static_cast<int>(blockIdx.x)); \
}

TF_V25_MX8(tf_qmmf_v25_mx8_n32_s3_p_f32,  32, 3, true)
TF_V25_MX8(tf_qmmf_v25_mx8_n64_s2_p_bf16, 64, 2, false)
TF_V25_MX8(tf_qmmf_v25_mx8_n32_s3_p_bf16, 32, 3, false)
#undef TF_V25_MX8

