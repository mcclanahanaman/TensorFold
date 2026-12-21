// SPDX-License-Identifier: Apache-2.0
// V27 Track B2: Bit-Exact Solo M <= 24 Branching Tree Verifier (supports 20->10 & up to 24 nodes, depth <= 15).
// Included at the bottom of thor_lane.cu after thor_gdn_recover.cuh; leaves all legacy M <= 16 ABI untouched.
// Mathematical theorem: Heavy-Child-Last DFS requires <= 3 SMEM checkpoint slots for EVERY tree with M <= 30
// (f(k) = 1 + 2*f(k-1) => f(3)=15, f(4)=31) -> ZERO extra SMEM, STACK:0 LOCAL:0, 0 odd-UR LDGSTS, 0 ULP vs Plain!
#pragma once

namespace thor_gdn_tree24 {

constexpr int MAX_NODES = 24;
constexpr int MAX_DEPTH = 15;
constexpr int MAX_PATH  = 16; // depth <= 15 => at most 16 nodes on root-to-node path
constexpr int DFS_SLOTS = 3;  // proven sufficient for every M <= 30 tree

// Bit-packed register-only plan structs (no runtime array indexing -> STACK:0 LOCAL:0).
struct alignas(16) TreeConvPlan24 {
    uint64_t r01, r23, r45, r67;
    uint64_t r89, rab, rcd, ref;
    uint64_t rgh, rij, rkl, rmn;
    int32_t rows;
    int32_t _pad[3];
};

struct alignas(16) TreeDfsPlan24 {
    uint64_t node_w0;      // bytes 0..7   = dfs_node[0..7]
    uint64_t node_w1;      // bytes 8..15  = dfs_node[8..15]
    uint64_t node_w2;      // bytes 16..23 = dfs_node[16..23]
    uint64_t load_packed;  // 2 bits/step (0..23 -> 48 bits): 0 => -1, 1..3 => slot 0..2
    uint64_t save_packed;  // 2 bits/step (0..23 -> 48 bits): 0 => -1, 1..3 => slot 0..2
    int32_t rows;
    int32_t _pad;
};

struct alignas(16) TreePathPlan24 {
    uint64_t path_w0;      // bytes 0..7   = path[0..7]
    uint64_t path_w1;      // bytes 8..15  = path[8..15]
    uint64_t path_w2;      // bytes 16..23 = path[16..23]
    int32_t kept;
    int32_t _pad;
};

struct alignas(16) TreeAttnPlan24 {
    uint8_t  depths[MAX_NODES];
    uint32_t ancestor_mask[MAX_NODES];
    uint8_t  anc_path[MAX_NODES][MAX_PATH];
    int32_t  base_pos;
    int32_t  rows;
};

static_assert(sizeof(TreeConvPlan24) == 112, "TreeConvPlan24 ABI");
static_assert(sizeof(TreeDfsPlan24)  == 48,  "TreeDfsPlan24 ABI");
static_assert(sizeof(TreePathPlan24) == 32,  "TreePathPlan24 ABI");
static_assert(sizeof(TreeAttnPlan24) == 512, "TreeAttnPlan24 ABI");

__device__ __forceinline__ uint32_t conv_row_word24(const TreeConvPlan24& p, int r) {
    const uint64_t q0 = (r < 4) ? ((r < 2) ? p.r01 : p.r23) : ((r < 6) ? p.r45 : p.r67);
    const uint64_t q1 = (r < 12) ? ((r < 10) ? p.r89 : p.rab) : ((r < 14) ? p.rcd : p.ref);
    const uint64_t q2 = (r < 20) ? ((r < 18) ? p.rgh : p.rij) : ((r < 22) ? p.rkl : p.rmn);
    const uint64_t q = (r < 8) ? q0 : ((r < 16) ? q1 : q2);
    return static_cast<uint32_t>((r & 1) ? (q >> 32) : q);
}

__device__ __forceinline__ int path_at24(const TreePathPlan24& p, int i) {
    const uint64_t w = (i < 8) ? p.path_w0 : ((i < 16) ? p.path_w1 : p.path_w2);
    return static_cast<int>((w >> ((i & 7) << 3)) & 0xFFull);
}

__device__ __forceinline__ int dfs_node_at24(const TreeDfsPlan24& p, int st) {
    const uint64_t w = (st < 8) ? p.node_w0 : ((st < 16) ? p.node_w1 : p.node_w2);
    return static_cast<int>((w >> ((st & 7) << 3)) & 0xFFull);
}

__device__ __forceinline__ int dfs_load_at24(const TreeDfsPlan24& p, int st) {
    return static_cast<int>((p.load_packed >> (st << 1)) & 3ull) - 1;
}

__device__ __forceinline__ int dfs_save_at24(const TreeDfsPlan24& p, int st) {
    return static_cast<int>((p.save_packed >> (st << 1)) & 3ull) - 1;
}

__device__ __forceinline__ float path_conv_act_rn24(
    const __nv_bfloat16* __restrict__ P,
    const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw,
    const TreePathPlan24& path,
    int i, int c
) {
    using namespace thor_gdn_rec;
    float acc = 0.0f;
#pragma unroll
    for (int tap = 0; tap < TAPS; ++tap) {
        const int idx = i + tap - (TAPS - 1);
        const float x = (idx < 0)
                            ? __bfloat162float(cs[(TAPS - 1 + idx) * C_DIM + c])
                            : __bfloat162float(P[static_cast<size_t>(path_at24(path, idx)) * PW_DIM + c]);
        acc = __fadd_rn(acc, __fmul_rn(__bfloat162float(cw[c * TAPS + tap]), x));
    }
    return bf_rn(__fdiv_rn(acc, __fadd_rn(1.0f, expf(-acc))));
}

template <thor_gdn_rec::StateFmt FMT>
__device__ __forceinline__ void tree24_verify_body_packed(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ v,  const float* __restrict__ gb,
    const float* __restrict__ log, const unsigned* __restrict__ ctl,
    int log_rows, const void* __restrict__ state,
    const TreeDfsPlan24& plan, float* __restrict__ ys_out
) {
    using namespace thor_gdn_rec;
    if (plan.rows <= 0) return;
    __shared__ uint32_t ckpt[DFS_SLOTS][8][128];

    const int hv = static_cast<int>(blockIdx.x);
    const int hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x);
    const int qwarp = tid >> 3, qlane = tid & 7;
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
    if (log != nullptr && ctl != nullptr) {
        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu, np = cword >> 16;
        if (np > 0u) {
            const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
            const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
            const unsigned u_lr = static_cast<unsigned>(log_rows);
            unsigned lr = (first < u_lr) ? first : (first % u_lr);
            for (unsigned p = 0u; p < np; ++p) {
                const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gl + (static_cast<size_t>(lr) * NV + hv) * 2));
                const float v_val = __ldg(vl + static_cast<size_t>(lr) * NV * DV + hv * DV + row);
                const float4* const k4_row = reinterpret_cast<const float4*>(log + (static_cast<size_t>(lr) * NK + hk) * DK);
                gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);
                const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
                const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
                unpack_u4_to_f8<FMT>(raw0, &s[0]);
                unpack_u4_to_f8<FMT>(raw1, &s[8]);
                if (++lr == u_lr) lr = 0u;
            }
        }
    }
    for (int st = 0; st < plan.rows; ++st) {
        const int ld = dfs_load_at24(plan, st);
        if (ld >= 0) {
            uint4 raw0 = make_uint4(ckpt[ld][0][tid], ckpt[ld][1][tid], ckpt[ld][2][tid], ckpt[ld][3][tid]);
            uint4 raw1 = make_uint4(ckpt[ld][4][tid], ckpt[ld][5][tid], ckpt[ld][6][tid], ckpt[ld][7][tid]);
            unpack_u4_to_f8<FMT>(raw0, &s[0]);
            unpack_u4_to_f8<FMT>(raw1, &s[8]);
        }
        const int r = dfs_node_at24(plan, st);
        const float2 gb2 = __ldg(reinterpret_cast<const float2*>(gb + (static_cast<size_t>(r) * NV + hv) * 2));
        const float v_val = __ldg(v + static_cast<size_t>(r) * NV * DV + hv * DV + row);
        const float4* const k4_row = reinterpret_cast<const float4*>(kn + (static_cast<size_t>(r) * NK + hk) * DK);
        gdn_step_qw(s, k4_row, qlane, v_val, gb2.x, gb2.y);
        const float4* const q4_row = reinterpret_cast<const float4*>(qn + (static_cast<size_t>(r) * NK + hk) * DK);
        const float o = gdn_readout_qw(s, q4_row, qlane);
        if (qlane == 0) ys_out[(static_cast<size_t>(r) * NV + hv) * DV + row] = o;
        const int sv = dfs_save_at24(plan, st);
        const bool next_cont = (st + 1 < plan.rows) && (dfs_load_at24(plan, st + 1) < 0);
        if (sv >= 0 || next_cont) {
            const uint4 raw0 = pack_f8_to_u4<FMT>(&s[0]);
            const uint4 raw1 = pack_f8_to_u4<FMT>(&s[8]);
            if (sv >= 0) {
                ckpt[sv][0][tid] = raw0.x; ckpt[sv][1][tid] = raw0.y; ckpt[sv][2][tid] = raw0.z; ckpt[sv][3][tid] = raw0.w;
                ckpt[sv][4][tid] = raw1.x; ckpt[sv][5][tid] = raw1.y; ckpt[sv][6][tid] = raw1.z; ckpt[sv][7][tid] = raw1.w;
            }
            if (next_cont) { unpack_u4_to_f8<FMT>(raw0, &s[0]); unpack_u4_to_f8<FMT>(raw1, &s[8]); }
        }
    }
}

__device__ __forceinline__ void tree24_verify_body_f32(
    const float* __restrict__ qn, const float* __restrict__ kn,
    const float* __restrict__ v,  const float* __restrict__ gb,
    const float* __restrict__ log, const unsigned* __restrict__ ctl,
    int log_rows, const void* __restrict__ state,
    const TreeDfsPlan24& plan, float* __restrict__ ys_out
) {
    using namespace thor_gdn_rec;
    if (plan.rows <= 0) return;
    __shared__ float ckpt[DFS_SLOTS][16][128];
    const int hv = static_cast<int>(blockIdx.x), hk = hv / (NV / NK);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.y) * 16 + warp * 4;
    const size_t sbase = static_cast<size_t>(hv) * DV * DK;

    float s[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) load_state4<SF_F32>(state, sbase + static_cast<size_t>(row0 + j) * DK + lane * 4, s[j]);

    if (log != nullptr && ctl != nullptr) {
        const unsigned cword = __shfl_sync(0xffffffffu, __ldg(ctl), 0);
        const unsigned first = cword & 0xffffu, np = cword >> 16;
        if (np > 0u) {
            const float* const vl = log + static_cast<size_t>(log_rows) * NK * DK;
            const float* const gl = vl + static_cast<size_t>(log_rows) * NV * DV;
            const unsigned u_lr = static_cast<unsigned>(log_rows);
            unsigned lr = (first < u_lr) ? first : (first % u_lr);
            for (unsigned p = 0u; p < np; ++p) {
                const size_t lrs = static_cast<size_t>(lr);
                const float4 k4 = *reinterpret_cast<const float4*>(log + (lrs * NK + hk) * DK + lane * 4);
                const float4 v4 = *reinterpret_cast<const float4*>(vl + lrs * NV * DV + hv * DV + row0);
                const float2 gb2 = *reinterpret_cast<const float2*>(gl + (lrs * NV + hv) * 2);
                const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w};
                gdn_step_rn(s, kk, vv, gb2.x, gb2.y);
                if (++lr == u_lr) lr = 0u;
            }
        }
    }
    for (int st = 0; st < plan.rows; ++st) {
        const int ld = dfs_load_at24(plan, st);
        if (ld >= 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) s[j][i] = ckpt[ld][j * 4 + i][tid];
        }
        const int r = dfs_node_at24(plan, st);
        const size_t rs = static_cast<size_t>(r);
        const float4 k4 = *reinterpret_cast<const float4*>(kn + (rs * NK + hk) * DK + lane * 4);
        const float4 v4 = *reinterpret_cast<const float4*>(v + rs * NV * DV + hv * DV + row0);
        const float2 gb2 = *reinterpret_cast<const float2*>(gb + (rs * NV + hv) * 2);
        const float4 q4 = *reinterpret_cast<const float4*>(qn + (rs * NK + hk) * DK + lane * 4);
        const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, vv[4] = {v4.x, v4.y, v4.z, v4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
        gdn_step_rn(s, kk, vv, gb2.x, gb2.y);
        float o4[4];
        gdn_readout_rn(s, qq, o4);
        if (lane == 0) *reinterpret_cast<float4*>(ys_out + (rs * NV + hv) * DV + row0) = make_float4(o4[0], o4[1], o4[2], o4[3]);
        const int sv = dfs_save_at24(plan, st);
        if (sv >= 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) ckpt[sv][j * 4 + i][tid] = s[j][i];
        }
    }
}

} // namespace thor_gdn_tree24

extern "C" {

__global__ void __launch_bounds__(128)
tf_thor_gdn_tree24_front_v32(
    const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
    const __nv_bfloat16* __restrict__ cw, const float* __restrict__ a_log,
    const float* __restrict__ dt_bias, float* __restrict__ qn, float* __restrict__ kn,
    float* __restrict__ v, float* __restrict__ gb, const thor_gdn_tree24::TreeConvPlan24 plan
) {
    using namespace thor_gdn_rec;
    using namespace thor_gdn_tree;
    const int r = static_cast<int>(blockIdx.x), u = static_cast<int>(blockIdx.y), t = static_cast<int>(threadIdx.x);
    if (r >= plan.rows) return;
    const uint32_t rw = thor_gdn_tree24::conv_row_word24(plan, r);
    const int warp = t >> 5, lane = t & 31;
    if (u < NK) {
        __shared__ float x[2][DK];
        x[0][t] = tree_conv_act_rn(P, cs, cw, rw, u * DK + t);
        x[1][t] = tree_conv_act_rn(P, cs, cw, rw, NK * DK + u * DK + t);
        __syncthreads();
        if (warp < 2) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { v4[j] = x[warp][lane * 4 + j]; ss = __fadd_rn(ss, __fmul_rn(v4[j], v4[j])); }
            float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(warp_sum_rn(ss), 1e-6f)));
            if (warp == 0) inv = __fmul_rn(inv, __fdiv_rn(1.0f, __fsqrt_rn(static_cast<float>(DK))));
            float* dst = warp == 0 ? qn + (static_cast<size_t>(r) * NK + u) * DK : kn + (static_cast<size_t>(r) * NK + u) * DK;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = __fmul_rn(v4[j], inv);
        }
    } else {
        const int hv = u - NK;
        v[static_cast<size_t>(r) * NV * DV + hv * DV + t] = tree_conv_act_rn(P, cs, cw, rw, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const float b = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(P[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, dt_bias[hv]);
            gb[(static_cast<size_t>(r) * NV + hv) * 2] = expf(__fmul_rn(-expf(a_log[hv]), sp > 20.0f ? sp : log1pf(expf(sp))));
            gb[(static_cast<size_t>(r) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

__global__ void __launch_bounds__(128, 2)
tf_thor_gdn_tree24_verify_v32_f32(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
    const float* __restrict__ gb, const float* __restrict__ log, const unsigned* __restrict__ ctl,
    int log_rows, const void* __restrict__ state, const thor_gdn_tree24::TreeDfsPlan24 plan, float* __restrict__ ys_out
) { thor_gdn_tree24::tree24_verify_body_f32(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out); }

__global__ void __launch_bounds__(128, 4)
tf_thor_gdn_tree24_verify_v32_f16(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
    const float* __restrict__ gb, const float* __restrict__ log, const unsigned* __restrict__ ctl,
    int log_rows, const void* __restrict__ state, const thor_gdn_tree24::TreeDfsPlan24 plan, float* __restrict__ ys_out
) { thor_gdn_tree24::tree24_verify_body_packed<thor_gdn_rec::SF_F16>(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out); }

__global__ void __launch_bounds__(128, 4)
tf_thor_gdn_tree24_verify_v32_bf16(
    const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ v,
    const float* __restrict__ gb, const float* __restrict__ log, const unsigned* __restrict__ ctl,
    int log_rows, const void* __restrict__ state, const thor_gdn_tree24::TreeDfsPlan24 plan, float* __restrict__ ys_out
) { thor_gdn_tree24::tree24_verify_body_packed<thor_gdn_rec::SF_BF16>(qn, kn, v, gb, log, ctl, log_rows, state, plan, ys_out); }

__global__ void __launch_bounds__(128)
tf_thor_gdn_tree24_commit_log_30l_v32(const thor_gdn_tree::TreeCommitBatch batch, const thor_gdn_tree24::TreePathPlan24 path) {
    using namespace thor_gdn_rec;
    const int i = static_cast<int>(blockIdx.x), u = static_cast<int>(blockIdx.y), li = static_cast<int>(blockIdx.z), t = static_cast<int>(threadIdx.x);
    if (i >= path.kept || li >= batch.n_layers) return;
    const thor_gdn_tree::TreeCommitLayer& L = batch.l[li];
    const unsigned cword = __ldg(L.ctl);
    const unsigned kr = ((cword & 0xffffu) + (cword >> 16) + static_cast<unsigned>(i)) % static_cast<unsigned>(batch.log_rows);
    float* const kn = L.log;
    float* const vl = kn + static_cast<size_t>(batch.log_rows) * NK * DK;
    float* const gl = vl + static_cast<size_t>(batch.log_rows) * NV * DV;
    const int warp = t >> 5, lane = t & 31;
    if (u < NK) {
        __shared__ float xk[DK];
        xk[t] = thor_gdn_tree24::path_conv_act_rn24(L.proj, L.conv, L.cw, path, i, NK * DK + u * DK + t);
        __syncthreads();
        if (warp == 0) {
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) { v4[j] = xk[lane * 4 + j]; ss = __fadd_rn(ss, __fmul_rn(v4[j], v4[j])); }
            const float inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(warp_sum_rn(ss), 1e-6f)));
            float* const dst = kn + (static_cast<size_t>(kr) * NK + u) * DK;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst[lane * 4 + j] = __fmul_rn(v4[j], inv);
        }
    } else {
        const int hv = u - NK;
        vl[static_cast<size_t>(kr) * NV * DV + hv * DV + t] = thor_gdn_tree24::path_conv_act_rn24(L.proj, L.conv, L.cw, path, i, 2 * NK * DK + hv * DV + t);
        if (t == 0) {
            const int r = thor_gdn_tree24::path_at24(path, i);
            const float b = __bfloat162float(L.proj[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + hv]);
            const float a = __bfloat162float(L.proj[static_cast<size_t>(r) * PW_DIM + C_DIM + NV * DV + NV + hv]);
            const float sp = __fadd_rn(a, L.dt[hv]);
            gl[(static_cast<size_t>(kr) * NV + hv) * 2] = expf(__fmul_rn(-expf(L.a_log[hv]), sp > 20.0f ? sp : log1pf(expf(sp))));
            gl[(static_cast<size_t>(kr) * NV + hv) * 2 + 1] = bf_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-b))));
        }
    }
}

__global__ void __launch_bounds__(256)
tf_thor_gdn_tree24_shift_30l_v32(const thor_gdn_tree::TreeShiftBatch batch, const thor_gdn_tree24::TreePathPlan24 path) {
    using namespace thor_gdn_rec;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x), li = static_cast<int>(blockIdx.y);
    if (c >= C_DIM || li >= batch.n_layers || path.kept <= 0) return;
    __nv_bfloat16* const win = batch.l[li].conv;
    const __nv_bfloat16* const P = batch.l[li].proj;
    const int k = path.kept;
    __nv_bfloat16 out[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) { const int src = t + k; out[t] = (src < 3) ? win[src * C_DIM + c] : P[static_cast<size_t>(thor_gdn_tree24::path_at24(path, src - 3)) * PW_DIM + c]; }
#pragma unroll
    for (int t = 0; t < 3; ++t) win[t * C_DIM + c] = out[t];
}

__global__ void __launch_bounds__(256)
tf_thor_ple_tree24_conv(
    const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS, const float* __restrict__ NC,
    const __nv_bfloat16* __restrict__ TAIL, const __nv_bfloat16* __restrict__ CW,
    const __nv_bfloat16* __restrict__ H, __nv_bfloat16* __restrict__ HOUT, __nv_bfloat16* __restrict__ NROW,
    float eps, int D, int S, const thor_gdn_tree24::TreeConvPlan24 plan
) {
    const int r = static_cast<int>(blockIdx.x), w = S * D, e = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (r >= plan.rows || e >= w) return;
    const uint32_t rw = thor_gdn_tree24::conv_row_word24(plan, r);
    const int s = e / D; const float fd = static_cast<float>(D);
    float acc = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int src = thor_gdn_tree::conv_tap_src(rw, t);
        float xv = (src < 0) ? tf_glue::bf(TAIL[static_cast<long long>(9 + src) * w + e])
                             : tf_glue::rbf(__fmul_rn(__fmul_rn(tf_glue::bf(GATED[static_cast<long long>(src) * w + e]),
                               __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[src * S + s], fd), eps)))), NC[e]));
        acc = __fmaf_rn(tf_glue::bf(CW[static_cast<long long>(e) * 4 + t]), xv, acc);
    }
    const float g = tf_glue::bf(GATED[static_cast<long long>(r) * w + e]);
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(tf_glue::bf(H[at]), tf_glue::rbf(__fadd_rn(g, tf_glue::rbf(tf_glue::tf_silu(tf_glue::rbf(acc)))))));
    NROW[at] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)))), NC[e]));
}

__global__ void __launch_bounds__(256)
tf_thor_ple_tree24_shift_tail(__nv_bfloat16* __restrict__ tail, const __nv_bfloat16* __restrict__ nrow, int wide, const thor_gdn_tree24::TreePathPlan24 path) {
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= wide || path.kept <= 0) return;
    const int k = path.kept;
    __nv_bfloat16 out[9];
#pragma unroll
    for (int t = 0; t < 9; ++t) { const int src = t + k; out[t] = (src < 9) ? tail[static_cast<long long>(src) * wide + c] : nrow[static_cast<long long>(thor_gdn_tree24::path_at24(path, src - 9)) * wide + c]; }
#pragma unroll
    for (int t = 0; t < 9; ++t) tail[static_cast<long long>(t) * wide + c] = out[t];
}

} // extern "C"
