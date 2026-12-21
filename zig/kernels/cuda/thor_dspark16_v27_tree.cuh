// SPDX-License-Identifier: Apache-2.0
// V27 Track B2: True Multi-Step Markov + WideEngram-56 + Slot-SAM 20->10 Best-First Branching Proposal Tree.
// Credit: ALDRISE (@robertjala, Apache-2.0, src/w15_pctree.cuh, src/w18_pctree.cuh).
// Expands EVERY placed branch node with its OWN 5-token ancestral history so branch forks continue multi-step!
// Single-CTA (256 threads), static SMEM (~18.5 KB), 0 spills (STACK:0 LOCAL:0), 0 odd LDGSTS, CUDA-graph safe.
#pragma once
#include "thor_dspark16_v27_shortlist.cuh"

namespace thor_dspark_v27 {

// Compact 448-byte single-DMA output struct (ABI-exact to `V27TreeOut` in `cuda_v27_tree.zig`).
struct alignas(16) V27TreeOut {
    uint32_t nodes;                       // Actual placed nodes in [1 .. V27_TREE_MAX_NODES]
    uint32_t max_depth_used;              // Deepest placed depth in [0 .. V27_TREE_MAX_DEPTH]
    uint32_t spine_len;                   // Length of primary greedy spine [0 .. V27_TREE_MAX_DEPTH]
    uint32_t literal_nodes;               // Count of nodes aligned with Slot-SAM/Dual-SAM graft
    uint32_t tokens[V27_TREE_MAX_NODES];  // tokens[0] = anchor; tokens[1..nodes-1] = best-first tree drafts
    int32_t  parents[V27_TREE_MAX_NODES]; // parents[0] = -1; 0 <= parents[i] < i
    uint32_t anc_mask[V27_TREE_MAX_NODES];// Bitmask of ancestors including self
    float    reach[V27_TREE_MAX_NODES];   // Exact full-vocab cumulative reach probability exp(lp[i])
    uint8_t  depths[V27_TREE_MAX_NODES];  // Node depth from root (0..max_depth)
    uint8_t  _pad[8];
};
static_assert(sizeof(V27TreeOut) == 432, "V27TreeOut ABI must be 432 bytes");

// Optional async-uploaded Slot-SAM / Dual-SAM literal graft input (ABI-exact to `V27GraftIn`).
struct alignas(16) V27GraftIn {
    int32_t len;
    int32_t match_len;
    int32_t _pad[2];
    int32_t toks[16];
};
static_assert(sizeof(V27GraftIn) == 80, "V27GraftIn ABI must be 80 bytes");

// Warp argmax over non-positive log-probabilities; lowest lane wins exact ties.
__device__ __forceinline__ int v27_logp_argmax(float x) {
    const unsigned key = __float_as_uint(fabsf(x));
    const unsigned best = __reduce_min_sync(0xffffffffu, key);
    return __ffs(__ballot_sync(0xffffffffu, key == best)) - 1;
}

} // namespace thor_dspark_v27

extern "C" {

// Single-CTA GPU Best-First Multi-Step Markov + WideEngram-56 + Slot-SAM Branching Tree (e.g., 20->10).
// Grid: (1, 1, 1), Block: 256.
__global__ void __launch_bounds__(256, 1)
tf_dspark16_v27_spancast_tree_k(
    const float* __restrict__ d_hp,
    const float* __restrict__ d_q34,
    const float* __restrict__ d_q56,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0, const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0, const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0, const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0, const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const thor_dspark_v27::V27DraftSlot* __restrict__ slots, // [K_depth]
    const int32_t* __restrict__ d_sub_ids,
    const int8_t*  __restrict__ sel_succ_i8,
    const float*   __restrict__ sel_succ_sc,
    const int32_t* __restrict__ d_hist_init,                  // [5], d_hist_init[4] == anchor
    const thor_dspark_v27::V27GraftIn* __restrict__ d_graft,  // nullable
    thor_dspark_v27::V27TreeOut* __restrict__ out,
    uint32_t* __restrict__ d_draft_toks,                      // optional spine write [max_d]
    float*    __restrict__ d_dr_conf_probs,                   // optional spine conf [max_d]
    int K_depth, int max_nodes, int max_depth, int V_sub, int mk_vocab
) {
    using namespace thor_dspark_v27;
    constexpr unsigned ALL = 0xffffffffu;
    constexpr float NEG = -1.0e30f;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const int M  = max(1, min(max_nodes, V27_TREE_MAX_NODES));
    const int KD = max(0, min(K_depth, min(max_depth, V27_TREE_MAX_DEPTH)));
    // Strictly in [0, V27_TREE_MAX_NODES - 1] (0..23): guards against CUDA 13.2 cicc miscompiling `u + 1 < M`.
    const int max_steps = M - 1;

    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10], s_logits[32];
    __shared__ __align__(16) int8_t s_ei8[256];

    // Preloaded per-depth shortlist metadata (KD <= 15 => 15 * 32 * 16 B = 7.5 KB).
    __shared__ int32_t s_sub[V27_TREE_MAX_DEPTH][32], s_full[V27_TREE_MAX_DEPTH][32];
    __shared__ float   s_sc[V27_TREE_MAX_DEPTH][32],  s_uval[V27_TREE_MAX_DEPTH][32];
    __shared__ float   s_mx0[V27_TREE_MAX_DEPTH],     s_tail0[V27_TREE_MAX_DEPTH];

    // Frontier edges [24][33] (32 neural + 1 optional non-coincident literal slot) = 6.3 KB.
    __shared__ float    s_edge[V27_TREE_MAX_NODES][33], s_lp[V27_TREE_MAX_NODES];
    __shared__ int32_t  s_child[V27_TREE_MAX_NODES][33];
    __shared__ int32_t  s_parent[V27_TREE_MAX_NODES], s_hist[V27_TREE_MAX_NODES][5], s_depth[V27_TREE_MAX_NODES];
    __shared__ uint32_t s_path[V27_TREE_MAX_NODES];
    __shared__ uint8_t  s_lit[V27_TREE_MAX_NODES];
    __shared__ int32_t  s_graft_toks[16];
    __shared__ int32_t  s_graft_len, s_graft_match, s_actual_nodes, s_lit_cnt;

    for (int i = tid; i < KD * 32; i += 256) {
        const int j = i >> 5, c = i & 31;
        const int32_t sv = slots[j].sub[c];
        const float uv = slots[j].score[c];
        s_sub[j][c]  = sv;
        s_uval[j][c] = uv;
        s_full[j][c] = (sv >= 0 && sv < V_sub && uv > -1e20f) ? d_sub_ids[sv] : -1;
        s_sc[j][c]   = (sv >= 0 && sv < mk_vocab && uv > -1e20f) ? sel_succ_sc[sv] : 0.0f;
    }
    if (tid < KD) {
        s_mx0[tid]   = slots[tid].mx;
        s_tail0[tid] = slots[tid].tail;
    }
    if (tid < 5) s_hist[0][tid] = d_hist_init[tid];
    if (tid < 16) s_graft_toks[tid] = d_graft ? d_graft->toks[tid] : -1;
    if (tid == 0) {
        s_graft_len   = d_graft ? max(0, min(16, d_graft->len)) : 0;
        s_graft_match = d_graft ? max(0, d_graft->match_len) : 0;
        s_parent[0]   = -1;
        s_depth[0]    = 0;
        s_path[0]     = 1u;
        s_lp[0]       = 0.0f;
        s_lit[0]      = (s_graft_len > 0) ? 1u : 0u;
        s_actual_nodes = 1;
        s_lit_cnt     = 0;
    }
    __syncthreads();

    const int sam_n = s_graft_len;
    const int sam_match = s_graft_match;

    // Warp 0 holds per-node cached frontier max (lane i = node i in 0..23).
    float top = NEG;
    int arg = 0;

#pragma unroll 1
    for (int u = 0; u < V27_TREE_MAX_NODES - 1; ++u) {
        if (u >= max_steps || u >= s_actual_nodes) break;
        const int next_u = u + 1; // strictly in [1, M - 1] <= [1, V27_TREE_MAX_NODES - 1]
        const int j = s_depth[u];
        if (j < KD) {
            const float esc = v27_engram56_query_vec(
                d_hp + static_cast<int64_t>(j) * 256,
                d_q34 ? (d_q34 + static_cast<int64_t>(j) * 64) : nullptr,
                d_q56 ? (d_q56 + static_cast<int64_t>(j) * 64) : nullptr,
                sel_pred_cb, e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
                eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
                slots_34, slots_56,
                s_hist[u][0], s_hist[u][1], s_hist[u][2], s_hist[u][3], s_hist[u][4],
                tid, s_e34, s_e56, s_k34, s_k56, s_sw, s_ei8);

            const uint2 ev = reinterpret_cast<const uint2*>(s_ei8)[lane];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = wid + 8 * k;
                const int32_t sv = s_sub[j][c];
                const float uv = s_uval[j][c];
                float sc = uv;
                if (sv >= 0 && sv < mk_vocab && uv > -1e20f) {
                    const uint2 wv = reinterpret_cast<const uint2*>(sel_succ_i8 + static_cast<int64_t>(sv) * 256)[lane];
                    int acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(ev.x), 0);
                    acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(ev.y), acc);
                    acc = __reduce_add_sync(ALL, acc);
                    if (!lane) sc = fmaf(static_cast<float>(acc) * esc, s_sc[j][c], uv);
                }
                if (!lane) s_logits[c] = (uv > -1e20f) ? sc : NEG;
            }
            __syncthreads();

            if (!wid) {
                const int32_t tok = s_full[j][lane];
                const float z = s_logits[lane];
                const float mx = fmaxf(ds_warp_max(z), s_mx0[j]);
                const float mass = ds_warp_sum((z > -1e20f) ? __expf(z - mx) : 0.0f)
                                 + s_tail0[j] * __expf(s_mx0[j] - mx);
                const float logp = fminf(0.0f, z - mx - logf(fmaxf(mass, 1e-30f)));

                // Mix Slot-SAM / Dual-SAM literal continuation along exact prefix; merge coincident edges.
                const int32_t next = (s_lit[u] && j < sam_n) ? s_graft_toks[j] : -1;
                const bool has = (next >= 0 && next < DS_VOCAB_SIZE);
                const float mix = has ? (j ? 0.72f : (sam_match < 6 ? 0.25f : (sam_match < 8 ? 0.40f : 0.58f))) : 0.0f;
                const bool hit = has && (next == tok);
                const bool extra = has && !__any_sync(ALL, hit);
                const float cond = hit ? logf(mix + (1.0f - mix) * __expf(logp)) : (logp + logf(1.0f - mix));
                const float score = (tok >= 0 && z > -1e20f) ? (s_lp[u] + fminf(0.0f, cond)) : NEG;
                const float other = extra ? (s_lp[u] + logf(mix)) : NEG;

                s_edge[u][lane]  = score;
                s_child[u][lane] = tok;
                if (!lane) { s_edge[u][32] = other; s_child[u][32] = next; }
                __syncwarp();

                const int c_best = v27_logp_argmax(score);
                const float high = __shfl_sync(ALL, score, c_best);
                if (lane == u) {
                    top = fmaxf(high, other);
                    arg = (other > high) ? 32 : c_best;
                }
            }
        }
        __syncthreads();

        if (!wid) {
            const float top_v = (lane < V27_TREE_MAX_NODES) ? top : NEG;
            const int p = v27_logp_argmax(top_v);
            const int ix = __shfl_sync(ALL, arg, p);
            const float win = __shfl_sync(ALL, top_v, p);
            const bool valid_p = (p >= 0 && p < V27_TREE_MAX_NODES && ix >= 0 && ix <= 32 && win > -1e20f);
            const int32_t id = valid_p ? s_child[p][ix] : -1;
            if (valid_p && id >= 0 && id < DS_VOCAB_SIZE) {
                const int d = s_depth[p] + 1;
                if (lane < 5) s_hist[next_u][lane] = (lane == 4) ? id : s_hist[p][lane + 1];
                if (!lane) {
                    s_parent[next_u] = p;
                    s_depth[next_u]  = d;
                    s_path[next_u]   = s_path[p] | (1u << next_u);
                    s_lp[next_u]     = win;
                    const uint8_t is_l = (s_lit[p] && d >= 1 && d <= sam_n && id == s_graft_toks[d - 1]) ? 1u : 0u;
                    s_lit[next_u] = is_l;
                    if (is_l) ++s_lit_cnt;
                    s_edge[p][ix] = NEG;
                    s_actual_nodes = next_u + 1;
                }
                __syncwarp();
                // Refresh only the winning parent's cached frontier best.
                const float left = s_edge[p][lane];
                const float alt  = s_edge[p][32];
                const int c2 = v27_logp_argmax(left);
                const float h2 = __shfl_sync(ALL, left, c2);
                if (lane == p) {
                    top = fmaxf(h2, alt);
                    arg = (alt > h2) ? 32 : c2;
                }
            }
        }
        __syncthreads();
    }

    // Emit compact best-first topological tree + greedy spine fallback into d_draft_toks / d_dr_conf_probs.
    if (!wid) {
        const int n = max(1, min(s_actual_nodes, M));
        if (lane < V27_TREE_MAX_NODES) {
            if (lane < n) {
                out->tokens[lane]   = static_cast<uint32_t>(s_hist[lane][4]);
                out->parents[lane]  = s_parent[lane];
                out->anc_mask[lane] = s_path[lane];
                out->reach[lane]    = (lane == 0) ? 1.0f : __expf(fmaxf(-68.0f, s_lp[lane]));
                out->depths[lane]   = static_cast<uint8_t>(s_depth[lane]);
            } else {
                out->tokens[lane]   = 0u;
                out->parents[lane]  = -1;
                out->anc_mask[lane] = 0u;
                out->reach[lane]    = 0.0f;
                out->depths[lane]   = 0u;
            }
        }
        if (!lane) {
            int max_d_used = 0;
            for (int i = 1; i < n; ++i) max_d_used = max(max_d_used, s_depth[i]);
            // Walk highest-reach child from root for spine fallback tokens.
            int cur = 0, sp_len = 0;
            while (sp_len < KD) {
                int best_ch = -1;
                float best_lp = NEG;
                for (int i = cur + 1; i < n; ++i) {
                    if (s_parent[i] == cur && s_lp[i] > best_lp) {
                        best_lp = s_lp[i];
                        best_ch = i;
                    }
                }
                if (best_ch < 0) break;
                if (d_draft_toks) d_draft_toks[sp_len] = static_cast<uint32_t>(s_hist[best_ch][4]);
                if (d_dr_conf_probs) {
                    const float step_p = __expf(fmaxf(-20.0f, s_lp[best_ch] - s_lp[cur]));
                    d_dr_conf_probs[sp_len] = fminf(1.0f, fmaxf(1e-4f, step_p));
                }
                cur = best_ch;
                ++sp_len;
            }
            for (int j = sp_len; j < K_depth; ++j) {
                if (d_draft_toks) d_draft_toks[j] = static_cast<uint32_t>(s_hist[0][4]);
                if (d_dr_conf_probs) d_dr_conf_probs[j] = 1e-4f;
            }
            out->nodes          = static_cast<uint32_t>(n);
            out->max_depth_used = static_cast<uint32_t>(max_d_used);
            out->spine_len      = static_cast<uint32_t>(sp_len);
            out->literal_nodes  = static_cast<uint32_t>(s_lit_cnt);
        }
    }
}

} // extern "C"
