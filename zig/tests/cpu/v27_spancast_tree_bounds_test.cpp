// SPDX-License-Identifier: Apache-2.0
// Host CPU bounds-check and algorithmic mirror test for V27 Track B2 (`thor_dspark16_v27_tree.cuh`).
// Exhaustively checks every SMEM index against exact static shared-memory array extents across
// normal, boundary, overflow, degenerate, NaN, tie, and graft configurations (ZERO GPU needed).

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

static constexpr int V27_SLOT_K = 32;
static constexpr int V27_TREE_MAX_NODES = 24;
static constexpr int V27_TREE_MAX_DEPTH = 15;
static constexpr int DS_VOCAB_SIZE = 248320;
static constexpr float NEG = -1.0e30f;

template <typename T, int N>
struct Checked1D {
    T data[N]{};
    T& at(int i, const char* name, int line) {
        if (i < 0 || i >= N) {
            std::fprintf(stderr, "SMEM OOB 1D %s[%d] (len=%d) at line %d\n", name, i, N, line);
            std::abort();
        }
        return data[i];
    }
};

template <typename T, int R, int C>
struct Checked2D {
    T data[R][C]{};
    T& at(int r, int c, const char* name, int line) {
        if (r < 0 || r >= R || c < 0 || c >= C) {
            std::fprintf(stderr, "SMEM OOB 2D %s[%d][%d] (shape=%dx%d) at line %d\n", name, r, c, R, C, line);
            std::abort();
        }
        return data[r][c];
    }
};

static int v27_logp_argmax_cpu(const float vals[32]) {
    uint32_t best_key = 0xFFFFFFFFu;
    for (int lane = 0; lane < 32; ++lane) {
        float a = std::fabs(vals[lane]);
        uint32_t key = 0;
        std::memcpy(&key, &a, 4);
        if (key < best_key) best_key = key;
    }
    for (int lane = 0; lane < 32; ++lane) {
        float a = std::fabs(vals[lane]);
        uint32_t key = 0;
        std::memcpy(&key, &a, 4);
        if (key == best_key) return lane;
    }
    return 0;
}

struct SimOut {
    int nodes = 0;
    int max_depth_used = 0;
    int spine_len = 0;
    int literal_nodes = 0;
    uint32_t tokens[V27_TREE_MAX_NODES]{};
    int32_t parents[V27_TREE_MAX_NODES]{};
    uint32_t anc_mask[V27_TREE_MAX_NODES]{};
    uint8_t depths[V27_TREE_MAX_NODES]{};
};

// Exact mirror of fixed `tf_dspark16_v27_spancast_tree_k` loop + bounds guards.
static SimOut run_spancast_sim(
    int K_depth, int max_nodes, int max_depth,
    const std::vector<std::vector<float>>& scores_by_depth,
    const std::vector<std::vector<int32_t>>& toks_by_depth,
    const std::vector<int32_t>& graft_toks,
    int graft_match,
    bool inject_nan_on_high_lanes
) {
    const int M = std::max(1, std::min(max_nodes, V27_TREE_MAX_NODES));
    const int KD = std::max(0, std::min(K_depth, std::min(max_depth, V27_TREE_MAX_DEPTH)));
    const int max_steps = M - 1;

    Checked2D<float, V27_TREE_MAX_NODES, 33> s_edge;
    Checked1D<float, V27_TREE_MAX_NODES> s_lp;
    Checked2D<int32_t, V27_TREE_MAX_NODES, 33> s_child;
    Checked1D<int32_t, V27_TREE_MAX_NODES> s_parent;
    Checked2D<int32_t, V27_TREE_MAX_NODES, 5> s_hist;
    Checked1D<int32_t, V27_TREE_MAX_NODES> s_depth;
    Checked1D<uint32_t, V27_TREE_MAX_NODES> s_path;
    Checked1D<uint8_t, V27_TREE_MAX_NODES> s_lit;
    Checked1D<int32_t, 16> s_graft_toks;

    for (int i = 0; i < 5; ++i) s_hist.at(0, i, "s_hist", __LINE__) = 100 + i;
    const int sam_n = std::max(0, std::min(16, static_cast<int>(graft_toks.size())));
    for (int i = 0; i < 16; ++i) {
        s_graft_toks.at(i, "s_graft_toks", __LINE__) = (i < sam_n) ? graft_toks[i] : -1;
    }
    s_parent.at(0, "s_parent", __LINE__) = -1;
    s_depth.at(0, "s_depth", __LINE__) = 0;
    s_path.at(0, "s_path", __LINE__) = 1u;
    s_lp.at(0, "s_lp", __LINE__) = 0.0f;
    s_lit.at(0, "s_lit", __LINE__) = (sam_n > 0) ? 1u : 0u;
    int s_actual_nodes = 1;
    int s_lit_cnt = 0;

    float top[32];
    int arg[32];
    for (int lane = 0; lane < 32; ++lane) {
        top[lane] = (inject_nan_on_high_lanes && lane >= V27_TREE_MAX_NODES)
            ? std::numeric_limits<float>::quiet_NaN()
            : NEG;
        arg[lane] = 0;
    }

    int iters = 0;
    for (int u = 0; u < V27_TREE_MAX_NODES - 1; ++u) {
        if (u >= max_steps || u >= s_actual_nodes) break;
        ++iters;
        const int next_u = u + 1;
        assert(next_u >= 1 && next_u < V27_TREE_MAX_NODES);
        const int j = s_depth.at(u, "s_depth", __LINE__);
        if (j < KD) {
            float lane_scores[32];
            int32_t next_tok = (s_lit.at(u, "s_lit", __LINE__) && j < sam_n)
                ? s_graft_toks.at(j, "s_graft_toks", __LINE__)
                : -1;
            const bool has = (next_tok >= 0 && next_tok < DS_VOCAB_SIZE);
            const float mix = has ? (j ? 0.72f : (graft_match < 6 ? 0.25f : (graft_match < 8 ? 0.40f : 0.58f))) : 0.0f;
            bool any_hit = false;
            for (int lane = 0; lane < 32; ++lane) {
                if (has && toks_by_depth[j][lane] == next_tok) any_hit = true;
            }
            const bool extra = has && !any_hit;
            const float other = extra ? (s_lp.at(u, "s_lp", __LINE__) + std::log(mix)) : NEG;
            for (int lane = 0; lane < 32; ++lane) {
                const int32_t tok = toks_by_depth[j][lane];
                const float lp = scores_by_depth[j][lane];
                const bool hit = has && (tok == next_tok);
                const float cond = hit ? std::log(mix + (1.0f - mix) * std::exp(lp))
                                       : (lp + std::log(1.0f - mix));
                const float sc = (tok >= 0 && lp > -1e20f)
                    ? (s_lp.at(u, "s_lp", __LINE__) + std::min(0.0f, cond))
                    : NEG;
                lane_scores[lane] = sc;
                s_edge.at(u, lane, "s_edge", __LINE__) = sc;
                s_child.at(u, lane, "s_child", __LINE__) = tok;
            }
            s_edge.at(u, 32, "s_edge", __LINE__) = other;
            s_child.at(u, 32, "s_child", __LINE__) = next_tok;

            const int c_best = v27_logp_argmax_cpu(lane_scores);
            const float high = lane_scores[c_best];
            top[u] = std::max(high, other);
            arg[u] = (other > high) ? 32 : c_best;
        }

        float top_v[32];
        for (int lane = 0; lane < 32; ++lane) {
            top_v[lane] = (lane < V27_TREE_MAX_NODES) ? top[lane] : NEG;
        }
        const int p = v27_logp_argmax_cpu(top_v);
        const int ix = arg[p];
        const float win = top_v[p];
        const bool valid_p = (p >= 0 && p < V27_TREE_MAX_NODES && ix >= 0 && ix <= 32 && win > -1e20f);
        const int32_t id = valid_p ? s_child.at(p, ix, "s_child", __LINE__) : -1;
        if (valid_p && id >= 0 && id < DS_VOCAB_SIZE) {
            const int d = s_depth.at(p, "s_depth", __LINE__) + 1;
            for (int lane = 0; lane < 5; ++lane) {
                s_hist.at(next_u, lane, "s_hist", __LINE__) =
                    (lane == 4) ? id : s_hist.at(p, lane + 1, "s_hist", __LINE__);
            }
            s_parent.at(next_u, "s_parent", __LINE__) = p;
            s_depth.at(next_u, "s_depth", __LINE__) = d;
            s_path.at(next_u, "s_path", __LINE__) = s_path.at(p, "s_path", __LINE__) | (1u << next_u);
            s_lp.at(next_u, "s_lp", __LINE__) = win;
            const uint8_t is_l = (s_lit.at(p, "s_lit", __LINE__) && d >= 1 && d <= sam_n &&
                                  id == s_graft_toks.at(d - 1, "s_graft_toks", __LINE__)) ? 1u : 0u;
            s_lit.at(next_u, "s_lit", __LINE__) = is_l;
            if (is_l) ++s_lit_cnt;
            s_edge.at(p, ix, "s_edge", __LINE__) = NEG;
            s_actual_nodes = next_u + 1;

            float left[32];
            for (int lane = 0; lane < 32; ++lane) left[lane] = s_edge.at(p, lane, "s_edge", __LINE__);
            const float alt = s_edge.at(p, 32, "s_edge", __LINE__);
            const int c2 = v27_logp_argmax_cpu(left);
            const float h2 = left[c2];
            top[p] = std::max(h2, alt);
            arg[p] = (alt > h2) ? 32 : c2;
        }
    }

    assert(iters <= std::max(0, M - 1));
    assert(iters <= V27_TREE_MAX_NODES - 1);
    const int n = std::max(1, std::min(s_actual_nodes, M));
    assert(n >= 1 && n <= M && n <= V27_TREE_MAX_NODES);

    SimOut out{};
    out.nodes = n;
    out.literal_nodes = s_lit_cnt;
    for (int lane = 0; lane < V27_TREE_MAX_NODES; ++lane) {
        if (lane < n) {
            out.tokens[lane] = static_cast<uint32_t>(s_hist.at(lane, 4, "s_hist", __LINE__));
            out.parents[lane] = s_parent.at(lane, "s_parent", __LINE__);
            out.anc_mask[lane] = s_path.at(lane, "s_path", __LINE__);
            out.depths[lane] = static_cast<uint8_t>(s_depth.at(lane, "s_depth", __LINE__));
            if (lane > 0) {
                assert(out.parents[lane] >= 0 && out.parents[lane] < lane);
                assert(out.depths[lane] == out.depths[out.parents[lane]] + 1);
                assert(out.depths[lane] <= KD);
                assert(out.anc_mask[lane] == (out.anc_mask[out.parents[lane]] | (1u << lane)));
            }
            out.max_depth_used = std::max(out.max_depth_used, static_cast<int>(out.depths[lane]));
        } else {
            out.parents[lane] = -1;
        }
    }
    return out;
}

int main() {
    // Prepare deterministic log-probs and tokens across all 15 depths.
    std::vector<std::vector<float>> scores(V27_TREE_MAX_DEPTH, std::vector<float>(32));
    std::vector<std::vector<int32_t>> toks(V27_TREE_MAX_DEPTH, std::vector<int32_t>(32));
    for (int d = 0; d < V27_TREE_MAX_DEPTH; ++d) {
        for (int c = 0; c < 32; ++c) {
            scores[d][c] = -0.15f * static_cast<float>(c + 1) - 0.02f * static_cast<float>(d);
            toks[d][c] = 1000 + d * 64 + c;
        }
    }

    int cases = 0;
    const int node_caps[] = { -5, 0, 1, 2, 3, 10, 20, 24, 32, 64, 100 };
    const int depth_caps[] = { -1, 0, 1, 5, 10, 15, 24 };
    const std::vector<int32_t> empty_graft{};
    const std::vector<int32_t> full_graft{ 1000, 1065, 99999, 1192, 1256, 1320, 1384, 1448,
                                           1512, 1576, 1640, 1704, 1768, 1832, 1896, 1960, 2024 };

    for (int mn : node_caps) {
        for (int md : depth_caps) {
            for (int gmode = 0; gmode < 3; ++gmode) {
                const auto& g = (gmode == 0) ? empty_graft : full_graft;
                const bool nan_hi = (gmode == 2);
                const SimOut o = run_spancast_sim(md, mn, md, scores, toks, g, 8, nan_hi);
                const int exp_M = std::max(1, std::min(mn, V27_TREE_MAX_NODES));
                const int exp_KD = std::max(0, std::min(md, V27_TREE_MAX_DEPTH));
                assert(o.nodes >= 1 && o.nodes <= exp_M);
                if (exp_KD == 0 || exp_M == 1) {
                    assert(o.nodes == 1);
                } else {
                    assert(o.nodes == exp_M);
                }
                assert(o.max_depth_used <= exp_KD);
                ++cases;
            }
        }
    }

    // Degenerate all-NEG / invalid token IDs: must terminate cleanly at 1 node without OOB.
    std::vector<std::vector<float>> neg_scores(V27_TREE_MAX_DEPTH, std::vector<float>(32, NEG));
    std::vector<std::vector<int32_t>> bad_toks(V27_TREE_MAX_DEPTH, std::vector<int32_t>(32, -1));
    const SimOut o_neg = run_spancast_sim(10, 24, 10, neg_scores, bad_toks, empty_graft, 0, true);
    assert(o_neg.nodes == 1);
    ++cases;

    // Regression case: exact Wave-2 crash parameters (M=20, D=10) + max (M=24, D=15).
    const SimOut o20 = run_spancast_sim(10, 20, 10, scores, toks, full_graft, 9, true);
    assert(o20.nodes == 20 && o20.max_depth_used >= 1 && o20.max_depth_used <= 10);
    assert(o20.literal_nodes >= 1);
    const SimOut o24 = run_spancast_sim(15, 24, 15, scores, toks, full_graft, 9, true);
    assert(o24.nodes == 24 && o24.max_depth_used >= 1 && o24.max_depth_used <= 15);
    cases += 2;

    std::printf("PASS: v27_spancast_tree_bounds_test (%d/%d cases, 0 SMEM OOB, M=20/D=10 & M=24/D=15 verified)\n",
                cases, cases);
    return 0;
}
