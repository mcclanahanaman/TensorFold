//! V25 Track B (P0 + P1b + P2): 4-Specialist Pool Fix, Lookahead MoE Opt-Stop,
//! Linear JSON-SAM Tail Grafting, and Entropy-Budgeted Value-Slot Branching Tree.
//!
//! Pure-Zig, zero CUDA driver dependencies (hermetically host-testable).
//! Every behavior is strictly opt-in behind default-OFF `TF_THOR_V25_*` env flags
//! -> 100% bit-exact parity (`+0.000000` ΔNLL) when flags are unset/0.
const std = @import("std");

pub const v25_pool_fix_env = "TF_THOR_V25_POOL_FIX";
pub const v25_tree_opt_stop_env = "TF_THOR_V25_TREE_OPT_STOP";
pub const v25_tree_tau_env = "TF_THOR_V25_TREE_TAU";
pub const v25_tree_max_m_env = "TF_THOR_V25_TREE_MAX_M";
pub const v25_json_value_tree_env = "TF_THOR_V25_JSON_VALUE_TREE";
pub const v25_opt_stop_lookahead_env = "TF_THOR_V25_OPT_STOP_LOOKAHEAD";
pub const v25_json_moe_tau_env = "TF_THOR_V25_JSON_MOE_TAU";

pub const moe_expert_ms_per_uniq: f64 = 0.2582;

pub fn parseBool(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}
fn parseF64(raw: ?[]const u8, default: f64, lo: f64, hi: f64) f64 {
    const s = raw orelse return default;
    const v = std.fmt.parseFloat(f64, std.mem.trim(u8, s, " \t\r\n")) catch return default;
    return @max(lo, @min(hi, v));
}
fn parseU8(raw: ?[]const u8, default: u8, lo: u8, hi: u8) u8 {
    const s = raw orelse return default;
    const v = std.fmt.parseInt(u8, std.mem.trim(u8, s, " \t\r\n"), 10) catch return default;
    return @max(lo, @min(hi, v));
}
fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

pub fn poolFixEnabledFor(raw: ?[]const u8) bool { return parseBool(raw); }
pub fn poolFixEnabled() bool { return poolFixEnabledFor(envSlice(v25_pool_fix_env)); }
pub fn treeOptStopEnabledFor(raw: ?[]const u8) bool { return parseBool(raw); }
pub fn treeOptStopEnabled() bool { return treeOptStopEnabledFor(envSlice(v25_tree_opt_stop_env)); }
pub fn jsonValueTreeEnabledFor(raw: ?[]const u8) bool { return parseBool(raw); }
pub fn jsonValueTreeEnabled() bool { return jsonValueTreeEnabledFor(envSlice(v25_json_value_tree_env)); }
pub fn optStopLookaheadEnabledFor(raw: ?[]const u8) bool { return parseBool(raw); }
pub fn optStopLookaheadEnabled() bool { return optStopLookaheadEnabledFor(envSlice(v25_opt_stop_lookahead_env)); }
pub fn treeTauFor(raw: ?[]const u8) f64 { return parseF64(raw, 0.75, 0.10, 5.0); }
pub fn treeTau() f64 { return treeTauFor(envSlice(v25_tree_tau_env)); }
pub fn treeMaxMFor(raw: ?[]const u8) u8 { return parseU8(raw, 16, 4, 16); }
pub fn treeMaxM() u8 { return treeMaxMFor(envSlice(v25_tree_max_m_env)); }
pub fn jsonMoeTauFor(raw: ?[]const u8) f64 { return parseF64(raw, 0.50, 0.10, 5.0); }
pub fn jsonMoeTau() f64 { return jsonMoeTauFor(envSlice(v25_json_moe_tau_env)); }

// ---- P0: 4-Specialist Pool Domain Resolution & JSON-Aware Prompt Routing -----------------------

pub const PoolDomain = enum(u8) {
    deep = 0,
    think = 1,
    webpy = 2,
    go = 3,

    pub fn dirName(d: PoolDomain) []const u8 {
        return switch (d) {
            .deep => "aldrise_q4_dspark24_v20_deep_98k_q3",
            .think => "aldrise_q4_dspark24_v20_think_98k_q3",
            .webpy => "aldrise_q4_dspark24_v20_webpy_98k_q3",
            .go => "aldrise_q4_dspark24_v20_go_98k_q3",
        };
    }

    pub fn parseForce(raw: ?[]const u8) ?PoolDomain {
        const s = raw orelse return null;
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(t, "deep") or std.ascii.eqlIgnoreCase(t, "cpp")) return .deep;
        if (std.ascii.eqlIgnoreCase(t, "think") or std.ascii.eqlIgnoreCase(t, "prose")) return .think;
        if (std.ascii.eqlIgnoreCase(t, "webpy") or std.ascii.eqlIgnoreCase(t, "py") or std.ascii.eqlIgnoreCase(t, "web")) return .webpy;
        if (std.ascii.eqlIgnoreCase(t, "go")) return .go;
        return null;
    }
};

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > hay.len) return false;
    for (0..hay.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Detect which specialist domain a checkpoint directory holds via `config.json` `v20_domain`
/// (with basename fallback when `v20_domain` is absent).
pub fn detectPrimaryDomain(cfg_domain: ?PoolDomain, dir: []const u8) PoolDomain {
    if (cfg_domain) |d| return d;
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/\\"));
    if (containsIgnoreCase(base, "think")) return .think;
    if (containsIgnoreCase(base, "webpy")) return .webpy;
    if (containsIgnoreCase(base, "_go_") or std.ascii.endsWithIgnoreCase(base, "_go")) return .go;
    return .deep;
}

pub const PoolPlan = struct { primary: PoolDomain, extras: [3]PoolDomain };

/// Return the exact other 3 specialist domains so all 4 specialists always load regardless of `--drafter`.
pub fn planExtraDomains(primary: PoolDomain) PoolPlan {
    const all = [_]PoolDomain{ .deep, .think, .webpy, .go };
    var extras: [3]PoolDomain = undefined;
    var j: usize = 0;
    for (all) |dom| {
        if (dom == primary) continue;
        extras[j] = dom;
        j += 1;
    }
    return .{ .primary = primary, .extras = extras };
}

pub const SlotMap = struct {
    domain_to_slot: [4]u8 = .{ 0, 0, 0, 0 },
    slot_to_domain: [4]PoolDomain = .{ .deep, .think, .webpy, .go },

    pub fn initLegacy() SlotMap {
        return .{ .domain_to_slot = .{ 0, 1, 2, 3 }, .slot_to_domain = .{ .deep, .think, .webpy, .go } };
    }
    pub fn initPrimary(primary: PoolDomain) SlotMap {
        return .{ .domain_to_slot = .{ 0, 0, 0, 0 }, .slot_to_domain = .{ primary, primary, primary, primary } };
    }
    pub fn registerExtra(m: *SlotMap, extra_idx: usize, dom: PoolDomain) void {
        const slot: u8 = @intCast(extra_idx + 1);
        m.domain_to_slot[@intFromEnum(dom)] = slot;
        m.slot_to_domain[slot] = dom;
    }
    pub fn slotFor(m: *const SlotMap, dom: PoolDomain, extra_loaded: [3]bool) u8 {
        const slot = m.domain_to_slot[@intFromEnum(dom)];
        return if (slot >= 1 and slot <= 3 and extra_loaded[slot - 1]) slot else 0;
    }
    pub fn domainOfSlot(m: *const SlotMap, slot: u8) PoolDomain {
        return if (slot < 4) m.slot_to_domain[slot] else m.slot_to_domain[0];
    }
};

// Verified Qwen4 JSON keyword & structural token IDs (sorted).
const k_json_ids = [_]u32{
    763,   1288,  2129,  2164,  2857,  3147,  4566,  4754,  4853,  5202,  8050,
    8368,  10485, 12179, 13587, 16838, 21624, 24634, 35607, 49471, 64331,
};
// JSON words previously placed in `k_web_ids` (mis-routing JSON prompts to `.webpy`).
const k_json_web_overlap_ids = [_]u32{ 2164, 2857, 4566, 5202 };
fn hasSortedId(ids: []const u32, id: u32) bool {
    var lo: usize = 0;
    var hi: usize = ids.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (ids[mid] == id) return true;
        if (ids[mid] < id) lo = mid + 1 else hi = mid;
    }
    return false;
}

/// V25 P0 prompt domain classifier: routes JSON / schema prompts reliably to `.deep`
/// while keeping C++/Python/Web/Prose routing intact.
pub fn classifyPromptIdsV25(ids: []const u32, cpp_ids: []const u32, py_ids: []const u32, web_ids: []const u32, prose_ids: []const u32) PoolDomain {
    var sc = [_]u32{ 0, 0, 0, 0 }; // cpp, py, non-json web, prose
    var json_sc: u32 = 0;
    for (ids[0..@min(ids.len, @as(usize, 4096))]) |id| {
        if (hasSortedId(cpp_ids, id)) sc[0] += 1;
        if (hasSortedId(py_ids, id)) sc[1] += 1;
        if (hasSortedId(web_ids, id) and !hasSortedId(&k_json_web_overlap_ids, id)) sc[2] += 1;
        if (hasSortedId(prose_ids, id)) sc[3] += 1;
        if (hasSortedId(&k_json_ids, id)) json_sc += 1;
    }
    const webpy_sc = sc[1] + sc[2];
    if (json_sc >= 2 and json_sc >= webpy_sc) return .deep;
    if (json_sc >= 1 and webpy_sc == 0 and sc[3] <= json_sc) return .deep;
    if (sc[0] == 0 and webpy_sc == 0) return .think;
    if (sc[3] >= sc[0] and sc[3] >= webpy_sc) return .think;
    if (webpy_sc > sc[0]) return .webpy;
    return .deep;
}

// ---- MoE Coupon-Collector Latency Model + P2a Lookahead Opt-Stop -------------------------------

pub fn moeExpectedUniqueExperts(m: u32) f64 {
    if (m == 0) return 0.0;
    return 128.0 * (1.0 - std.math.pow(f64, 1.0 - 8.0 / 128.0, @as(f64, @floatFromInt(m))));
}

pub fn calibrateConfProb(p_raw: f32, temp: f32) f64 {
    const t_eff: f64 = if (temp > 0.0) @floatCast(temp) else 0.15;
    var eff_scale: f64 = 0.96;
    var eff_gamma: f64 = 0.75;
    if (t_eff > 0.35 and t_eff <= 0.70) {
        const u = (t_eff - 0.35) / 0.35;
        eff_scale = 0.96 - 0.04 * u;
        eff_gamma = 0.75 + 0.18 * u;
    } else if (t_eff > 0.70) {
        const u = @min(1.0, (t_eff - 0.70) / 0.35);
        eff_scale = 0.92 - 0.03 * u;
        eff_gamma = 0.93 + 0.10 * u;
    }
    const p = @min(1.0, @max(1e-4, @as(f64, p_raw)));
    return @min(1.0, eff_scale * std.math.pow(f64, p, eff_gamma));
}
fn stepProb(p_raw: f32, temp: f32, mode: u8) f64 {
    return if (mode == 2) @min(1.0, @max(1e-4, @as(f64, p_raw))) else calibrateConfProb(p_raw, temp);
}

/// P2a (`TF_THOR_V25_OPT_STOP_LOOKAHEAD=1`): Lookahead-aware MoE Coupon-Collector stopping.
/// Bridges across a single uncertain value token when followed by deterministic schema tokens (`p >= 0.85`).
pub fn selectMoeOptStopLookahead(
    conf_probs: []const f32,
    limit_depth: u32,
    t_m1_verify: f64,
    draft_ms: f64,
    temp: f32,
    mode: u8,
    base_tau: f64,
    in_json_mode: bool,
    json_tau: f64,
    surv_out: []f64,
) u32 {
    const n_eff: usize = @min(conf_probs.len, @as(usize, limit_depth));
    if (n_eff == 0) {
        @memset(surv_out, 0.0);
        return 1;
    }
    const t_moe_1 = moe_expert_ms_per_uniq * moeExpectedUniqueExperts(1);
    const t_fixed = @max(6.0, t_m1_verify + @max(0.0, draft_ms) - t_moe_1);
    const max_m: u32 = @intCast(n_eff + 1);
    const tau_eff = @max(0.1, @min(5.0, if (in_json_mode) json_tau else base_tau));

    var chosen_m: u32 = 1;
    var surv: f64 = 1.0;
    var expected: f64 = 1.0;
    var t_prev: f64 = t_fixed + t_moe_1;

    var k: u32 = 2;
    while (k <= max_m) : (k += 1) {
        surv *= stepProb(conf_probs[k - 2], temp, mode);
        const t_cur = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(k);
        const dt = t_cur - t_prev;
        if (k >= 3 and surv < tau_eff * (dt / t_prev) * expected) {
            var bridge = false;
            var la_surv = surv;
            var la_gain = surv;
            var h: u32 = 1;
            while (h <= 4 and k + h <= max_m) : (h += 1) {
                const p_next_raw = conf_probs[(k - 2) + h];
                if (p_next_raw < 0.85) break;
                la_surv *= stepProb(p_next_raw, temp, mode);
                la_gain += la_surv;
                const dt_la = (t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(k + h)) - t_prev;
                if (la_gain >= tau_eff * (dt_la / t_prev) * expected) {
                    bridge = true;
                    break;
                }
            }
            if (!bridge) break;
        }
        expected += surv;
        t_prev = t_cur;
        chosen_m = k;
    }

    const keep_d: usize = @min(n_eff, @as(usize, chosen_m -| 1));
    const out_lim = @min(surv_out.len, n_eff);
    for (0..out_lim) |j| surv_out[j] = if (j < keep_d) 1.0 else 0.0;
    for (out_lim..surv_out.len) |j| surv_out[j] = 0.0;
    return chosen_m;
}

// ---- P1b: Linear Draft-Chain JSON-SAM Schema Grafting ------------------------------------------

pub const LinearGraftResult = struct { depth: usize, boosted: usize = 0, spliced: usize = 0 };

/// Splice/boost deterministic JSON-SAM schema continuations onto a linear DSpark-24 draft chain.
pub fn graftLinearDraftChain(
    pending: u32,
    held_toks: []u32,
    held_conf: []f32,
    depth_in: usize,
    max_depth: usize,
    leaf_ctx: anytype,
    comptime leaf_graft_fn: anytype,
) LinearGraftResult {
    const cap = @min(max_depth, @min(held_toks.len, held_conf.len));
    var depth = @min(depth_in, cap);
    if (cap == 0) return .{ .depth = depth };

    var res: LinearGraftResult = .{ .depth = depth };
    var path_buf: [25]u32 = undefined;
    var g_buf: [16]u32 = undefined;
    const graft_conf: f32 = 0.94;
    const override_thresh: f32 = 0.78;

    const scan_lim = @min(depth, @as(usize, 10));
    var k: usize = 0;
    while (k <= scan_lim) : (k += 1) {
        if (k > 0 and k < depth and held_conf[k - 1] >= 0.75) continue;
        path_buf[0] = pending;
        if (k > 0) @memcpy(path_buf[1..][0..k], held_toks[0..k]);
        const g = leaf_graft_fn(leaf_ctx, path_buf[0 .. k + 1], &g_buf);
        if (g.len < 2) continue;

        var m: usize = 0;
        while (m < g.len and k + m < cap) : (m += 1) {
            const pos = k + m;
            if (pos < depth and held_toks[pos] == g[m]) {
                if (held_conf[pos] < graft_conf) {
                    held_conf[pos] = graft_conf;
                    res.boosted += 1;
                }
            } else if (pos >= depth or held_conf[pos] < override_thresh) {
                held_toks[pos] = g[m];
                held_conf[pos] = graft_conf;
                res.spliced += 1;
                if (pos + 1 > depth) depth = pos + 1;
                if (m + 1 == g.len and pos + 1 < depth) depth = pos + 1;
            } else break;
        }
        if (res.spliced > 0) break;
    }
    res.depth = depth;
    return res;
}

// ---- P2b + P2c: Entropy-Budgeted Compact Value-Branch Tree + Per-Leaf Schema Grafting ----------

pub const TreeBuildOpts = struct {
    opt_stop: bool = true,
    json_value_tree: bool = true,
    in_json_mode: bool = false,
    max_m: u8 = 16,
    tau: f64 = 0.75,
    t_m1_verify: f64 = 13.8,
    draft_ms: f64 = 2.4,
};
fn findChild(t: anytype, par: u8, tok: u32) ?u8 {
    const p_i8: i8 = @intCast(par);
    for (1..t.nodes) |ni| if (t.parents[ni] == p_i8 and t.tokens[ni] == tok) return @intCast(ni);
    return null;
}
fn appendNode(t: anytype, par: u8, tok: u32, prob: f32) u8 {
    const idx = t.nodes;
    t.tokens[idx] = tok;
    t.parents[idx] = @intCast(par);
    t.depths[idx] = t.depths[par] + 1;
    t.tree_mask[idx] = t.tree_mask[par] | (@as(u16, 1) << @intCast(idx));
    t.probs[idx] = prob;
    t.nodes += 1;
    return idx;
}
fn collectPath(t: anytype, node: u8, out: *[16]u32) usize {
    var rev: [16]u32 = undefined;
    var n: usize = 0;
    var cur: i8 = @intCast(node);
    while (cur >= 0 and n < 16) {
        const u: usize = @intCast(cur);
        rev[n] = t.tokens[u];
        n += 1;
        cur = t.parents[u];
    }
    for (0..n) |i| out[i] = rev[n - 1 - i];
    return n;
}
fn attachLeafGraft(t: anytype, idx: u8, lg_toks: *[16][8]u32, lg_len: *[16]u8, lg_off: *[16]u8, lg_cur_par: *[16]u8, lg_p_step: *[16]f32, leaf_ctx: anytype, comptime leaf_graft_fn: anytype) void {
    var pbuf: [16]u32 = undefined;
    const plen = collectPath(t, idx, &pbuf);
    var gbuf: [16]u32 = undefined;
    const g = leaf_graft_fn(leaf_ctx, pbuf[0..plen], &gbuf);
    if (g.len == 0) return;
    const take = @min(g.len, 8);
    @memcpy(lg_toks[idx][0..take], g[0..take]);
    lg_len[idx] = @intCast(take);
    lg_off[idx] = 0;
    lg_cur_par[idx] = idx;
    lg_p_step[idx] = 0.92;
}

/// Build an entropy-budgeted compact tree (`2 <= M <= max_m <= 16`) using MoE Coupon-Collector
/// marginal throughput stopping per node and per-leaf JSON-SAM schema-continuation grafting.
pub fn buildAdaptiveTree(
    comptime TreeType: type,
    anchor_tok: u32,
    top_ids: []const [16]u32,
    top_probs: []const [16]f32,
    max_steps: usize,
    root_graft: []const u32,
    opts: TreeBuildOpts,
    leaf_ctx: anytype,
    comptime leaf_graft_fn: anytype,
) TreeType {
    var t: TreeType = .{};
    t.nodes = 1;
    t.tokens[0] = anchor_tok;
    t.parents[0] = -1;
    t.depths[0] = 0;
    t.tree_mask[0] = 1;
    t.probs[0] = 1.0;

    const max_nodes: u8 = @max(@as(u8, 2), @min(@as(u8, 16), opts.max_m));
    const steps = @min(@min(max_steps, @min(top_ids.len, top_probs.len)), 15);
    const t_moe_1 = moe_expert_ms_per_uniq * moeExpectedUniqueExperts(1);
    const t_fixed = @max(6.0, opts.t_m1_verify + @max(0.0, opts.draft_ms) - t_moe_1);
    const tau_eff = @max(0.10, @min(5.0, opts.tau));

    var spine_nodes: [16]u8 = @splat(0);
    var spine_placed: usize = 0;

    var lg_toks: [16][8]u32 = undefined;
    var lg_len: [16]u8 = @splat(0);
    var lg_off: [16]u8 = @splat(0);
    var lg_cur_par: [16]u8 = @splat(0);
    var lg_p_step: [16]f32 = @splat(0.92);
    if (root_graft.len > 0) {
        const take = @min(root_graft.len, 8);
        @memcpy(lg_toks[0][0..take], root_graft[0..take]);
        lg_len[0] = @intCast(take);
        lg_cur_par[0] = 0;
        lg_p_step[0] = if (opts.in_json_mode) 0.92 else 0.45;
    }

    var expected_tpr: f64 = 1.0;
    var t_prev: f64 = t_fixed + t_moe_1;
    const CandKind = enum(u8) { none = 0, spine = 1, leaf_graft = 2, sibling = 3 };

    while (t.nodes < max_nodes) {
        for (0..t.nodes) |qi| {
            while (lg_off[qi] < lg_len[qi]) {
                if (findChild(&t, lg_cur_par[qi], lg_toks[qi][lg_off[qi]])) |child| {
                    lg_cur_par[qi] = child;
                    lg_off[qi] += 1;
                } else break;
            }
        }

        var best_kind: CandKind = .none;
        var best_score: f32 = -1.0;
        var best_rank_key: f32 = -1.0;
        var best_par: u8 = 0;
        var best_tok: u32 = 0;
        var best_q_idx: usize = 0;
        var best_blk_nodes: u32 = 1;
        var best_blk_gain: f64 = 0.0;

        // 1. Primary spine node.
        if (spine_placed < steps) {
            const par: u8 = if (spine_placed == 0) 0 else spine_nodes[spine_placed - 1];
            const tok = top_ids[spine_placed][0];
            if (findChild(&t, par, tok)) |existing| {
                spine_nodes[spine_placed] = existing;
                spine_placed += 1;
                continue;
            }
            const sc = t.probs[par] * top_probs[spine_placed][0];
            var blk_n: u32 = 1;
            var blk_g: f64 = sc;
            var la_p: f64 = sc;
            var h: usize = 1;
            while (h <= 4 and spine_placed + h < steps and t.nodes + blk_n < max_nodes) : (h += 1) {
                const pn = top_probs[spine_placed + h][0];
                if (pn < 0.85) break;
                la_p *= pn;
                blk_g += la_p;
                blk_n += 1;
            }
            best_kind = .spine;
            best_score = sc;
            best_rank_key = sc;
            best_par = par;
            best_tok = tok;
            best_blk_nodes = blk_n;
            best_blk_gain = blk_g;
        }

        // 2. Deterministic schema-continuation queues attached to root or placed value leaves.
        for (0..t.nodes) |qi| {
            if (lg_off[qi] >= lg_len[qi]) continue;
            const par = lg_cur_par[qi];
            const tok = lg_toks[qi][lg_off[qi]];
            if (findChild(&t, par, tok) != null) continue;
            const step_p = lg_p_step[qi];
            const sc = t.probs[par] * step_p;
            const rem: u32 = @min(@as(u32, lg_len[qi] - lg_off[qi]), @as(u32, max_nodes - t.nodes));
            var blk_g: f64 = 0.0;
            var cur_p: f64 = sc;
            for (0..rem) |_| {
                blk_g += cur_p;
                cur_p *= step_p;
            }
            const rank_key = sc * (if (opts.in_json_mode) @as(f32, 1.05) else @as(f32, 1.0));
            if (rank_key > best_rank_key) {
                best_kind = .leaf_graft;
                best_score = sc;
                best_rank_key = rank_key;
                best_par = par;
                best_tok = tok;
                best_q_idx = qi;
                best_blk_nodes = @max(@as(u32, 1), rem);
                best_blk_gain = blk_g;
            }
        }

        // 3. High-entropy value siblings (top-2..5 when p_top1 < 0.70 in JSON value-tree mode).
        const sib_steps = @min(spine_placed + 1, steps);
        const val_mode = opts.json_value_tree and opts.in_json_mode;
        for (0..sib_steps) |s| {
            const par: u8 = if (s == 0) 0 else spine_nodes[s - 1];
            const par_p = t.probs[par];
            const high_ent = top_probs[s][0] < 0.70;
            if (opts.opt_stop and top_probs[s][0] >= 0.85) continue;
            const max_rank: usize = if (val_mode and high_ent) 5 else 4;
            for (1..max_rank) |rank| {
                const p_r = top_probs[s][rank];
                if (p_r < 0.04) continue;
                const tok = top_ids[s][rank];
                const sc = par_p * p_r;
                if (sc <= 0.02 or findChild(&t, par, tok) != null) continue;

                var blk_n: u32 = 1;
                var blk_g: f64 = sc;
                var rank_key: f32 = sc;
                if (val_mode and high_ent and t.depths[par] <= 5 and t.nodes + 2 <= max_nodes) {
                    var pbuf: [16]u32 = undefined;
                    const plen = collectPath(&t, par, &pbuf);
                    if (plen < 16) {
                        pbuf[plen] = tok;
                        var gbuf: [16]u32 = undefined;
                        const g = leaf_graft_fn(leaf_ctx, pbuf[0 .. plen + 1], &gbuf);
                        if (g.len > 0) {
                            const take_g: u32 = @min(@as(u32, @intCast(g.len)), @min(@as(u32, 4), @as(u32, max_nodes - t.nodes - 1)));
                            var gp: f64 = sc;
                            for (0..take_g) |_| {
                                gp *= 0.92;
                                blk_g += gp;
                                blk_n += 1;
                            }
                            rank_key = @floatCast(blk_g / @as(f64, @floatFromInt(blk_n)) * 1.15);
                        }
                    }
                }
                if (rank_key > best_rank_key) {
                    best_kind = .sibling;
                    best_score = sc;
                    best_rank_key = rank_key;
                    best_par = par;
                    best_tok = tok;
                    best_blk_nodes = blk_n;
                    best_blk_gain = blk_g;
                }
            }
        }

        if (best_kind == .none) break;

        if (opts.opt_stop and t.nodes >= 2) {
            const next_m: u32 = @as(u32, t.nodes) + 1;
            const t_next = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(next_m);
            const thresh_1 = tau_eff * ((t_next - t_prev) / t_prev) * expected_tpr;
            var ok = @as(f64, best_score) >= thresh_1;
            if (!ok and best_blk_nodes > 1 and @as(u32, t.nodes) + best_blk_nodes <= max_nodes) {
                const t_blk = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(@as(u32, t.nodes) + best_blk_nodes);
                ok = best_blk_gain >= tau_eff * ((t_blk - t_prev) / t_prev) * expected_tpr;
            }
            if (!ok) break;
        }

        const idx = appendNode(&t, best_par, best_tok, best_score);
        expected_tpr += @as(f64, best_score);
        t_prev = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(t.nodes);

        switch (best_kind) {
            .spine => {
                spine_nodes[spine_placed] = idx;
                spine_placed += 1;
                if (val_mode and spine_placed <= 5) {
                    attachLeafGraft(&t, idx, &lg_toks, &lg_len, &lg_off, &lg_cur_par, &lg_p_step, leaf_ctx, leaf_graft_fn);
                }
            },
            .leaf_graft => {
                lg_cur_par[best_q_idx] = idx;
                lg_off[best_q_idx] += 1;
            },
            .sibling => {
                if (val_mode and t.depths[idx] <= 6) {
                    attachLeafGraft(&t, idx, &lg_toks, &lg_len, &lg_off, &lg_cur_par, &lg_p_step, leaf_ctx, leaf_graft_fn);
                }
            },
            .none => {},
        }
    }
    return t;
}

test {
    _ = @import("cuda_v25_tree_opt_test.zig");
}
