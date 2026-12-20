//! V25 Track B (P0 + P1b + P2 — Iteration 2): 4-Specialist Pool Fix, Strictly JSON-Scoped
//! Lookahead / Smooth MoE Opt-Stop, Structural-Only Linear Tail Grafting, and EV-Gated
//! Structural-Graft Value-Branch Tree.
//!
//! Pure-Zig, zero CUDA driver dependencies (hermetically host-testable).
//! Every behavior is strictly opt-in behind default-OFF `TF_THOR_V25_*` env flags
//! -> 100% bit-exact parity (`+0.000000` ΔNLL) when flags are unset/0 and ZERO non-JSON bleed.
const std = @import("std");

pub const v25_pool_fix_env = "TF_THOR_V25_POOL_FIX";
pub const v25_tree_opt_stop_env = "TF_THOR_V25_TREE_OPT_STOP";
pub const v25_tree_tau_env = "TF_THOR_V25_TREE_TAU";
pub const v25_tree_max_m_env = "TF_THOR_V25_TREE_MAX_M";
pub const v25_tree_min_ev_env = "TF_THOR_V25_TREE_MIN_EV";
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
pub fn treeMinEvFor(raw: ?[]const u8) f64 { return parseF64(raw, 0.40, 0.15, 2.0); }
pub fn treeMinEv() f64 { return treeMinEvFor(envSlice(v25_tree_min_ev_env)); }
pub fn jsonMoeTauFor(raw: ?[]const u8) f64 { return parseF64(raw, 0.50, 0.0, 5.0); }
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

pub fn detectPrimaryDomain(cfg_domain: ?PoolDomain, dir: []const u8) PoolDomain {
    if (cfg_domain) |d| return d;
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/\\"));
    if (containsIgnoreCase(base, "think")) return .think;
    if (containsIgnoreCase(base, "webpy")) return .webpy;
    if (containsIgnoreCase(base, "_go_") or std.ascii.endsWithIgnoreCase(base, "_go")) return .go;
    return .deep;
}

pub const PoolPlan = struct { primary: PoolDomain, extras: [3]PoolDomain };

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

    pub fn initLegacy() SlotMap { return .{ .domain_to_slot = .{ 0, 1, 2, 3 }, .slot_to_domain = .{ .deep, .think, .webpy, .go } }; }
    pub fn initPrimary(primary: PoolDomain) SlotMap { return .{ .domain_to_slot = .{ 0, 0, 0, 0 }, .slot_to_domain = .{ primary, primary, primary, primary } }; }
    pub fn registerExtra(m: *SlotMap, extra_idx: usize, dom: PoolDomain) void {
        const slot: u8 = @intCast(extra_idx + 1);
        m.domain_to_slot[@intFromEnum(dom)] = slot;
        m.slot_to_domain[slot] = dom;
    }
    pub fn slotFor(m: *const SlotMap, dom: PoolDomain, extra_loaded: [3]bool) u8 {
        const slot = m.domain_to_slot[@intFromEnum(dom)];
        return if (slot >= 1 and slot <= 3 and extra_loaded[slot - 1]) slot else 0;
    }
    pub fn domainOfSlot(m: *const SlotMap, slot: u8) PoolDomain { return if (slot < 4) m.slot_to_domain[slot] else m.slot_to_domain[0]; }
};

const k_json_ids = [_]u32{
    763,   1288,  2129,  2164,  2857,  3147,  4566,  4754,  4853,  5202,  8050,
    8368,  10485, 12179, 13587, 16838, 21624, 24634, 35607, 49471, 64331,
};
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

pub fn classifyPromptIdsV25(ids: []const u32, cpp_ids: []const u32, py_ids: []const u32, web_ids: []const u32, prose_ids: []const u32) PoolDomain {
    var sc = [_]u32{ 0, 0, 0, 0 };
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

// ---- MoE Coupon-Collector Latency Model + Strictly JSON-Scoped P2a Opt-Stop --------------------

pub fn moeExpectedUniqueExperts(m: u32) f64 { return if (m == 0) 0.0 else 128.0 * (1.0 - std.math.pow(f64, 1.0 - 8.0 / 128.0, @as(f64, @floatFromInt(m)))); }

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
    return @min(1.0, eff_scale * std.math.pow(f64, @min(1.0, @max(1e-4, @as(f64, p_raw))), eff_gamma));
}

fn stepProb(p_raw: f32, temp: f32, mode: u8) f64 { return if (mode == 2) @min(1.0, @max(1e-4, @as(f64, p_raw))) else calibrateConfProb(p_raw, temp); }

/// Strictly JSON-scoped P2a (`TF_THOR_V25_OPT_STOP_LOOKAHEAD=1`):
/// - `!in_json_mode`: exact untouched V24 myopic MoE opt-stop (ZERO `code_edit`/prose bleed!).
/// - `in_json_mode and json_tau <= 0.0`: smooth survival probs + global argmax E[TPR]/t(M).
/// - `in_json_mode and json_tau > 0.0`: bridges across a single value dip into `p >= 0.85` keys.
pub fn selectMoeOptStopLookahead(conf_probs: []const f32, limit_depth: u32, t_m1_verify: f64, draft_ms: f64, temp: f32, mode: u8, base_tau: f64, in_json_mode: bool, json_tau: f64, surv_out: []f64) u32 {
    const n_eff: usize = @min(conf_probs.len, @as(usize, limit_depth));
    if (n_eff == 0) {
        @memset(surv_out, 0.0);
        return 1;
    }
    const t_moe_1 = moe_expert_ms_per_uniq * moeExpectedUniqueExperts(1);
    const t_fixed = @max(6.0, t_m1_verify + @max(0.0, draft_ms) - t_moe_1);
    const max_m: u32 = @intCast(n_eff + 1);

    // JSON smooth global E[TPR]/t(M) mode (`json_tau == 0.0`): matches Phase 1's 162.91 tok/s winner on JSON ONLY!
    if (in_json_mode and json_tau <= 0.0) {
        var prod: f64 = 1.0;
        var expected: f64 = 1.0;
        var best_m: u32 = 1;
        var best_tps: f64 = 1.0 / (t_fixed + t_moe_1);
        const out_lim = @min(surv_out.len, n_eff);
        for (0..n_eff) |j| {
            prod *= stepProb(conf_probs[j], temp, mode);
            if (j < out_lim) surv_out[j] = prod;
            expected += prod;
            const m_cand: u32 = @intCast(j + 2);
            const tps = expected / (t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(m_cand));
            if (tps > best_tps) {
                best_tps = tps;
                best_m = m_cand;
            }
        }
        for (out_lim..surv_out.len) |j| surv_out[j] = 0.0;
        return best_m;
    }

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
            if (!in_json_mode) break;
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

// ---- P1b: Structural-Only Linear Draft-Chain JSON-SAM Tail Grafting ----------------------------

pub const LinearGraftResult = struct { depth: usize, boosted: usize = 0, spliced: usize = 0 };

/// Post-DSpark structural-only JSON-SAM tail graft.
/// `leaf_graft_fn(leaf_ctx, tail_after_pending, &g_buf)` receives ONLY drafted tokens after `pending`
/// (empty `&.{}` for `k == 0`) so `pending` is never double-fed, and NEVER emits stale values.
pub fn graftLinearDraftChain(held_toks: []u32, held_conf: []f32, depth_in: usize, max_depth: usize, leaf_ctx: anytype, comptime leaf_graft_fn: anytype) LinearGraftResult {
    const cap = @min(max_depth, @min(held_toks.len, held_conf.len));
    var depth = @min(depth_in, cap);
    if (cap == 0) return .{ .depth = depth };

    var res: LinearGraftResult = .{ .depth = depth };
    var g_buf: [16]u32 = undefined;
    const boost_conf: f32 = 0.96;
    const splice_conf: f32 = 0.94;
    const override_thresh: f32 = 0.65;

    const scan_lim = @min(depth, @as(usize, 10));
    var k: usize = 0;
    while (k <= scan_lim) : (k += 1) {
        if (k > 0 and k < depth and held_conf[k - 1] >= 0.70) continue;
        const g = leaf_graft_fn(leaf_ctx, held_toks[0..k], &g_buf);
        if (g.len < 2) continue;

        var m: usize = 0;
        while (m < g.len and k + m < cap) : (m += 1) {
            const pos = k + m;
            if (pos < depth and held_toks[pos] == g[m]) {
                if (held_conf[pos] < boost_conf) {
                    held_conf[pos] = boost_conf;
                    res.boosted += 1;
                }
            } else if (pos >= depth or held_conf[pos] < override_thresh) {
                held_toks[pos] = g[m];
                held_conf[pos] = splice_conf;
                res.spliced += 1;
                if (pos + 1 > depth) depth = pos + 1;
            } else break;
        }
        if (res.spliced > 0) break;
    }
    res.depth = depth;
    return res;
}

// ---- P2b + P2c: EV-Gated Structural-Graft Value-Branch Tree (Strictly JSON-Scoped) -------------

pub const TreeBuildOpts = struct {
    opt_stop: bool = true,
    json_value_tree: bool = true,
    in_json_mode: bool = false,
    max_m: u8 = 16,
    soft_max_m: u8 = 12,
    expand_tpr_thresh: f64 = 5.5,
    min_ev: f64 = 0.40,
    tau: f64 = 0.75,
    t_m1_verify: f64 = 13.8,
    draft_ms: f64 = 2.4,
};

pub fn isTreeBranching(t: anytype) bool {
    if (t.nodes <= 2) return false;
    for (1..t.nodes) |ni| {
        if (t.parents[ni] != @as(i8, @intCast(ni - 1))) return true;
    }
    return false;
}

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

/// Collect drafted tokens strictly AFTER anchor node 0 (so `pending` is never double-fed!).
fn collectTailAfterAnchor(t: anytype, node: u8, out: *[16]u32) usize {
    var rev: [16]u32 = undefined;
    var n: usize = 0;
    var cur: i8 = @intCast(node);
    while (cur > 0 and n < 16) {
        const u: usize = @intCast(cur);
        rev[n] = t.tokens[u];
        n += 1;
        cur = t.parents[u];
    }
    for (0..n) |i| out[i] = rev[n - 1 - i];
    return n;
}

fn chainEv(base_p: f64, schema_len: usize, step_p: f64) f64 {
    var ev: f64 = base_p;
    var p: f64 = base_p;
    for (0..schema_len) |_| {
        p *= step_p;
        ev += p;
    }
    return ev;
}

fn appendSchemaChain(t: anytype, start_par: u8, base_p: f32, schema: []const u32, count: usize, step_p: f32) struct { end: u8, ev_added: f64 } {
    var cur = start_par;
    var cur_p: f32 = base_p;
    var added: f64 = 0.0;
    for (0..count) |i| {
        cur_p *= step_p;
        cur = appendNode(t, cur, schema[i], cur_p);
        added += @as(f64, cur_p);
    }
    return .{ .end = cur, .ev_added = added };
}

/// Build an EV-gated compact tree (`M <= 12`, expanding up to `M <= 16` ONLY when `E[TPR] >= 5.5`):
/// - In JSON value-tree mode: walks DSpark's deterministic linear prefix (`p1 >= 0.70`), stops at the
///   first high-entropy value slot `s_val`, branches siblings ONLY when structural-only JSON-SAM
///   unlocks `L_schema >= 2` with `EV >= min_ev` (attaching the structural-only schema tail to every
///   sibling leaf!), and stays tight (`M <= 4..6`, at most `top-2` if `sc >= 0.25`) at random hex (`L_schema == 0`).
pub fn buildAdaptiveTree(comptime TreeType: type, anchor_tok: u32, top_ids: []const [16]u32, top_probs: []const [16]f32, max_steps: usize, root_graft: []const u32, opts: TreeBuildOpts, leaf_ctx: anytype, comptime leaf_graft_fn: anytype) TreeType {
    var t: TreeType = .{};
    t.nodes = 1;
    t.tokens[0] = anchor_tok;
    t.parents[0] = -1;
    t.depths[0] = 0;
    t.tree_mask[0] = 1;
    t.probs[0] = 1.0;

    const max_nodes: u8 = @max(@as(u8, 2), @min(@as(u8, 16), opts.max_m));
    const soft_cap: u8 = @max(@as(u8, 2), @min(max_nodes, opts.soft_max_m));
    const steps = @min(@min(max_steps, @min(top_ids.len, top_probs.len)), 15);
    if (steps == 0) return t;

    // ---- Path A: EV-Gated Structural-Graft Value Tree (active JSON streams) ----
    if (opts.json_value_tree and opts.in_json_mode) {
        var spine_nodes: [16]u8 = @splat(0);
        var spine_placed: usize = 0;
        var expected_tpr: f64 = 1.0;

        // 1. Place deterministic linear prefix (`p1 >= 0.70`) up to `soft_cap`.
        while (spine_placed < steps and t.nodes < soft_cap) {
            const p0 = top_probs[spine_placed][0];
            if (p0 < 0.70) break;
            const par: u8 = if (spine_placed == 0) 0 else spine_nodes[spine_placed - 1];
            const sc = t.probs[par] * p0;
            spine_nodes[spine_placed] = appendNode(&t, par, top_ids[spine_placed][0], sc);
            expected_tpr += @as(f64, sc);
            spine_placed += 1;
        }
        // Pure deterministic prefix with no split point -> return linear chain (routes to fast linear verify!).
        if (spine_placed >= steps or t.nodes >= soft_cap) return t;

        // 2. High-entropy value slot `s_val`: evaluate cand_0 + EV-gated siblings with structural-only schema tails!
        const s_val = spine_placed;
        const par_val: u8 = if (s_val == 0) 0 else spine_nodes[s_val - 1];
        const path_p: f32 = t.probs[par_val];
        var prefix_buf: [16]u32 = undefined;
        const plen = collectTailAfterAnchor(&t, par_val, &prefix_buf);

        const cand0 = top_ids[s_val][0];
        const sc0 = path_p * top_probs[s_val][0];
        const idx0 = appendNode(&t, par_val, cand0, sc0);
        expected_tpr += @as(f64, sc0);

        var g0_buf: [16]u32 = undefined;
        var g0_slice: []const u32 = &.{};
        if (plen < 16) {
            prefix_buf[plen] = cand0;
            g0_slice = leaf_graft_fn(leaf_ctx, prefix_buf[0 .. plen + 1], &g0_buf);
        }

        // Balance primary schema tail length when >= 2 strong siblings also compete for `soft_cap` slots.
        const multi_sib = top_probs[s_val][1] >= 0.12 and top_probs[s_val][2] >= 0.12;
        const per_leaf_cap: usize = if (multi_sib) 4 else 6;
        var idx0_tail_end: u8 = idx0;
        var idx0_tail_used: usize = 0;
        if (g0_slice.len >= 2 and t.nodes < soft_cap) {
            const take0 = @min(g0_slice.len, @min(per_leaf_cap, @as(usize, soft_cap - t.nodes)));
            const res0 = appendSchemaChain(&t, idx0, sc0, g0_slice, take0, 0.94);
            idx0_tail_end = res0.end;
            idx0_tail_used = take0;
            expected_tpr += res0.ev_added;
        } else if (g0_slice.len == 0) {
            // No repeating schema yet (e.g. first record): follow DSpark's own high-conf spine recovery only.
            var cur = idx0;
            var s = s_val + 1;
            while (s < steps and t.nodes < soft_cap) : (s += 1) {
                const pn = top_probs[s][0];
                if (pn < 0.85) break;
                const scp = t.probs[cur] * pn;
                cur = appendNode(&t, cur, top_ids[s][0], scp);
                expected_tpr += @as(f64, scp);
            }
        }

        // 3. Evaluate top-2..5 value siblings strictly under EV gate (`L_schema >= 2` + `ev >= min_ev`).
        var any_schema_sib = g0_slice.len >= 2;
        for (1..5) |rank| {
            const p_r = top_probs[s_val][rank];
            if (p_r < 0.05) continue;
            const tok_r = top_ids[s_val][rank];
            if (findChild(&t, par_val, tok_r) != null) continue;
            const sc_r = path_p * p_r;

            var gr_buf: [16]u32 = undefined;
            var gr: []const u32 = &.{};
            if (plen < 16) {
                prefix_buf[plen] = tok_r;
                gr = leaf_graft_fn(leaf_ctx, prefix_buf[0 .. plen + 1], &gr_buf);
            }

            if (gr.len >= 2) {
                any_schema_sib = true;
                const probe_g = @min(gr.len, per_leaf_cap);
                const ev_probe = chainEv(@as(f64, sc_r), probe_g, 0.94);
                const cap_now: u8 = if (expected_tpr >= opts.expand_tpr_thresh or expected_tpr + ev_probe >= opts.expand_tpr_thresh)
                    max_nodes
                else
                    soft_cap;
                if (t.nodes + 3 > cap_now) continue;
                const take_g = @min(gr.len, @min(per_leaf_cap, @as(usize, cap_now - t.nodes - 1)));
                const ev_exact = chainEv(@as(f64, sc_r), take_g, 0.94);
                if (ev_exact < opts.min_ev) continue;
                const sib_idx = appendNode(&t, par_val, tok_r, sc_r);
                expected_tpr += @as(f64, sc_r);
                const res_r = appendSchemaChain(&t, sib_idx, sc_r, gr, take_g, 0.94);
                expected_tpr += res_r.ev_added;
            } else if (!any_schema_sib) {
                // `L_schema < 2` (random hex or 1st digit): at most 1 single `top-2` node if `sc_r >= 0.25`, then STOP!
                if (rank == 1 and sc_r >= 0.25 and t.nodes < soft_cap) {
                    const sib_idx = appendNode(&t, par_val, tok_r, sc_r);
                    expected_tpr += @as(f64, sc_r);
                    if (gr.len == 1 and @as(f64, sc_r) * 1.94 >= opts.min_ev and t.nodes < soft_cap) {
                        _ = appendNode(&t, sib_idx, gr[0], sc_r * 0.94);
                        expected_tpr += @as(f64, sc_r) * 0.94;
                    }
                }
                break;
            }
        }

        // Top up `cand0` with any remaining structural schema tokens if slots remain under `soft_cap`.
        if (idx0_tail_used > 0 and idx0_tail_used < g0_slice.len and t.nodes < soft_cap) {
            const extra = @min(g0_slice.len - idx0_tail_used, @as(usize, soft_cap - t.nodes));
            const res_ex = appendSchemaChain(&t, idx0_tail_end, t.probs[idx0_tail_end], g0_slice[idx0_tail_used..], extra, 0.94);
            expected_tpr += res_ex.ev_added;
        }
        return t;
    }

    // ---- Path B: Compact MoE-Budgeted Generic Tree (explicit `TF_THOR_V25_TREE_OPT_STOP=1`) ----
    const t_moe_1 = moe_expert_ms_per_uniq * moeExpectedUniqueExperts(1);
    const t_fixed = @max(6.0, opts.t_m1_verify + @max(0.0, opts.draft_ms) - t_moe_1);
    const tau_eff = @max(0.10, @min(5.0, opts.tau));

    var spine_nodes: [16]u8 = @splat(0);
    var spine_placed: usize = 0;
    var g_off: usize = 0;
    var g_cur_par: u8 = 0;
    var expected_tpr: f64 = 1.0;
    var t_prev: f64 = t_fixed + t_moe_1;
    const CandKind = enum(u8) { none = 0, spine = 1, graft = 2, sibling = 3 };

    while (t.nodes < max_nodes) {
        while (g_off < root_graft.len) {
            if (findChild(&t, g_cur_par, root_graft[g_off])) |ch| { g_cur_par = ch; g_off += 1; } else break;
        }
        var kind: CandKind = .none;
        var best_sc: f32 = -1.0;
        var best_par: u8 = 0;
        var best_tok: u32 = 0;
        if (spine_placed < steps) {
            const par: u8 = if (spine_placed == 0) 0 else spine_nodes[spine_placed - 1];
            const tok = top_ids[spine_placed][0];
            if (findChild(&t, par, tok)) |ex| { spine_nodes[spine_placed] = ex; spine_placed += 1; continue; }
            kind = .spine; best_sc = t.probs[par] * top_probs[spine_placed][0]; best_par = par; best_tok = tok;
        }
        if (g_off < root_graft.len and findChild(&t, g_cur_par, root_graft[g_off]) == null) {
            const sc = t.probs[g_cur_par] * 0.45;
            if (sc > best_sc) { kind = .graft; best_sc = sc; best_par = g_cur_par; best_tok = root_graft[g_off]; }
        }
        for (0..@min(spine_placed + 1, steps)) |s| {
            if (opts.opt_stop and top_probs[s][0] >= 0.85) continue;
            const par: u8 = if (s == 0) 0 else spine_nodes[s - 1];
            for (1..4) |r| {
                const sc = t.probs[par] * top_probs[s][r];
                if (sc <= 0.04 or sc <= best_sc or findChild(&t, par, top_ids[s][r]) != null) continue;
                kind = .sibling; best_sc = sc; best_par = par; best_tok = top_ids[s][r];
            }
        }
        if (kind == .none) break;
        if (opts.opt_stop and t.nodes >= 2) {
            const t_next = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(@as(u32, t.nodes) + 1);
            if (@as(f64, best_sc) < tau_eff * ((t_next - t_prev) / t_prev) * expected_tpr) break;
        }
        const idx = appendNode(&t, best_par, best_tok, best_sc);
        expected_tpr += @as(f64, best_sc);
        t_prev = t_fixed + moe_expert_ms_per_uniq * moeExpectedUniqueExperts(t.nodes);
        if (kind == .spine) { spine_nodes[spine_placed] = idx; spine_placed += 1; } else if (kind == .graft) { g_cur_par = idx; g_off += 1; }
    }
    return t;
}

test {
    _ = @import("cuda_v25_tree_opt_test.zig");
}
