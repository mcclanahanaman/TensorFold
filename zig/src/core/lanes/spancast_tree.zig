//! V27 Track B: Lossless 20->10 Spancast Branching Tree Geometry, Env Controls, & MoE EV/ms Budgeter.
//!
//! Credit: ALDRISE (@robertjala, Apache-2.0): `Q4_W82_FUSED_SHORTLIST`, `w15_pctree.cuh`, `20->10` depth-10 tree.
//! Mathematical guarantee: Heavy-Child-Last DFS requires at most 3 SMEM checkpoint slots for EVERY tree of
//! size M <= 30 (since f(k) = 1 + 2*f(k-1) gives f(0)=1, f(1)=3, f(2)=7, f(3)=15, f(4)=31 > 24).
//! All V27 levers default strictly OFF (=0) to preserve 100% Step-0 bit-exact invariance vs V26 `9080e2e`.
const std = @import("std");
const allocate = @import("allocate.zig");
pub const Cost = allocate.Cost;

pub const v27_lossless_env = "TF_THOR_V27_LOSSLESS";
pub const v27_fused_shortlist_env = "TF_THOR_V27_FUSED_SHORTLIST";
pub const v27_spancast_tree_env = "TF_THOR_V27_SPANCAST_TREE";
pub const v27_spancast_m_env = "TF_THOR_V27_SPANCAST_M";
pub const v27_spancast_depth_env = "TF_THOR_V27_SPANCAST_DEPTH";
pub const v27_spancast_tau_env = "TF_THOR_V27_SPANCAST_TAU";
pub const v27_spancast_min_gain_env = "TF_THOR_V27_SPANCAST_MIN_BRANCH_GAIN";

pub const default_spancast_m: u32 = 20;
pub const default_spancast_depth: u32 = 10;
pub const max_nodes: usize = 24;
pub const max_depth: usize = 15;
pub const max_path: usize = 16;
pub const max_dfs_slots: usize = 3;

pub fn parseBoolEnv(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn parseFlagWithMaster(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific != null) return parseBoolEnv(specific);
    return parseBoolEnv(master);
}

pub fn v27FusedShortlistEnabledFor(raw: ?[]const u8) bool {
    return parseBoolEnv(raw);
}

pub fn v27FusedShortlistEnabledForEnv(specific: ?[]const u8, master: ?[]const u8) bool {
    return parseFlagWithMaster(specific, master);
}

pub fn v27FusedShortlistEnabled() bool {
    const raw = if (std.c.getenv(v27_fused_shortlist_env)) |v| std.mem.span(v) else null;
    const master = if (std.c.getenv(v27_lossless_env)) |v| std.mem.span(v) else null;
    return v27FusedShortlistEnabledForEnv(raw, master);
}

pub fn v27SpancastTreeEnabledFor(raw: ?[]const u8) bool {
    return parseBoolEnv(raw);
}

pub fn v27SpancastTreeEnabled() bool {
    const raw = if (std.c.getenv(v27_spancast_tree_env)) |v| std.mem.span(v) else null;
    return v27SpancastTreeEnabledFor(raw);
}

pub fn v27SpancastMaxNodesFor(raw: ?[]const u8) u32 {
    const s = raw orelse return default_spancast_m;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return default_spancast_m;
    const v = std.fmt.parseInt(u32, t, 10) catch return default_spancast_m;
    return @max(@as(u32, 2), @min(@as(u32, max_nodes), v));
}

pub fn v27SpancastMaxNodes() u32 {
    const raw = if (std.c.getenv(v27_spancast_m_env)) |v| std.mem.span(v) else null;
    return v27SpancastMaxNodesFor(raw);
}

pub fn v27SpancastMaxDepthFor(raw: ?[]const u8) u32 {
    const s = raw orelse return default_spancast_depth;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return default_spancast_depth;
    const v = std.fmt.parseInt(u32, t, 10) catch return default_spancast_depth;
    return @max(@as(u32, 1), @min(@as(u32, max_depth), v));
}

pub fn v27SpancastMaxDepth() u32 {
    const raw = if (std.c.getenv(v27_spancast_depth_env)) |v| std.mem.span(v) else null;
    return v27SpancastMaxDepthFor(raw);
}

pub fn v27SpancastTauFor(raw: ?[]const u8) f64 {
    const s = raw orelse return 1.0;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return 1.0;
    const v = std.fmt.parseFloat(f64, t) catch return 1.0;
    return if (std.math.isFinite(v)) @max(0.1, @min(4.0, v)) else 1.0;
}

pub fn v27SpancastTau() f64 {
    const raw = if (std.c.getenv(v27_spancast_tau_env)) |v| std.mem.span(v) else null;
    return v27SpancastTauFor(raw);
}

pub fn v27SpancastMinBranchGainFor(raw: ?[]const u8) f64 {
    const s = raw orelse return 0.015;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return 0.015;
    const v = std.fmt.parseFloat(f64, t) catch return 0.015;
    return if (std.math.isFinite(v)) @max(0.0, @min(0.5, v)) else 0.015;
}

pub fn v27SpancastMinBranchGain() f64 {
    const raw = if (std.c.getenv(v27_spancast_min_gain_env)) |v| std.mem.span(v) else null;
    return v27SpancastMinBranchGainFor(raw);
}

/// Pure M <= 24 branching tree geometry (depth <= 15), exact u32 ancestor masks, 4-tap GDN / dilated PLE conv
/// source tables, and Heavy-Child-Last DFS schedule (mathematically proven <= 3 SMEM slots for every M <= 30 tree).
pub const TreePlan24 = struct {
    nodes: u8 = 0,
    parents: [max_nodes]i8 = @splat(-1),
    depths: [max_nodes]u8 = @splat(0),
    ancestor_mask: [max_nodes]u32 = @splat(0),
    /// anc_paths[i][0 .. depths[i] + 1] = exact root-to-i node indices (anc_paths[i][0] == 0, last == i).
    anc_paths: [max_nodes][max_path]u8 = @splat(@splat(0)),
    /// Exact 4-tap GDN conv1d source per (node, tap 0..3): >= 0 => tree node, < 0 => conv_state[3 + src].
    gdn_conv_src: [max_nodes][4]i8 = @splat(@splat(0)),
    /// Exact 4-tap dilation-3 PLE conv source per (node, tap 0..3): >= 0 => tree node, < 0 => tail[9 + src].
    ple_conv_src: [max_nodes][4]i8 = @splat(@splat(0)),
    /// Heavy-Child-Last DFS schedule over all `nodes` nodes:
    ///   - dfs_load[s] >= 0: restore state from SMEM slot before stepping dfs_node[s] (-1 = continue from regs)
    ///   - dfs_save[s] >= 0: save state after stepping dfs_node[s] into SMEM slot (-1 = no save)
    dfs_node: [max_nodes]u8 = @splat(0),
    dfs_load: [max_nodes]i8 = @splat(-1),
    dfs_save: [max_nodes]i8 = @splat(-1),
    dfs_max_slots: u8 = 0,

    pub fn fromWindowParents(window_parents: []const i32) !TreePlan24 {
        if (window_parents.len == 0 or window_parents.len > max_nodes) return error.InvalidTreeSize;
        if (window_parents[0] != -1 and window_parents[0] != 0) return error.InvalidTreeRoot;

        var plan: TreePlan24 = .{ .nodes = @intCast(window_parents.len) };
        plan.parents[0] = -1;
        plan.depths[0] = 0;
        plan.ancestor_mask[0] = 1;
        plan.anc_paths[0][0] = 0;

        for (1..window_parents.len) |i| {
            const p = window_parents[i];
            if (p < 0 or p >= @as(i32, @intCast(i))) return error.InvalidTreeTopology;
            const pu: usize = @intCast(p);
            const d = plan.depths[pu] + 1;
            if (d > max_depth) return error.InvalidTreeDepth;
            plan.parents[i] = @intCast(p);
            plan.depths[i] = d;
            plan.ancestor_mask[i] = plan.ancestor_mask[pu] | (@as(u32, 1) << @intCast(i));
            @memcpy(plan.anc_paths[i][0..d], plan.anc_paths[pu][0..d]);
            plan.anc_paths[i][d] = @intCast(i);
        }

        // Exact ancestor-indexed 4-tap GDN conv1d (dilation 1) and 4-tap PLE conv (dilation 3, nt = 9).
        for (0..window_parents.len) |i| {
            var cur: i8 = @intCast(i);
            plan.gdn_conv_src[i][3] = cur;
            for (0..3) |step_back| {
                cur = if (cur >= 0) plan.parents[@intCast(cur)] else cur - 1;
                plan.gdn_conv_src[i][2 - step_back] = cur;
            }

            var pcur: i8 = @intCast(i);
            plan.ple_conv_src[i][3] = pcur;
            for (0..3) |tap_back| {
                for (0..3) |_| {
                    pcur = if (pcur >= 0) plan.parents[@intCast(pcur)] else pcur - 1;
                }
                plan.ple_conv_src[i][2 - tap_back] = pcur;
            }
        }

        // Build adjacency + subtree sizes bottom-up (topological order guarantees children > parent).
        var sub_size: [max_nodes]u8 = @splat(1);
        var children: [max_nodes][max_nodes]u8 = @splat(@splat(0));
        var child_n: [max_nodes]u8 = @splat(0);
        {
            var i: usize = window_parents.len;
            while (i > 1) {
                i -= 1;
                const pu: usize = @intCast(plan.parents[i]);
                sub_size[pu] += sub_size[i];
                children[pu][child_n[pu]] = @intCast(i);
                child_n[pu] += 1;
            }
        }
        // Sort each node's children ascending by subtree size (heaviest child LAST -> <= 3 slots for M <= 30).
        for (0..window_parents.len) |u| {
            const cn: usize = child_n[u];
            if (cn <= 1) continue;
            var a: usize = 0;
            while (a < cn) : (a += 1) {
                var b: usize = a + 1;
                while (b < cn) : (b += 1) {
                    const ca = children[u][a];
                    const cb = children[u][b];
                    if (sub_size[cb] < sub_size[ca] or (sub_size[cb] == sub_size[ca] and cb < ca)) {
                        children[u][a] = cb;
                        children[u][b] = ca;
                    }
                }
            }
        }

        const Emitter = struct {
            plan: *TreePlan24,
            children: *const [max_nodes][max_nodes]u8,
            child_n: *const [max_nodes]u8,
            step: usize = 0,
            sp: usize = 0,

            fn emit(self: *@This(), u: u8, load_slot: i8) !void {
                const cn: usize = self.child_n[u];
                var save_slot: i8 = -1;
                if (cn > 1) {
                    if (self.sp >= max_dfs_slots) return error.TreeDfsOverflow;
                    save_slot = @intCast(self.sp);
                    self.sp += 1;
                    if (self.sp > self.plan.dfs_max_slots) self.plan.dfs_max_slots = @intCast(self.sp);
                }
                const st = self.step;
                self.plan.dfs_node[st] = u;
                self.plan.dfs_load[st] = load_slot;
                self.plan.dfs_save[st] = save_slot;
                self.step += 1;

                if (cn == 0) return;
                if (cn == 1) {
                    try self.emit(self.children[u][0], -1);
                    return;
                }
                try self.emit(self.children[u][0], -1);
                var ci: usize = 1;
                while (ci + 1 < cn) : (ci += 1) {
                    try self.emit(self.children[u][ci], save_slot);
                }
                self.sp -= 1;
                try self.emit(self.children[u][cn - 1], save_slot);
            }
        };

        var em: Emitter = .{ .plan = &plan, .children = &children, .child_n = &child_n };
        try em.emit(0, -1);
        if (em.step != window_parents.len or em.sp != 0) return error.TreeDfsIncomplete;
        return plan;
    }

    pub fn maxDepth(self: *const TreePlan24) u8 {
        var md: u8 = 0;
        for (self.depths[0..self.nodes]) |d| md = @max(md, d);
        return md;
    }

    pub fn isChain(self: *const TreePlan24) bool {
        for (1..self.nodes) |i| {
            if (self.parents[i] != @as(i8, @intCast(i - 1))) return false;
        }
        return true;
    }

    pub fn validateWindowPositions(self: *const TreePlan24, base_pos: u64, positions: []const u64) bool {
        if (positions.len != self.nodes) return false;
        for (0..self.nodes) |i| {
            if (positions[i] != base_pos + 1 + @as(u64, self.depths[i])) return false;
        }
        return true;
    }

    pub fn validateAcceptedPath(self: *const TreePlan24, path: []const u32) bool {
        if (path.len == 0 or path.len > self.nodes) return false;
        if (path[0] != 0) return false;
        for (1..path.len) |i| {
            const cur = path[i];
            const prev = path[i - 1];
            if (cur >= self.nodes or cur <= prev) return false;
            if (self.parents[cur] != @as(i8, @intCast(prev))) return false;
        }
        return true;
    }
};

/// Exact MoE Coupon-Collector expected unique routed experts (Qwen4 256 experts, top-8/token).
fn moeExpectedUniqueExperts(m: u32) f64 {
    if (m == 0) return 0.0;
    const p_miss_1: f64 = 248.0 / 256.0;
    return 256.0 * (1.0 - std.math.pow(f64, p_miss_1, @floatFromInt(m)));
}

fn lookupWindowMs(costs: []const Cost, width: u32) f64 {
    if (costs.len == 0) return 12.3 + 0.145 * moeExpectedUniqueExperts(width);
    var lo: ?Cost = null;
    var hi: ?Cost = null;
    for (costs) |c| {
        if (c.width == width) return c.ms;
        if (c.width < width and (lo == null or c.width > lo.?.width)) lo = c;
        if (c.width > width and (hi == null or c.width < hi.?.width)) hi = c;
    }
    if (lo != null and hi != null) {
        const w0: f64 = @floatFromInt(lo.?.width);
        const w1: f64 = @floatFromInt(hi.?.width);
        const t = (@as(f64, @floatFromInt(width)) - w0) / (w1 - w0);
        return lo.?.ms + t * (hi.?.ms - lo.?.ms);
    }
    if (lo) |l| return l.ms + 0.145 * (moeExpectedUniqueExperts(width) - moeExpectedUniqueExperts(l.width));
    return hi.?.ms;
}

pub const BudgetDecision = struct {
    budget_nodes: u32 = 1,
    use_tree: bool = false,
    expected_tpr: f64 = 1.0,
    rate_tok_per_ms: f64 = 0.0,
};

/// First-principles MoE Coupon-Collector EV/ms budget selector for a best-first Spancast tree.
/// Evaluates every valid prefix `m = 2..nodes` (because best-first placement guarantees `parents[i] < i`),
/// and compares against the optimal pure linear spine prefix so high-entropy prose automatically collapses
/// to a zero-overhead linear chain while code/JSON/math exploit multi-step branching up to M = 20..24!
pub fn selectSpancastBudget(
    reach: []const f32,
    parents: []const i32,
    nodes: usize,
    window_costs: []const Cost,
    draft_ms: f64,
    tau: f64,
    min_branch_gain: f64,
) BudgetDecision {
    const n = @min(nodes, @min(reach.len, parents.len));
    if (n <= 1) return .{ .budget_nodes = 1, .use_tree = false, .expected_tpr = 1.0, .rate_tok_per_ms = 0.0 };

    const t_m1 = lookupWindowMs(window_costs, 1);
    const moe_per_uniq: f64 = 0.145;
    const t_fixed = @max(6.0, t_m1 + @max(0.0, draft_ms) - moe_per_uniq * moeExpectedUniqueExperts(1));
    // Modest residual tree-commit cost (keepTreeSolo 30L log+shift + 10L KV compact ~0.35 ms) when graphed.
    const tree_commit_ms: f64 = 0.35;
    const tau_eff = @max(0.1, @min(4.0, tau));

    // 1. Evaluate best pure linear spine prefix starting from root following highest-reach child at each step.
    var best_lin_m: u32 = 1;
    var best_lin_ev: f64 = 1.0;
    var best_lin_rate: f64 = 1.0 / (t_fixed + moe_per_uniq * moeExpectedUniqueExperts(1));
    {
        var cur: i32 = 0;
        var ev_lin: f64 = 1.0;
        var m_lin: u32 = 1;
        while (m_lin < n) {
            var best_ch: ?usize = null;
            var best_p: f64 = -1.0;
            for (@as(usize, @intCast(cur + 1))..n) |i| {
                if (parents[i] == cur) {
                    const p: f64 = @min(1.0, @max(0.0, @as(f64, reach[i])));
                    if (p > best_p) {
                        best_p = p;
                        best_ch = i;
                    }
                }
            }
            const ch = best_ch orelse break;
            m_lin += 1;
            ev_lin += best_p / tau_eff;
            const cost_lin = t_fixed + moe_per_uniq * moeExpectedUniqueExperts(m_lin);
            const rate_lin = ev_lin / cost_lin;
            if (rate_lin > best_lin_rate) {
                best_lin_rate = rate_lin;
                best_lin_m = m_lin;
                best_lin_ev = ev_lin;
            }
            cur = @intCast(ch);
        }
    }

    // 2. Evaluate every best-first tree prefix `m = 2..n`.
    var best_tree_m: u32 = 1;
    var best_tree_ev: f64 = 1.0;
    var best_tree_rate: f64 = best_lin_rate;
    var best_is_branching = false;

    var ev_tree: f64 = 1.0;
    var has_branch = false;
    for (1..n) |i| {
        if (parents[i] != @as(i32, @intCast(i - 1))) has_branch = true;
        const p: f64 = @min(1.0, @max(0.0, @as(f64, reach[i])));
        ev_tree += p / tau_eff;
        const m: u32 = @intCast(i + 1);
        const cost_m = t_fixed + moe_per_uniq * moeExpectedUniqueExperts(m) + (if (has_branch) tree_commit_ms else 0.0);
        const rate_m = ev_tree / cost_m;
        if (rate_m > best_tree_rate) {
            best_tree_rate = rate_m;
            best_tree_m = m;
            best_tree_ev = ev_tree;
            best_is_branching = has_branch;
        }
    }

    const gain_threshold = best_lin_rate * (1.0 + @max(0.0, min_branch_gain));
    if (best_is_branching and best_tree_m >= 3 and best_tree_rate >= gain_threshold) {
        return .{
            .budget_nodes = best_tree_m,
            .use_tree = true,
            .expected_tpr = best_tree_ev,
            .rate_tok_per_ms = best_tree_rate,
        };
    }
    return .{
        .budget_nodes = best_lin_m,
        .use_tree = false,
        .expected_tpr = best_lin_ev,
        .rate_tok_per_ms = best_lin_rate,
    };
}
