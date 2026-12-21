//! V27 Track B CUDA ABI & Kernel Launch Wrappers:
//!   - Sub-Track B1: Fused Q3 LM-head unary shortlist + ALDRISE `w82` O(1) histogram Top-32 + batched Markov.
//!   - Sub-Track B2: GPU best-first `20->10` Spancast tree + bit-exact `M <= 24` target GDN/PLE/DSA tree verifier.
//! Credit: ALDRISE (@robertjala, Apache-2.0, src/w9_draft.cuh, src/w82_dspark_fused.cuh, src/w15_pctree.cuh).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const Pg = @import("cuda_glue.zig").Pg;
const TreePlan24 = lanes.spancast_tree.TreePlan24;

pub const slot_k: usize = 32;
pub const tree_max_nodes: usize = lanes.spancast_tree.max_nodes;
pub const tree_max_depth: usize = lanes.spancast_tree.max_depth;
pub const tree_max_path: usize = lanes.spancast_tree.max_path;

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// ABI-exact twin of `thor_dspark_v27::V27DraftSlot` in `thor_dspark16_v27_unary.cuh`.
pub const V27DraftSlot = extern struct {
    sub: [slot_k]i32 align(16) = @splat(0),
    score: [slot_k]f32 = @splat(-1.0e30),
    mx: f32 = -1.0e30,
    tail: f32 = 0.0,
    _pad: [2]u32 = @splat(0),
};

/// ABI-exact twin of `thor_dspark_v27::V27TreeOut` in `thor_dspark16_v27_tree.cuh`.
pub const V27TreeOut = extern struct {
    nodes: u32 align(16) = 0,
    max_depth_used: u32 = 0,
    spine_len: u32 = 0,
    literal_nodes: u32 = 0,
    tokens: [tree_max_nodes]u32 = @splat(0),
    parents: [tree_max_nodes]i32 = @splat(-1),
    anc_mask: [tree_max_nodes]u32 = @splat(0),
    reach: [tree_max_nodes]f32 = @splat(0.0),
    depths: [tree_max_nodes]u8 = @splat(0),
    _pad: [8]u8 = @splat(0),

    pub fn validate(self: *const V27TreeOut) bool {
        if (self.nodes == 0 or self.nodes > tree_max_nodes) return false;
        if (self.parents[0] != -1 or self.depths[0] != 0 or self.anc_mask[0] != 1) return false;
        for (1..self.nodes) |i| {
            const p_i32 = self.parents[i];
            if (p_i32 < 0 or p_i32 >= @as(i32, @intCast(i))) return false;
            const p: usize = @intCast(p_i32);
            if (self.depths[i] != self.depths[p] + 1 or self.depths[i] > tree_max_depth) return false;
            const want_mask: u32 = self.anc_mask[p] | (@as(u32, 1) << @intCast(i));
            if (self.anc_mask[i] != want_mask) return false;
            for (1..i) |prev| {
                if (self.parents[prev] == p_i32 and self.tokens[prev] == self.tokens[i]) return false;
            }
        }
        return true;
    }
};

/// ABI-exact twin of `thor_dspark_v27::V27GraftIn` in `thor_dspark16_v27_tree.cuh`.
pub const V27GraftIn = extern struct {
    len: i32 align(16) = 0,
    match_len: i32 = 0,
    _pad: [2]i32 = @splat(0),
    toks: [16]i32 = @splat(-1),

    pub fn fromSlice(graft: []const u32, match_len: i32) V27GraftIn {
        var out: V27GraftIn = .{
            .len = @intCast(@min(graft.len, 16)),
            .match_len = match_len,
        };
        for (0..@as(usize, @intCast(out.len))) |i| out.toks[i] = @intCast(graft[i]);
        return out;
    }
};

/// ABI-exact twin of `thor_gdn_tree24::TreeConvPlan24` in `thor_gdn_tree_v27.cuh`.
pub const TreeConvPlan24 = extern struct {
    r01: u64 align(16) = 0,
    r23: u64 = 0,
    r45: u64 = 0,
    r67: u64 = 0,
    r89: u64 = 0,
    rab: u64 = 0,
    rcd: u64 = 0,
    ref: u64 = 0,
    rgh: u64 = 0,
    rij: u64 = 0,
    rkl: u64 = 0,
    rmn: u64 = 0,
    rows: i32 = 0,
    _pad: [3]i32 = @splat(0),

    fn packRow(taps: [4]i8) u32 {
        return @as(u32, @as(u8, @bitCast(taps[0]))) |
            (@as(u32, @as(u8, @bitCast(taps[1]))) << 8) |
            (@as(u32, @as(u8, @bitCast(taps[2]))) << 16) |
            (@as(u32, @as(u8, @bitCast(taps[3]))) << 24);
    }

    fn packPair(a: [4]i8, b: [4]i8) u64 {
        return @as(u64, packRow(a)) | (@as(u64, packRow(b)) << 32);
    }

    pub fn fromRows(src: [tree_max_nodes][4]i8, rows: usize) TreeConvPlan24 {
        return .{
            .r01 = packPair(src[0], src[1]),
            .r23 = packPair(src[2], src[3]),
            .r45 = packPair(src[4], src[5]),
            .r67 = packPair(src[6], src[7]),
            .r89 = packPair(src[8], src[9]),
            .rab = packPair(src[10], src[11]),
            .rcd = packPair(src[12], src[13]),
            .ref = packPair(src[14], src[15]),
            .rgh = packPair(src[16], src[17]),
            .rij = packPair(src[18], src[19]),
            .rkl = packPair(src[20], src[21]),
            .rmn = packPair(src[22], src[23]),
            .rows = @intCast(rows),
        };
    }

    pub fn fromGdn(plan: *const TreePlan24) TreeConvPlan24 {
        return fromRows(plan.gdn_conv_src, plan.nodes);
    }

    pub fn fromPle(plan: *const TreePlan24) TreeConvPlan24 {
        return fromRows(plan.ple_conv_src, plan.nodes);
    }

    pub fn rowWord(self: TreeConvPlan24, r: usize) u32 {
        const q0: u64 = if (r < 4) (if (r < 2) self.r01 else self.r23) else (if (r < 6) self.r45 else self.r67);
        const q1: u64 = if (r < 12) (if (r < 10) self.r89 else self.rab) else (if (r < 14) self.rcd else self.ref);
        const q2: u64 = if (r < 20) (if (r < 18) self.rgh else self.rij) else (if (r < 22) self.rkl else self.rmn);
        const q: u64 = if (r < 8) q0 else (if (r < 16) q1 else q2);
        return @truncate(if ((r & 1) != 0) (q >> 32) else q);
    }

    pub fn tapSrc(self: TreeConvPlan24, r: usize, tap: usize) i8 {
        const w = self.rowWord(r);
        return @bitCast(@as(u8, @truncate((w >> @intCast(tap << 3)) & 0xFF)));
    }
};

/// ABI-exact twin of `thor_gdn_tree24::TreeDfsPlan24` in `thor_gdn_tree_v27.cuh`.
pub const TreeDfsPlan24 = extern struct {
    node_w0: u64 align(16) = 0,
    node_w1: u64 = 0,
    node_w2: u64 = 0,
    load_packed: u64 = 0,
    save_packed: u64 = 0,
    rows: i32 = 0,
    _pad: i32 = 0,

    pub fn fromTree(plan: *const TreePlan24) TreeDfsPlan24 {
        var out: TreeDfsPlan24 = .{ .rows = @intCast(plan.nodes) };
        for (0..plan.nodes) |st| {
            const b: u64 = plan.dfs_node[st];
            const bsh: u6 = @intCast((st & 7) * 8);
            if (st < 8) out.node_w0 |= b << bsh else if (st < 16) out.node_w1 |= b << bsh else out.node_w2 |= b << bsh;
            const sh: u6 = @intCast(st * 2);
            const ld: u64 = if (plan.dfs_load[st] < 0) 0 else @intCast(plan.dfs_load[st] + 1);
            const sv: u64 = if (plan.dfs_save[st] < 0) 0 else @intCast(plan.dfs_save[st] + 1);
            out.load_packed |= (ld & 3) << sh;
            out.save_packed |= (sv & 3) << sh;
        }
        return out;
    }

    pub fn nodeAt(self: TreeDfsPlan24, st: usize) u8 {
        const w = if (st < 8) self.node_w0 else if (st < 16) self.node_w1 else self.node_w2;
        return @truncate((w >> @intCast((st & 7) * 8)) & 0xFF);
    }

    pub fn loadAt(self: TreeDfsPlan24, st: usize) i8 {
        const code: u64 = (self.load_packed >> @intCast(st * 2)) & 3;
        return @as(i8, @intCast(code)) - 1;
    }

    pub fn saveAt(self: TreeDfsPlan24, st: usize) i8 {
        const code: u64 = (self.save_packed >> @intCast(st * 2)) & 3;
        return @as(i8, @intCast(code)) - 1;
    }
};

/// ABI-exact twin of `thor_gdn_tree24::TreePathPlan24` in `thor_gdn_tree_v27.cuh`.
pub const TreePathPlan24 = extern struct {
    path_w0: u64 align(16) = 0,
    path_w1: u64 = 0,
    path_w2: u64 = 0,
    kept: i32 = 0,
    _pad: i32 = 0,

    pub fn fromPath(path: []const u32) TreePathPlan24 {
        std.debug.assert(path.len <= tree_max_nodes);
        var out: TreePathPlan24 = .{ .kept = @intCast(path.len) };
        for (path, 0..) |node, i| {
            const b: u64 = @as(u8, @intCast(node));
            const bsh: u6 = @intCast((i & 7) * 8);
            if (i < 8) out.path_w0 |= b << bsh else if (i < 16) out.path_w1 |= b << bsh else out.path_w2 |= b << bsh;
        }
        return out;
    }

    pub fn at(self: TreePathPlan24, i: usize) u8 {
        const w = if (i < 8) self.path_w0 else if (i < 16) self.path_w1 else self.path_w2;
        return @truncate((w >> @intCast((i & 7) * 8)) & 0xFF);
    }
};

/// ABI-exact twin of `thor_gdn_tree24::TreeAttnPlan24` in `thor_gdn_tree_v27.cuh`.
pub const TreeAttnPlan24 = extern struct {
    depths: [tree_max_nodes]u8 align(16) = @splat(0),
    ancestor_mask: [tree_max_nodes]u32 = @splat(0),
    anc_path: [tree_max_nodes][tree_max_path]u8 = @splat(@splat(0)),
    base_pos: i32 = 0,
    rows: i32 = 0,

    pub fn fromTree(plan: *const TreePlan24, base_pos: usize) TreeAttnPlan24 {
        return .{
            .depths = plan.depths,
            .ancestor_mask = plan.ancestor_mask,
            .anc_path = plan.anc_paths,
            .base_pos = @intCast(base_pos),
            .rows = @intCast(plan.nodes),
        };
    }
};

comptime {
    std.debug.assert(@sizeOf(V27DraftSlot) == 272 and @alignOf(V27DraftSlot) == 16);
    std.debug.assert(@sizeOf(V27TreeOut) == 432 and @alignOf(V27TreeOut) == 16);
    std.debug.assert(@sizeOf(V27GraftIn) == 80 and @alignOf(V27GraftIn) == 16);
    std.debug.assert(@sizeOf(TreeConvPlan24) == 112 and @alignOf(TreeConvPlan24) == 16);
    std.debug.assert(@sizeOf(TreeDfsPlan24) == 48 and @alignOf(TreeDfsPlan24) == 16);
    std.debug.assert(@sizeOf(TreePathPlan24) == 32 and @alignOf(TreePathPlan24) == 16);
    std.debug.assert(@sizeOf(TreeAttnPlan24) == 512 and @alignOf(TreeAttnPlan24) == 16);
}

/// Optional V27 Track B1/B2 kernels loaded from `thor_dspark16.fatbin` (null on older fatbins -> safe fallback).
pub const DsparkV27Kernels = struct {
    lm_head_unary_sl_m8: ?cuda.Function = null,
    lm_head_unary_sl_m16: ?cuda.Function = null,
    lm_head_unary_sl_m24: ?cuda.Function = null,
    lm_head_unary_sl_batch: ?cuda.Function = null,
    w82_fused_shortlist: ?cuda.Function = null,
    w82_markov_batch_k: ?cuda.Function = null,
    spancast_tree_k: ?cuda.Function = null,

    pub fn load(mod: *const cuda.Module) DsparkV27Kernels {
        return .{
            .lm_head_unary_sl_m8 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m8") catch null,
            .lm_head_unary_sl_m16 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m16") catch null,
            .lm_head_unary_sl_m24 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m24") catch null,
            .lm_head_unary_sl_batch = mod.function("tf_dspark16_v27_lm_head_unary_sl_batch") catch null,
            .w82_fused_shortlist = mod.function("tf_dspark16_v27_w82_fused_shortlist") catch null,
            .w82_markov_batch_k = mod.function("tf_dspark16_v27_w82_markov_batch_k") catch null,
            .spancast_tree_k = mod.function("tf_dspark16_v27_spancast_tree_k") catch null,
        };
    }

    pub fn hasFusedShortlist(self: DsparkV27Kernels) bool {
        return self.lm_head_unary_sl_m8 != null and
            self.lm_head_unary_sl_m16 != null and
            self.lm_head_unary_sl_m24 != null and
            self.lm_head_unary_sl_batch != null and
            self.w82_fused_shortlist != null and
            self.w82_markov_batch_k != null;
    }

    pub fn hasSpancastTree(self: DsparkV27Kernels) bool {
        return self.hasFusedShortlist() and self.spancast_tree_k != null;
    }
};

/// Optional V27 Track B2 M <= 24 target tree-verify kernels loaded from `thor_lane.fatbin`.
pub const Tree24Kernels = struct {
    gdn_front: ?cuda.Function = null,
    gdn_verify_f32: ?cuda.Function = null,
    gdn_verify_f16: ?cuda.Function = null,
    gdn_verify_bf16: ?cuda.Function = null,
    gdn_commit_log_30l: ?cuda.Function = null,
    gdn_shift_30l: ?cuda.Function = null,
    ple_conv: ?cuda.Function = null,
    ple_shift_tail: ?cuda.Function = null,
    attn_prep_kv4: ?cuda.Function = null,
    attn_prep_kv4_paged: ?cuda.Function = null,
    attn_qsa_build: ?cuda.Function = null,
    attn_qsa_build_paged: ?cuda.Function = null,
    attn_compact_kv_10l: ?cuda.Function = null,

    pub fn load(mod: *const cuda.Module) Tree24Kernels {
        return .{
            .gdn_front = mod.function("tf_thor_gdn_tree24_front_v32") catch null,
            .gdn_verify_f32 = mod.function("tf_thor_gdn_tree24_verify_v32_f32") catch null,
            .gdn_verify_f16 = mod.function("tf_thor_gdn_tree24_verify_v32_f16") catch null,
            .gdn_verify_bf16 = mod.function("tf_thor_gdn_tree24_verify_v32_bf16") catch null,
            .gdn_commit_log_30l = mod.function("tf_thor_gdn_tree24_commit_log_30l_v32") catch null,
            .gdn_shift_30l = mod.function("tf_thor_gdn_tree24_shift_30l_v32") catch null,
            .ple_conv = mod.function("tf_thor_ple_tree24_conv") catch null,
            .ple_shift_tail = mod.function("tf_thor_ple_tree24_shift_tail") catch null,
            .attn_prep_kv4 = mod.function("tf_thor_attn_tree24_prep_kv4") catch null,
            .attn_prep_kv4_paged = mod.function("tf_thor_attn_tree24_prep_kv4_paged") catch null,
            .attn_qsa_build = mod.function("tf_thor_attn_tree24_qsa_build") catch null,
            .attn_qsa_build_paged = mod.function("tf_thor_attn_tree24_qsa_build_paged") catch null,
            .attn_compact_kv_10l = mod.function("tf_thor_attn_tree24_compact_kv_10l") catch null,
        };
    }

    pub fn supports(self: Tree24Kernels, gdn_fmt: @import("cuda_seq_bytes.zig").GdnStateFmt, kv_nvfp4: bool, paged: bool, has_log: bool) bool {
        if (!kv_nvfp4 or !has_log) return false;
        const vfn = switch (gdn_fmt) {
            .f32 => self.gdn_verify_f32,
            .f16 => self.gdn_verify_f16,
            .bf16 => self.gdn_verify_bf16,
        };
        const pfn = if (paged) self.attn_prep_kv4_paged else self.attn_prep_kv4;
        const qfn = if (paged) self.attn_qsa_build_paged else self.attn_qsa_build;
        return self.gdn_front != null and vfn != null and self.gdn_commit_log_30l != null and
            self.gdn_shift_30l != null and self.ple_conv != null and self.ple_shift_tail != null and
            pfn != null and qfn != null and self.attn_compact_kv_10l != null;
    }

    pub fn gdnFront(self: Tree24Kernels, stream: cuda.Stream, proj: u64, conv: u64, cw: u64, a_log: u64, dt: u64, qn: u64, kn: u64, v: u64, gb: u64, plan: TreeConvPlan24) !void {
        if (plan.rows <= 0) return;
        const f = self.gdn_front orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, conv, cw, a_log, dt, qn, kn, v, gb }) |p| a.add(p);
        a.add(plan);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = 48, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn gdnVerify(self: Tree24Kernels, stream: cuda.Stream, qn: u64, kn: u64, v: u64, gb: u64, log: u64, ctl: u64, log_rows: c_int, state: u64, plan: TreeDfsPlan24, ys: u64, fmt: @import("cuda_seq_bytes.zig").GdnStateFmt) !void {
        if (plan.rows <= 0) return;
        const f = switch (fmt) {
            .f32 => self.gdn_verify_f32,
            .f16 => self.gdn_verify_f16,
            .bf16 => self.gdn_verify_bf16,
        } orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ qn, kn, v, gb, log, ctl }) |p| a.add(p);
        a.add(log_rows);
        a.add(state);
        a.add(plan);
        a.add(ys);
        try cuda.launch.launch(f, .{ .grid = .{ .x = 32, .y = 8, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn pleConv(self: Tree24Kernels, stream: cuda.Stream, gated: u64, pss: u64, nc: u64, tail: u64, cw: u64, h: u64, hout: u64, nrow: u64, eps: f32, dims: usize, streams: usize, plan: TreeConvPlan24) !void {
        if (plan.rows <= 0) return;
        const f = self.ple_conv orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ gated, pss, nc, tail, cw, h, hout, nrow }) |p| a.add(p);
        a.add(eps);
        a.add(cint(dims));
        a.add(cint(streams));
        a.add(plan);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = @intCast(cdiv(dims * streams, 256)), .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn pleShiftTail(self: Tree24Kernels, stream: cuda.Stream, tail: u64, nrow: u64, wide: usize, path: TreePathPlan24) !void {
        if (path.kept <= 0) return;
        const f = self.ple_shift_tail orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(tail);
        a.add(nrow);
        a.add(cint(wide));
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(wide, 256)), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn attnPrepKv4(self: Tree24Kernels, stream: cuda.Stream, proj: u64, qw: u64, kw: u64, iw: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, pw: usize, nq: usize, nkv: usize, ni: usize, ihd: usize, half: usize, plan: TreeAttnPlan24, pg: Pg) !void {
        if (plan.rows <= 0) return;
        const paged = pg.pt != 0;
        const f = (if (paged) self.attn_prep_kv4_paged else self.attn_prep_kv4) orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, qw, kw, iw, inv, q, kc, vc, iq, ikc }) |p| a.add(p);
        a.add(eps);
        for ([_]usize{ pw, nq, nkv, ni, ihd, half }) |v| a.add(cint(v));
        a.add(plan);
        if (paged) a.add(pg);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(@intCast(plan.rows), 4)), .y = @intCast(nq + nkv + ni + 1), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn attnQsaBuild(self: Tree24Kernels, stream: cuda.Stream, iq: u64, ikc: u64, ik_w: u64, inv: u64, sc: u64, ids: u64, nkr: u64, spr: u64, eps: f32, nb: usize, idw: usize, top: usize, ratio: usize, hi: usize, di: usize, half: usize, plan: TreeAttnPlan24, pg: Pg) !void {
        if (plan.rows <= 0) return;
        const paged = pg.pt != 0;
        const f = (if (paged) self.attn_qsa_build_paged else self.attn_qsa_build) orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ iq, ikc, ik_w, inv, sc, ids, nkr, spr }) |p| a.add(p);
        a.add(eps);
        for ([_]usize{ nb, idw, top, ratio, hi, di, half }) |v| a.add(cint(v));
        a.add(plan);
        if (paged) a.add(pg);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, stream, &a);
    }
};

test "V27 Track B ABI structs and Tree*Plan24 bit-packing round-trip across 20->10 tree" {
    const t = std.testing;
    const par = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11, 12, 1, 14, 15, 2, 17, 4 };
    const plan = try TreePlan24.fromWindowParents(&par);
    const gdn_cp = TreeConvPlan24.fromGdn(&plan);
    const ple_cp = TreeConvPlan24.fromPle(&plan);
    const dfs_p = TreeDfsPlan24.fromTree(&plan);
    const attn_p = TreeAttnPlan24.fromTree(&plan, 8192);
    const path_p = TreePathPlan24.fromPath(&.{ 0, 1, 14, 15, 16 });

    try t.expectEqual(@as(i32, 20), gdn_cp.rows);
    try t.expectEqual(@as(i32, 20), dfs_p.rows);
    try t.expectEqual(@as(i32, 8192), attn_p.base_pos);
    try t.expectEqual(@as(i32, 5), path_p.kept);
    for (0..20) |r| {
        for (0..4) |tap| {
            try t.expectEqual(plan.gdn_conv_src[r][tap], gdn_cp.tapSrc(r, tap));
            try t.expectEqual(plan.ple_conv_src[r][tap], ple_cp.tapSrc(r, tap));
        }
        try t.expectEqual(plan.dfs_node[r], dfs_p.nodeAt(r));
        try t.expectEqual(plan.dfs_load[r], dfs_p.loadAt(r));
        try t.expectEqual(plan.dfs_save[r], dfs_p.saveAt(r));
        try t.expectEqual(plan.ancestor_mask[r], attn_p.ancestor_mask[r]);
    }
    try t.expectEqual(@as(u8, 16), path_p.at(4));

    var out: V27TreeOut = .{ .nodes = 20 };
    for (0..20) |i| {
        out.tokens[i] = @intCast(500 + i);
        out.parents[i] = par[i];
        out.depths[i] = plan.depths[i];
        out.anc_mask[i] = plan.ancestor_mask[i];
        out.reach[i] = 1.0 / @as(f32, @floatFromInt(i + 1));
    }
    try t.expect(out.validate());
    out.tokens[11] = out.tokens[1];
    try t.expect(!out.validate());
}
