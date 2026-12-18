//! Thor (sm_110a) Bit-Exact Rank-1 Journaled GDN RecoverSSM + Fused Keep/Shift + Batched Meta Kernels.
//!
//! Policy:
//!   - TF_THOR_GDN_RECOVER_SSM=0 -> disabled (reverts cleanly to legacy spare-state swap path)
//!   - TF_THOR_GDN_RECOVER_SSM=1 -> enabled (default ON on cc 11.0 with 16K/32V DeltaNet geometry)
//!   - TF_THOR_GDN_RECOVER_COMMIT=<N> -> commit pending journal rows in-place when np > N (default 12, clamped 1..40)
const std = @import("std");
const cuda = @import("cuda");
const gdn = @import("cuda_gdn.zig");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
const lanes = @import("lanes");
const Pg = @import("cuda_glue.zig").Pg;
pub const GdnStateFmt = @import("cuda_seq_bytes.zig").GdnStateFmt;

pub const env = "TF_THOR_GDN_RECOVER_SSM";
pub const commit_env = "TF_THOR_GDN_RECOVER_COMMIT";
pub const v15_opt_env = "TF_THOR_V15_GDN_RECOVER_OPT";
pub const v15_store_above_env = "TF_THOR_V15_GDN_STORE_ABOVE";
pub const v15_master_env = "TF_THOR_V15";
pub const v16_opt_env = "TF_THOR_V16_RECOVER_OPT";
pub const v161_recover_64reg_env = "TF_THOR_V161_RECOVER_64REG";
pub const v163_recover_smem_env = "TF_THOR_V163_RECOVER_SMEM";
pub const v164_recover_fast_env = "TF_THOR_V164_RECOVER_FAST";
/// V24 Wave-2B: fuse `tf_thor_gdn_norm_v32_v16` into recover chain epilogue (default OFF).
pub const v24_gdn_norm_fuse_env = "TF_THOR_V24_GDN_NORM_FUSE";
pub fn v24GdnNormFuseWanted(raw: ?[]const u8) bool {
    const s0 = raw orelse return false;
    const s = std.mem.trim(u8, s0, " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}
pub const capability: usize = 110;
/// Optimal Thor commit cadence (4): balances GDN DRAM writes vs replay compute across C1..C64 while 100% bit-exact.
pub const default_commit: u32 = 4;
/// V16-C2 default commit cadence (2): preserves proven C64 STORE_ABOVE=2 optimum when TF_THOR_V15_GDN_STORE_ABOVE is omitted
/// (never silently regressing -40.3 tok/s; safe with zero flushes for all verify depths 1..15: 2 + 2*16 = 34 <= 48).
pub const v16_default_commit: u32 = 2;
pub const max_lanes: usize = 128;

pub const FrontLane = extern struct {
    proj: u64 = 0,
    conv: u64 = 0,
    log: u64 = 0,
    ctl: u64 = 0,
    row0: c_int = 0,
    rows: c_int = 0,
};

pub const FrontLanes = extern struct {
    l: [max_lanes]FrontLane = @splat(.{}),
    n: c_int = 0,
};

pub const RecoverLane = extern struct {
    state: u64 = 0,
    log: u64 = 0,
    ctl: u64 = 0,
    row0: c_int = 0,
    rows: c_int = 0,
};

pub const RecoverLanes = extern struct {
    l: [max_lanes]RecoverLane = @splat(.{}),
    n: c_int = 0,
};

pub const KeepShiftLane = extern struct {
    proj: u64 = 0,
    conv: u64 = 0,
    keep_proj: u64 = 0,
    keep_hist: u64 = 0,
    rows: c_int = 0,
    _pad: c_int = 0,
};

pub const KeepShiftLanes = extern struct {
    l: [max_lanes]KeepShiftLane = @splat(.{}),
    n: c_int = 0,
};

pub const U32SetItem = extern struct {
    dst: u64 = 0,
    val: u32 = 0,
    _pad: u32 = 0,
};

pub const U32SetBatch = extern struct {
    item: [max_lanes]U32SetItem = @splat(.{}),
    n: c_int = 0,
};

pub const CopyU4Item = extern struct {
    dst: u64 = 0,
    src: u64 = 0,
    n_u4: c_int = 0,
    _pad: c_int = 0,
};

pub const CopyU4Batch = extern struct {
    item: [max_lanes]CopyU4Item = @splat(.{}),
    n: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(FrontLane) == 40 and @sizeOf(FrontLanes) == 5128);
    std.debug.assert(@sizeOf(RecoverLane) == 32 and @sizeOf(RecoverLanes) == 4104);
    std.debug.assert(@sizeOf(KeepShiftLane) == 40 and @sizeOf(KeepShiftLanes) == 5128);
    std.debug.assert(@sizeOf(U32SetItem) == 16 and @sizeOf(U32SetBatch) == 2056);
    std.debug.assert(@sizeOf(CopyU4Item) == 24 and @sizeOf(CopyU4Batch) == 3080);
    std.debug.assert(@sizeOf(FrontLanes) + 128 <= cuda.Args.max_bytes);
    std.debug.assert(@sizeOf(RecoverLanes) + 128 <= cuda.Args.max_bytes);
    std.debug.assert(@sizeOf(KeepShiftLanes) + 128 <= cuda.Args.max_bytes);
}

pub const tree_max_nodes: usize = 16;
pub const tree_max_gdn_layers: usize = 36;
pub const tree_max_attn_layers: usize = 12;

/// Bit-packed 4-tap conv ancestor table (ABI-exact to `thor_gdn_tree::TreeConvPlan` in `thor_gdn_recover.cuh`).
pub const TreeConvPlan = extern struct {
    r01: u64 align(16) = 0,
    r23: u64 = 0,
    r45: u64 = 0,
    r67: u64 = 0,
    r89: u64 = 0,
    rab: u64 = 0,
    rcd: u64 = 0,
    ref: u64 = 0,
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

    pub fn fromRows(src: [tree_max_nodes][4]i8, rows: usize) TreeConvPlan {
        return .{
            .r01 = packPair(src[0], src[1]),
            .r23 = packPair(src[2], src[3]),
            .r45 = packPair(src[4], src[5]),
            .r67 = packPair(src[6], src[7]),
            .r89 = packPair(src[8], src[9]),
            .rab = packPair(src[10], src[11]),
            .rcd = packPair(src[12], src[13]),
            .ref = packPair(src[14], src[15]),
            .rows = @intCast(rows),
        };
    }

    pub fn fromGdn(plan: *const lanes.draft_tree.TreePlan16) TreeConvPlan {
        return fromRows(plan.gdn_conv_src, plan.nodes);
    }

    pub fn fromPle(plan: *const lanes.draft_tree.TreePlan16) TreeConvPlan {
        return fromRows(plan.ple_conv_src, plan.nodes);
    }

    pub fn rowWord(self: TreeConvPlan, r: usize) u32 {
        const q0: u64 = if (r < 4) (if (r < 2) self.r01 else self.r23) else (if (r < 6) self.r45 else self.r67);
        const q1: u64 = if (r < 12) (if (r < 10) self.r89 else self.rab) else (if (r < 14) self.rcd else self.ref);
        const q: u64 = if (r < 8) q0 else q1;
        return @truncate(if ((r & 1) != 0) (q >> 32) else q);
    }

    pub fn tapSrc(self: TreeConvPlan, r: usize, tap: usize) i8 {
        const w = self.rowWord(r);
        const shift: u5 = @intCast(tap << 3);
        return @bitCast(@as(u8, @truncate((w >> shift) & 0xFF)));
    }
};

/// Bit-packed Heavy-Child-Last DFS schedule (ABI-exact to `thor_gdn_tree::TreeDfsPlan`).
pub const TreeDfsPlan = extern struct {
    node_lo: u64 align(16) = 0,
    node_hi: u64 = 0,
    load_packed: u32 = 0,
    save_packed: u32 = 0,
    rows: i32 = 0,
    _pad: i32 = 0,

    pub fn fromTree(plan: *const lanes.draft_tree.TreePlan16) TreeDfsPlan {
        var out: TreeDfsPlan = .{ .rows = @intCast(plan.nodes) };
        for (0..plan.nodes) |st| {
            const b: u64 = plan.dfs_node[st];
            if (st < 8) {
                out.node_lo |= b << @intCast(st * 8);
            } else {
                out.node_hi |= b << @intCast((st - 8) * 8);
            }
            const sh: u5 = @intCast(st * 2);
            const ld: u32 = if (plan.dfs_load[st] < 0) 0 else @intCast(plan.dfs_load[st] + 1);
            const sv: u32 = if (plan.dfs_save[st] < 0) 0 else @intCast(plan.dfs_save[st] + 1);
            out.load_packed |= (ld & 3) << sh;
            out.save_packed |= (sv & 3) << sh;
        }
        return out;
    }

    pub fn nodeAt(self: TreeDfsPlan, st: usize) u8 {
        const w = if (st < 8) self.node_lo else self.node_hi;
        return @truncate((w >> @intCast((st & 7) * 8)) & 0xFF);
    }

    pub fn loadAt(self: TreeDfsPlan, st: usize) i8 {
        const code: u32 = (self.load_packed >> @intCast(st * 2)) & 3;
        return @as(i8, @intCast(code)) - 1;
    }

    pub fn saveAt(self: TreeDfsPlan, st: usize) i8 {
        const code: u32 = (self.save_packed >> @intCast(st * 2)) & 3;
        return @as(i8, @intCast(code)) - 1;
    }
};

/// Bit-packed winning-path node indices (ABI-exact to `thor_gdn_tree::TreePathPlan`).
pub const TreePathPlan = extern struct {
    path_lo: u64 align(16) = 0,
    path_hi: u64 = 0,
    kept: i32 = 0,
    _pad: [3]i32 = @splat(0),

    pub fn fromPath(path: []const u32) TreePathPlan {
        std.debug.assert(path.len <= tree_max_nodes);
        var out: TreePathPlan = .{ .kept = @intCast(path.len) };
        for (path, 0..) |node, i| {
            const b: u64 = @as(u8, @intCast(node));
            if (i < 8) {
                out.path_lo |= b << @intCast(i * 8);
            } else {
                out.path_hi |= b << @intCast((i - 8) * 8);
            }
        }
        return out;
    }

    pub fn at(self: TreePathPlan, i: usize) u8 {
        const w = if (i < 8) self.path_lo else self.path_hi;
        return @truncate((w >> @intCast((i & 7) * 8)) & 0xFF);
    }
};

pub const TreeCommitLayer = extern struct {
    proj: u64 = 0,
    conv: u64 = 0,
    cw: u64 = 0,
    a_log: u64 = 0,
    dt: u64 = 0,
    log: u64 = 0,
    ctl: u64 = 0,
};

pub const TreeCommitBatch = extern struct {
    l: [tree_max_gdn_layers]TreeCommitLayer align(16) = @splat(.{}),
    n_layers: i32 = 0,
    log_rows: i32 = 0,
    _pad: [2]i32 = @splat(0),
};

pub const TreeShiftLayer = extern struct {
    conv: u64 align(16) = 0,
    proj: u64 = 0,
};

pub const TreeShiftBatch = extern struct {
    l: [tree_max_gdn_layers]TreeShiftLayer align(16) = @splat(.{}),
    n_layers: i32 = 0,
    _pad: [3]i32 = @splat(0),
};

pub const TreeAttnPlan = extern struct {
    depths: [tree_max_nodes]u8 align(16) = @splat(0),
    ancestor_mask: [tree_max_nodes]u16 = @splat(0),
    anc_path: [tree_max_nodes][tree_max_nodes]u8 = @splat(@splat(0)),
    base_pos: i32 = 0,
    rows: i32 = 0,
    _pad: [2]i32 = @splat(0),

    pub fn fromTree(plan: *const lanes.draft_tree.TreePlan16, base_pos: usize) TreeAttnPlan {
        return .{
            .depths = plan.depths,
            .ancestor_mask = plan.ancestor_mask,
            .anc_path = plan.anc_paths,
            .base_pos = @intCast(base_pos),
            .rows = @intCast(plan.nodes),
        };
    }
};

pub const TreeKvLayer = extern struct {
    kc: u64 align(16) = 0,
    vc: u64 = 0,
    ikc: u64 = 0,
    _pad: u64 = 0,
};

pub const TreeKvCompactBatch = extern struct {
    l: [tree_max_attn_layers]TreeKvLayer align(16) = @splat(.{}),
    pg: Pg = .{},
    n_layers: i32 = 0,
    base_pos: i32 = 0,
    nkv: i32 = 0,
    kv_nvfp4: i32 = 0,
    _pad: [2]i32 = @splat(0),
};

comptime {
    std.debug.assert(@sizeOf(TreeConvPlan) == 80 and @alignOf(TreeConvPlan) == 16);
    std.debug.assert(@sizeOf(TreeDfsPlan) == 32 and @alignOf(TreeDfsPlan) == 16);
    std.debug.assert(@sizeOf(TreePathPlan) == 32 and @alignOf(TreePathPlan) == 16);
    std.debug.assert(@sizeOf(TreeCommitLayer) == 56 and @sizeOf(TreeCommitBatch) == 2032);
    std.debug.assert(@sizeOf(TreeShiftLayer) == 16 and @sizeOf(TreeShiftBatch) == 592);
    std.debug.assert(@sizeOf(TreeAttnPlan) == 320 and @alignOf(TreeAttnPlan) == 16);
    std.debug.assert(@sizeOf(TreeKvLayer) == 32 and @sizeOf(TreeKvCompactBatch) == 432);
    std.debug.assert(@offsetOf(TreeKvCompactBatch, "pg") == 384);
    std.debug.assert(@offsetOf(TreeKvCompactBatch, "n_layers") == 408);
    std.debug.assert(@offsetOf(TreeKvCompactBatch, "kv_nvfp4") == 420);
    std.debug.assert(@sizeOf(TreeCommitBatch) + 128 <= cuda.Args.max_bytes);
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

fn isTrue(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// Default ON on Thor (cc 11.0); TF_THOR_GDN_RECOVER_SSM=0 disables cleanly.
pub fn wanted(explicit: ?[]const u8) bool {
    return !isFalse(explicit);
}

pub fn wantedEnv() bool {
    return wanted(envSlice(env));
}

/// V15-C4 quarter-warp RecoverSSM toggle: TF_THOR_V15_GDN_RECOVER_OPT=1 (or TF_THOR_V15=1 unless explicitly =0).
pub fn v15OptWanted(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| {
        if (isFalse(s)) return false;
        return isTrue(s);
    }
    return isTrue(master);
}

/// V16-C2 barrier-free warp-shuffle RecoverSSM + fused front/keep_shift + warp-only norm (`TF_THOR_V16_RECOVER_OPT=1`).
/// Strictly opt-in (default OFF -> 100% byte-identical V15.1 behavior).
pub fn v16OptWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.1-L4 64-reg / 50%-occupancy single-shuffle RecoverSSM (`TF_THOR_V161_RECOVER_64REG=1`).
/// Strictly opt-in (default OFF -> 100% Step-0 invariant; keeps `_v16` untouched for 1-flag A/B).
pub fn v161Recover64RegWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.3-L2c 64-reg / 50%-occupancy zero-shuffle SMEM `k/q` RecoverSSM (`TF_THOR_V163_RECOVER_SMEM=1`).
/// Strictly opt-in (default OFF -> 100% V16.1/V16.2 invariant; keeps `_v161` and `_v16` untouched for 1-flag A/B).
pub fn v163RecoverSmemWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// V16.4-L2a 48-reg / 62.5%-occupancy packed-half2 & clamp-free RecoverSSM (`TF_THOR_V164_RECOVER_FAST=1`).
/// Strictly opt-in (default OFF -> 100% V16.3 invariant; keeps `_v163`, `_v161`, `_v16` untouched for 1-flag A/B).
pub fn v164RecoverFastWanted(specific: ?[]const u8) bool {
    return isTrue(specific);
}

/// Pure symbol priority selector for compact FP16/BF16 RecoverSSM chain kernels (`v161 > v16 > v15 > base`).
pub fn chainSymbolFor(
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v161) return v161_sym;
    if (use_v16) return v16_sym;
    if (use_v15) return v15_sym;
    return base_sym;
}

/// Pure symbol priority selector including V16.3-L2c SMEM-0SHFL (`v163 > v161 > v16 > v15 > base`).
pub fn chainSymbolForV163(
    use_v163: bool,
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v163_sym: [:0]const u8,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v163) return v163_sym;
    return chainSymbolFor(use_v161, use_v16, use_v15, v161_sym, v16_sym, v15_sym, base_sym);
}

/// Pure symbol priority selector including V16.4-L2a 48-reg packed-half2 / clamp-free (`v164 > v163 > v161 > v16 > v15 > base`).
pub fn chainSymbolForV164(
    use_v164: bool,
    use_v163: bool,
    use_v161: bool,
    use_v16: bool,
    use_v15: bool,
    v164_sym: [:0]const u8,
    v163_sym: [:0]const u8,
    v161_sym: [:0]const u8,
    v16_sym: [:0]const u8,
    v15_sym: [:0]const u8,
    base_sym: [:0]const u8,
) [:0]const u8 {
    if (use_v164) return v164_sym;
    return chainSymbolForV163(use_v163, use_v161, use_v16, use_v15, v163_sym, v161_sym, v16_sym, v15_sym, base_sym);
}

/// Exact worst-case journal ring occupancy `np + n` across consecutive rounds of width <= `max_window_rows`
/// before commit: `pending` after `keptLate` is at most `store_above + max_window_rows`, so the next round
/// accesses at most `store_above + 2 * max_window_rows` slots in the `parts.late_rows` (48) ring.
pub fn journalMaxOccupancy(store_above: u32, max_window_rows: u32) u32 {
    return store_above + 2 * max_window_rows;
}

/// True iff `store_above` never triggers an out-of-band `flushLate` and never wraps/overflows the `parts.late_rows` ring
/// under verify windows up to `max_window_rows` (for `store_above=2`: depth=6 -> 16 <= 48, depth=15 -> 34 <= 48).
pub fn journalWindowFitsNoFlush(store_above: u32, max_window_rows: u32) bool {
    return journalMaxOccupancy(store_above, max_window_rows) <= @as(u32, @intCast(parts.late_rows));
}

pub fn commitFrom(raw: ?[]const u8) u32 {
    const s = raw orelse return default_commit;
    const v = std.fmt.parseInt(u32, s, 10) catch return default_commit;
    return @max(@as(u32, 1), @min(@as(u32, @intCast(parts.late_rows - 8)), v));
}

/// V15-C4 store_above resolver: TF_THOR_V15_GDN_STORE_ABOVE overrides TF_THOR_GDN_RECOVER_COMMIT so kernel & host/device ctl match.
pub fn commitFromEnv(v15_override: ?[]const u8, legacy: ?[]const u8) u32 {
    if (v15_override) |s| {
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            return @max(@as(u32, 1), @min(@as(u32, @intCast(parts.late_rows - 8)), v));
        } else |_| {}
    }
    return commitFrom(legacy);
}

/// V16-C2 store_above resolver: when `v16_opt=true` and neither override env is set, uses `v16_default_commit` (2);
/// when `v16_opt=false`, identical to `commitFromEnv` (4 default). Explicit `TF_THOR_V15_GDN_STORE_ABOVE` always wins.
pub fn commitFromEnvV16(v15_override: ?[]const u8, legacy: ?[]const u8, v16_opt: bool) u32 {
    if (v15_override != null or legacy != null or !v16_opt) {
        return commitFromEnv(v15_override, legacy);
    }
    return v16_default_commit;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

pub const RecoverSsm = struct {
    mod: cuda.Module,
    chain: cuda.Function,
    lanes_front: cuda.Function,
    lanes_chain: cuda.Function,
    lanes_keep_shift: cuda.Function,
    batch_u32_set: cuda.Function,
    batch_copy_u4: cuda.Function,
    lanes_front_dev: ?cuda.Function = null,
    lanes_chain_dev: ?cuda.Function = null,
    lanes_keep_shift_dev: ?cuda.Function = null,
    batch_u32_set_dev: ?cuda.Function = null,
    batch_copy_u4_dev: ?cuda.Function = null,
    batch_copy_bytes_dev: ?cuda.Function = null,
    chain_f16: ?cuda.Function = null,
    lanes_chain_f16: ?cuda.Function = null,
    lanes_chain_dev_f16: ?cuda.Function = null,
    chain_bf16: ?cuda.Function = null,
    lanes_chain_bf16: ?cuda.Function = null,
    lanes_chain_dev_bf16: ?cuda.Function = null,
    f32_to_f16: ?cuda.Function = null,
    f16_to_f32: ?cuda.Function = null,
    f32_to_bf16: ?cuda.Function = null,
    bf16_to_f32: ?cuda.Function = null,
    v16_opt: bool = false,
    v161_recover_64reg: bool = false,
    v163_recover_smem: bool = false,
    v164_recover_fast: bool = false,
    lanes_front_keep_shift_dev_v16: ?cuda.Function = null,
    gdn_norm_v16: ?cuda.Function = null,
    gdn_norm_v16_mx8: ?cuda.Function = null,
    v24_gdn_norm_fuse: bool = false,
    chain_norm_f16: ?cuda.Function = null,
    lanes_chain_norm_f16: ?cuda.Function = null,
    lanes_chain_dev_norm_f16: ?cuda.Function = null,
    chain_norm_bf16: ?cuda.Function = null,
    lanes_chain_norm_bf16: ?cuda.Function = null,
    lanes_chain_dev_norm_bf16: ?cuda.Function = null,
    // V24-W3 solo B=1 M<=16 bit-exact tree verify & winning-path commit kernels (in thor_lane.fatbin).
    tree_front: ?cuda.Function = null,
    tree_verify_f32: ?cuda.Function = null,
    tree_verify_f16: ?cuda.Function = null,
    tree_verify_bf16: ?cuda.Function = null,
    tree_commit_log_30l: ?cuda.Function = null,
    tree_commit_front_1l: ?cuda.Function = null,
    tree_shift_30l: ?cuda.Function = null,
    ple_tree_conv: ?cuda.Function = null,
    ple_tree_shift_tail: ?cuda.Function = null,
    attn_tree_prep_kv4: ?cuda.Function = null,
    attn_tree_prep_kv4_paged: ?cuda.Function = null,
    attn_tree_prep_bf16: ?cuda.Function = null,
    attn_tree_prep_bf16_paged: ?cuda.Function = null,
    attn_tree_qsa_build: ?cuda.Function = null,
    attn_tree_qsa_build_paged: ?cuda.Function = null,
    attn_tree_compact_kv_10l: ?cuda.Function = null,
    store_above: u32,

    pub fn load(d: *const cuda.Driver) !?RecoverSsm {
        if (!wantedEnv()) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_lane.len == 0) return null;
        if ((try d.currentCapability()) != capability) return null;
        if (gdn.nk != 16 or gdn.nv != 32 or gdn.dk != 128 or gdn.dv != 128) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        const v15_opt = v15OptWanted(envSlice(v15_opt_env), envSlice(v15_master_env));
        const v16_opt = v16OptWanted(envSlice(v16_opt_env));
        const v161_64reg = v161Recover64RegWanted(envSlice(v161_recover_64reg_env));
        const v163_smem = v163RecoverSmemWanted(envSlice(v163_recover_smem_env));
        const v164_fast = v164RecoverFastWanted(envSlice(v164_recover_fast_env));
        const v24_norm_fuse = v24GdnNormFuseWanted(envSlice(v24_gdn_norm_fuse_env));
        const loadOpt = struct {
            fn get(m: cuda.Module, use_v164: bool, use_v163: bool, use_v161: bool, use_v16: bool, use_v15: bool, v164_sym: [:0]const u8, v163_sym: [:0]const u8, v161_sym: [:0]const u8, v16_sym: [:0]const u8, v15_sym: [:0]const u8, base_sym: [:0]const u8) ?cuda.Function {
                if (use_v164) {
                    if (m.function(v164_sym)) |f| return f else |_| {}
                }
                if (use_v163) {
                    if (m.function(v163_sym)) |f| return f else |_| {}
                }
                if (use_v161) {
                    if (m.function(v161_sym)) |f| return f else |_| {}
                }
                if (use_v16) {
                    if (m.function(v16_sym)) |f| return f else |_| {}
                }
                if (use_v15) {
                    if (m.function(v15_sym)) |f| return f else |_| {}
                }
                return m.function(base_sym) catch null;
            }
        }.get;
        return .{
            .mod = mod,
            .chain = mod.function("tf_thor_gdn_recover_chain_v32") catch return null,
            .lanes_front = mod.function("tf_thor_gdn_lanes_front_v32") catch return null,
            .lanes_chain = mod.function("tf_thor_gdn_recover_lanes_chain_v32") catch return null,
            .lanes_keep_shift = mod.function("tf_thor_gdn_lanes_keep_shift_v32") catch return null,
            .batch_u32_set = mod.function("tf_thor_batch_u32_set") catch return null,
            .batch_copy_u4 = mod.function("tf_thor_batch_copy_u4") catch return null,
            .lanes_front_dev = mod.function("tf_thor_gdn_lanes_front_dev_v32") catch null,
            .lanes_chain_dev = mod.function("tf_thor_gdn_recover_lanes_chain_dev_v32") catch null,
            .lanes_keep_shift_dev = mod.function("tf_thor_gdn_lanes_keep_shift_dev_v32") catch null,
            .batch_u32_set_dev = mod.function("tf_thor_batch_u32_set_dev") catch null,
            .batch_copy_u4_dev = mod.function("tf_thor_batch_copy_u4_dev") catch null,
            .batch_copy_bytes_dev = mod.function("tf_thor_batch_copy_bytes_dev") catch null,
            .chain_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_chain_v32_f16_v164", "tf_thor_gdn_recover_chain_v32_f16_v163", "tf_thor_gdn_recover_chain_v32_f16_v161", "tf_thor_gdn_recover_chain_v32_f16_v16", "tf_thor_gdn_recover_chain_v32_f16_v15", "tf_thor_gdn_recover_chain_v32_f16"),
            .lanes_chain_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_v32_f16_v164", "tf_thor_gdn_recover_lanes_chain_v32_f16_v163", "tf_thor_gdn_recover_lanes_chain_v32_f16_v161", "tf_thor_gdn_recover_lanes_chain_v32_f16_v16", "tf_thor_gdn_recover_lanes_chain_v32_f16_v15", "tf_thor_gdn_recover_lanes_chain_v32_f16"),
            .lanes_chain_dev_f16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v164", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15", "tf_thor_gdn_recover_lanes_chain_dev_v32_f16"),
            .chain_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_chain_v32_bf16_v164", "tf_thor_gdn_recover_chain_v32_bf16_v163", "tf_thor_gdn_recover_chain_v32_bf16_v161", "tf_thor_gdn_recover_chain_v32_bf16_v16", "tf_thor_gdn_recover_chain_v32_bf16_v15", "tf_thor_gdn_recover_chain_v32_bf16"),
            .lanes_chain_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_v32_bf16_v164", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v163", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v161", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v16", "tf_thor_gdn_recover_lanes_chain_v32_bf16_v15", "tf_thor_gdn_recover_lanes_chain_v32_bf16"),
            .lanes_chain_dev_bf16 = loadOpt(mod, v164_fast, v163_smem, v161_64reg, v16_opt, v15_opt, "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v164", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v163", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v161", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v16", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16_v15", "tf_thor_gdn_recover_lanes_chain_dev_v32_bf16"),
            .f32_to_f16 = mod.function("tf_thor_gdn_state_f32_to_f16") catch null,
            .f16_to_f32 = mod.function("tf_thor_gdn_state_f16_to_f32") catch null,
            .f32_to_bf16 = mod.function("tf_thor_gdn_state_f32_to_bf16") catch null,
            .bf16_to_f32 = mod.function("tf_thor_gdn_state_bf16_to_f32") catch null,
            .v16_opt = v16_opt,
            .v161_recover_64reg = v161_64reg,
            .v163_recover_smem = v163_smem,
            .v164_recover_fast = v164_fast,
            .lanes_front_keep_shift_dev_v16 = if (v16_opt) (mod.function("tf_thor_gdn_lanes_front_keep_shift_dev_v32_v16") catch null) else null,
            .gdn_norm_v16 = if (v16_opt) (mod.function("tf_thor_gdn_norm_v32_v16") catch null) else null,
            .gdn_norm_v16_mx8 = if (v16_opt) (mod.function("tf_thor_gdn_norm_v32_v16_mx8") catch null) else null,
            .v24_gdn_norm_fuse = v24_norm_fuse,
            .chain_norm_f16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_chain_norm_v32_f16_v24") catch null) else null,
            .lanes_chain_norm_f16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_lanes_chain_norm_v32_f16_v24") catch null) else null,
            .lanes_chain_dev_norm_f16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_lanes_chain_dev_norm_v32_f16_v24") catch null) else null,
            .chain_norm_bf16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_chain_norm_v32_bf16_v24") catch null) else null,
            .lanes_chain_norm_bf16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_lanes_chain_norm_v32_bf16_v24") catch null) else null,
            .lanes_chain_dev_norm_bf16 = if (v24_norm_fuse) (mod.function("tf_thor_gdn_recover_lanes_chain_dev_norm_v32_bf16_v24") catch null) else null,
            .tree_front = mod.function("tf_thor_gdn_tree_front_v32") catch null,
            .tree_verify_f32 = mod.function("tf_thor_gdn_tree_verify_v32_f32") catch null,
            .tree_verify_f16 = mod.function("tf_thor_gdn_tree_verify_v32_f16") catch null,
            .tree_verify_bf16 = mod.function("tf_thor_gdn_tree_verify_v32_bf16") catch null,
            .tree_commit_log_30l = mod.function("tf_thor_gdn_tree_commit_log_30l_v32") catch null,
            .tree_commit_front_1l = mod.function("tf_thor_gdn_tree_commit_front_1l_v32") catch null,
            .tree_shift_30l = mod.function("tf_thor_gdn_tree_shift_30l_v32") catch null,
            .ple_tree_conv = mod.function("tf_thor_ple_tree_conv") catch null,
            .ple_tree_shift_tail = mod.function("tf_thor_ple_tree_shift_tail") catch null,
            .attn_tree_prep_kv4 = mod.function("tf_thor_attn_tree_prep_kv4") catch null,
            .attn_tree_prep_kv4_paged = mod.function("tf_thor_attn_tree_prep_kv4_paged") catch null,
            .attn_tree_prep_bf16 = mod.function("tf_thor_attn_tree_prep_bf16") catch null,
            .attn_tree_prep_bf16_paged = mod.function("tf_thor_attn_tree_prep_bf16_paged") catch null,
            .attn_tree_qsa_build = mod.function("tf_thor_attn_tree_qsa_build") catch null,
            .attn_tree_qsa_build_paged = mod.function("tf_thor_attn_tree_qsa_build_paged") catch null,
            .attn_tree_compact_kv_10l = mod.function("tf_thor_attn_tree_compact_kv_10l") catch null,
            .store_above = commitFromEnvV16(envSlice(v15_store_above_env), envSlice(commit_env), v16_opt or v161_64reg or v163_smem or v164_fast),
        };
    }

    pub fn supportsFmt(r: RecoverSsm, fmt: GdnStateFmt) bool {
        return switch (fmt) {
            .f32 => true,
            .f16 => r.chain_f16 != null and r.lanes_chain_f16 != null and r.lanes_chain_dev_f16 != null and r.f32_to_f16 != null and r.f16_to_f32 != null,
            .bf16 => r.chain_bf16 != null and r.lanes_chain_bf16 != null and r.lanes_chain_dev_bf16 != null and r.f32_to_bf16 != null and r.bf16_to_f32 != null,
        };
    }

    pub fn convertF32ToCompact(r: RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_f32: u64, dst_compact: u64, n_elems: usize) !void {
        if (fmt == .f32 or n_elems == 0) return;
        const f = switch (fmt) {
            .f16 => r.f32_to_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.f32_to_bf16 orelse return error.OptionNotBuilt,
            .f32 => return,
        };
        var a: cuda.Args = .{};
        a.add(src_f32);
        a.add(dst_compact);
        a.add(cint(n_elems));
        const n4 = (n_elems + 3) / 4;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(@min((n4 + 255) / 256, 1024)) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn convertCompactToF32(r: RecoverSsm, stream: cuda.Stream, fmt: GdnStateFmt, src_compact: u64, dst_f32: u64, n_elems: usize) !void {
        if (fmt == .f32 or n_elems == 0) return;
        const f = switch (fmt) {
            .f16 => r.f16_to_f32 orelse return error.OptionNotBuilt,
            .bf16 => r.bf16_to_f32 orelse return error.OptionNotBuilt,
            .f32 => return,
        };
        var a: cuda.Args = .{};
        a.add(src_compact);
        a.add(dst_f32);
        a.add(cint(n_elems));
        const n4 = (n_elems + 3) / 4;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(@min((n4 + 255) / 256, 1024)) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn unload(r: *RecoverSsm) void {
        r.mod.unload();
    }

    /// Read-only verify recurrence on committed state + periodic in-place commit (ZERO state_out write).
    pub fn soloChain(r: RecoverSsm, stream: cuda.Stream, gq: u64, log: u64, ctl: u64, state: u64, rows: usize, ys: u64) !void {
        return r.soloChainFmt(stream, gq, log, ctl, state, rows, ys, .f32);
    }

    pub const FusedNormOut = struct {
        proj: u64,
        norm_w: u64,
        eps: f32,
        out: u64,
        xs: u64,
    };

    pub fn canFuseNorm(r: RecoverSsm, fmt: GdnStateFmt) bool {
        if (!r.v24_gdn_norm_fuse) return false;
        if (cuda.thor_lane.v165DecodePrequantOn()) return false;
        return switch (fmt) {
            .f16 => r.chain_norm_f16 != null and r.lanes_chain_norm_f16 != null and r.lanes_chain_dev_norm_f16 != null,
            .bf16 => r.chain_norm_bf16 != null and r.lanes_chain_norm_bf16 != null and r.lanes_chain_dev_norm_bf16 != null,
            .f32 => false,
        };
    }

    pub fn soloChainFmtFusedNorm(r: RecoverSsm, stream: cuda.Stream, gq: u64, log: u64, ctl: u64, state: u64, rows: usize, fmt: GdnStateFmt, fn_out: FusedNormOut) !void {
        const f = switch (fmt) {
            .f16 => r.chain_norm_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.chain_norm_bf16 orelse return error.OptionNotBuilt,
            .f32 => return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        a.add(gq);
        a.add(log);
        a.add(ctl);
        a.add(cint(parts.late_rows));
        a.add(@as(c_int, @intCast(r.store_above)));
        a.add(state);
        a.add(cint(rows));
        a.add(fn_out.proj);
        a.add(fn_out.norm_w);
        a.add(fn_out.eps);
        a.add(fn_out.out);
        a.add(fn_out.xs);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, stream, &a);
    }

    pub fn lanesChainFmtFusedNorm(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, t: RecoverLanes, fmt: GdnStateFmt, fn_out: FusedNormOut) !void {
        const f = switch (fmt) {
            .f16 => r.lanes_chain_norm_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_norm_bf16 orelse return error.OptionNotBuilt,
            .f32 => return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(t);
        c.add(fn_out.proj);
        c.add(fn_out.norm_w);
        c.add(fn_out.eps);
        c.add(fn_out.out);
        c.add(fn_out.xs);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = 1, .z = @intCast(t.n) }, .block = .{ .x = 1024 } }, stream, &c);
    }

    pub fn lanesChainDevFmtFusedNorm(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, n_lanes: usize, dev_ptr: u64, fmt: GdnStateFmt, fn_out: FusedNormOut) !void {
        const f = switch (fmt) {
            .f16 => r.lanes_chain_dev_norm_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_dev_norm_bf16 orelse return error.OptionNotBuilt,
            .f32 => return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(dev_ptr);
        c.add(fn_out.proj);
        c.add(fn_out.norm_w);
        c.add(fn_out.eps);
        c.add(fn_out.out);
        c.add(fn_out.xs);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = 1, .z = @intCast(n_lanes) }, .block = .{ .x = 1024 } }, stream, &c);
    }

    pub fn soloChainFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, log: u64, ctl: u64, state: u64, rows: usize, ys: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.chain,
            .f16 => r.chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.chain_bf16 orelse return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        a.add(gq);
        a.add(log);
        a.add(ctl);
        a.add(cint(parts.late_rows));
        a.add(@as(c_int, @intCast(r.store_above)));
        a.add(state);
        a.add(cint(rows));
        a.add(ys);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// Explicit flushLate: commit all pending journal rows in-place into state (rows == 0).
    pub fn flush(r: RecoverSsm, stream: cuda.Stream, log: u64, ctl: u64, state: u64) !void {
        return r.flushFmt(stream, log, ctl, state, .f32);
    }

    pub fn flushFmt(r: RecoverSsm, stream: cuda.Stream, log: u64, ctl: u64, state: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.chain,
            .f16 => r.chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.chain_bf16 orelse return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        a.add(@as(u64, 0));
        a.add(log);
        a.add(ctl);
        a.add(cint(parts.late_rows));
        a.add(cint(parts.late_rows));
        a.add(state);
        a.add(@as(c_int, 0));
        a.add(@as(u64, 0));
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// Fused keep_hist + compact conv_dim keep_proj + in-place conv shift for one lane (1 launch).
    pub fn keepShiftSolo(r: RecoverSsm, stream: cuda.Stream, proj: u64, conv: u64, keep_proj: u64, keep_hist: u64, rows: usize) !void {
        var t: KeepShiftLanes = .{ .n = 1 };
        t.l[0] = .{ .proj = proj, .conv = conv, .keep_proj = keep_proj, .keep_hist = keep_hist, .rows = @intCast(rows) };
        try r.lanesKeepShift(stream, t);
    }

    /// Shared-round 64-lane DeltaNet front (conv + silu + l2norm + gate/beta) for Plain & RecoverSSM in 1 launch.
    pub fn lanesFront(r: RecoverSsm, stream: cuda.Stream, cw: u64, a_log: u64, dt: u64, gq: u64, gk: u64, gv: u64, ggb: u64, widest: usize, t: FrontLanes) !void {
        var f: cuda.Args = .{};
        f.add(cw);
        f.add(a_log);
        f.add(dt);
        f.add(gq);
        f.add(gk);
        f.add(gv);
        f.add(ggb);
        f.add(cint(parts.late_rows));
        f.add(t);
        try cuda.launch.launch(r.lanes_front, .{ .grid = .{ .x = @intCast(widest), .y = gdn.nk + gdn.nv, .z = @intCast(t.n) }, .block = .{ .x = 128 } }, stream, &f);
    }

    /// Shared-round RecoverSSM/Plain recurrence across up to 64 lanes in 1 launch (ZERO state_out writes).
    pub fn lanesChain(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, t: RecoverLanes) !void {
        return r.lanesChainFmt(stream, gq, gk, gv, ggb, ys, t, .f32);
    }

    pub fn lanesChainFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, t: RecoverLanes, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.lanes_chain,
            .f16 => r.lanes_chain_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_bf16 orelse return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(ys);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(t);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = @intCast(t.n) }, .block = .{ .x = 128 } }, stream, &c);
    }

    /// Shared-round fused keep_hist + compact conv_dim keep_proj + conv shift across up to 64 lanes in 1 launch.
    pub fn lanesKeepShift(r: RecoverSsm, stream: cuda.Stream, t: KeepShiftLanes) !void {
        var a: cuda.Args = .{};
        a.add(t);
        // C_U4 = conv_dim / 8 = 8192 / 8 = 1024; 4 blocks x 256 threads = 1024 threads exact.
        try cuda.launch.launch(r.lanes_keep_shift, .{ .grid = .{ .x = @intCast(cdiv(gdn.conv_dim / 8, 256)), .y = @intCast(t.n) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// Batched u32 ctl updates for up to 128 lanes in 1 launch (replaces C x cuMemsetD32Async).
    pub fn batchSetU32(r: RecoverSsm, stream: cuda.Stream, b: U32SetBatch) !void {
        if (b.n <= 0) return;
        var a: cuda.Args = .{};
        a.add(b);
        try cuda.launch.launch(r.batch_u32_set, .{ .grid = .{ .x = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// Batched 16-byte device-to-device copies for up to 16 lanes in 1 launch (replaces C x cuMemcpyDtoDAsync).
    pub fn batchCopyU4(r: RecoverSsm, stream: cuda.Stream, b: CopyU4Batch) !void {
        if (b.n <= 0) return;
        var max_u4: usize = 0;
        for (b.item[0..@intCast(b.n)]) |it| max_u4 = @max(max_u4, @as(usize, @intCast(it.n_u4)));
        if (max_u4 == 0) return;
        const bx = @min(@as(usize, 64), cdiv(max_u4, 256));
        var a: cuda.Args = .{};
        a.add(b);
        try cuda.launch.launch(r.batch_copy_u4, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(b.n) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn lanesFrontDev(r: RecoverSsm, stream: cuda.Stream, cw: u64, a_log: u64, dt: u64, gq: u64, gk: u64, gv: u64, ggb: u64, widest: usize, n_lanes: usize, dev_ptr: u64) !void {
        var f: cuda.Args = .{};
        f.add(cw);
        f.add(a_log);
        f.add(dt);
        f.add(gq);
        f.add(gk);
        f.add(gv);
        f.add(ggb);
        f.add(cint(parts.late_rows));
        f.add(dev_ptr);
        try cuda.launch.launch(r.lanes_front_dev.?, .{ .grid = .{ .x = @intCast(widest), .y = gdn.nk + gdn.nv, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, stream, &f);
    }

    pub fn lanesChainDev(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, n_lanes: usize, dev_ptr: u64) !void {
        return r.lanesChainDevFmt(stream, gq, gk, gv, ggb, ys, n_lanes, dev_ptr, .f32);
    }

    pub fn lanesChainDevFmt(r: RecoverSsm, stream: cuda.Stream, gq: u64, gk: u64, gv: u64, ggb: u64, ys: u64, n_lanes: usize, dev_ptr: u64, fmt: GdnStateFmt) !void {
        const f = switch (fmt) {
            .f32 => r.lanes_chain_dev orelse return error.OptionNotBuilt,
            .f16 => r.lanes_chain_dev_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.lanes_chain_dev_bf16 orelse return error.OptionNotBuilt,
        };
        var c: cuda.Args = .{};
        c.add(gq);
        c.add(gk);
        c.add(gv);
        c.add(ggb);
        c.add(ys);
        c.add(cint(parts.late_rows));
        c.add(@as(c_int, @intCast(r.store_above)));
        c.add(dev_ptr);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, stream, &c);
    }

    pub fn lanesKeepShiftDev(r: RecoverSsm, stream: cuda.Stream, n_lanes: usize, dev_ptr: u64) !void {
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.lanes_keep_shift_dev.?, .{ .grid = .{ .x = @intCast(cdiv(gdn.conv_dim / 8, 256)), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn batchCopyU4Dev(r: RecoverSsm, stream: cuda.Stream, dev_ptr: u64, max_u4: usize, n_lanes: usize) !void {
        if (max_u4 == 0 or n_lanes == 0) return;
        const bx = @min(@as(usize, 64), cdiv(max_u4, 256));
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.batch_copy_u4_dev.?, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    pub fn batchCopyBytesDev(r: RecoverSsm, stream: cuda.Stream, dev_ptr: u64, max_bytes: usize, n_lanes: usize) !void {
        if (max_bytes == 0 or n_lanes == 0) return;
        const bx = @min(@as(usize, 128), cdiv((max_bytes + 15) / 16, 256));
        var a: cuda.Args = .{};
        a.add(dev_ptr);
        try cuda.launch.launch(r.batch_copy_bytes_dev.?, .{ .grid = .{ .x = @intCast(bx), .y = @intCast(n_lanes) }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V16-C2 fused `gdn_lanes_front` + `gdn_lanes_keep_shift` (1 launch, reads conv/proj/cw once per channel).
    pub fn lanesFrontKeepShiftDevV16(
        r: RecoverSsm,
        stream: cuda.Stream,
        cw: u64,
        a_log: u64,
        dt: u64,
        gq: u64,
        gk: u64,
        gv: u64,
        ggb: u64,
        n_lanes: usize,
        front_dev_ptr: u64,
        keep_dev_ptr: u64,
    ) !void {
        const f = r.lanes_front_keep_shift_dev_v16 orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(cw);
        a.add(a_log);
        a.add(dt);
        a.add(gq);
        a.add(gk);
        a.add(gv);
        a.add(ggb);
        a.add(cint(parts.late_rows));
        a.add(front_dev_ptr);
        a.add(keep_dev_ptr);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nk + gdn.nv, .y = @intCast(n_lanes), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V16-C2 barrier-free warp-only `gdn_norm` (0 B SMEM, 0 __syncthreads(), 4x fewer CTAs, bit-exact `out` & `xs`).
    /// Under `TF_THOR_V165_DECODE_PREQUANT=1`, dual-emits MXFP8 `(out_q, out_sf)` into `thor_lane.PrequantPool` for `out_proj`.
    pub fn gdnNormV16(
        r: RecoverSsm,
        stream: cuda.Stream,
        ys: u64,
        proj: u64,
        norm_w: u64,
        eps_val: f32,
        out: u64,
        xs: u64,
        rows: usize,
    ) !void {
        if (rows == 0) return;
        if (r.gdn_norm_v16_mx8) |f_mx8| {
            if (cuda.thor_lane.v165DecodePrequantOn()) {
                if (cuda.thor_lane.tryAcquireGdnOutProjMxfp8(stream, rows)) |sl| {
                    var aq: cuda.Args = .{};
                    aq.add(ys);
                    aq.add(proj);
                    aq.add(norm_w);
                    aq.add(eps_val);
                    aq.add(out);
                    aq.add(xs);
                    aq.add(sl.x_q);
                    aq.add(sl.x_sf);
                    aq.add(cint(rows));
                    try cuda.launch.launch(f_mx8, .{ .grid = .{ .x = @intCast(cdiv(sl.rp_m * gdn.nv, 4)), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &aq);
                    cuda.thor_lane.publishPrequantGlobal(stream, out, gdn.value_dim, rows, gdn.value_dim, sl.x_q, sl.x_sf, .mx8, 1);
                    return;
                }
            }
        }
        const f = r.gdn_norm_v16 orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(ys);
        a.add(proj);
        a.add(norm_w);
        a.add(eps_val);
        a.add(out);
        a.add(xs);
        a.add(cint(rows));
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(rows * gdn.nv, 4)), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn supportsTree(r: RecoverSsm, fmt: GdnStateFmt, kv_nvfp4: bool, paged: bool) bool {
        const verify_ok = switch (fmt) {
            .f32 => r.tree_verify_f32 != null,
            .f16 => r.tree_verify_f16 != null,
            .bf16 => r.tree_verify_bf16 != null,
        };
        const prep_ok = if (kv_nvfp4)
            (if (paged) r.attn_tree_prep_kv4_paged != null else r.attn_tree_prep_kv4 != null)
        else
            (if (paged) r.attn_tree_prep_bf16_paged != null else r.attn_tree_prep_bf16 != null);
        const qsa_ok = if (paged) r.attn_tree_qsa_build_paged != null else r.attn_tree_qsa_build != null;
        return r.tree_front != null and verify_ok and
            r.tree_commit_log_30l != null and r.tree_commit_front_1l != null and r.tree_shift_30l != null and
            r.ple_tree_conv != null and r.ple_tree_shift_tail != null and
            prep_ok and qsa_ok and r.attn_tree_compact_kv_10l != null;
    }

    /// V24-W3: Bit-exact parent-indexed 4-tap conv1d + SiLU + L2-norm + gate/beta for M<=16 tree nodes.
    pub fn treeFront(
        r: RecoverSsm,
        stream: cuda.Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        gq: u64,
        gk: u64,
        gv: u64,
        ggb: u64,
        plan: TreeConvPlan,
    ) !void {
        if (plan.rows <= 0) return;
        const f = r.tree_front orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, conv, cw, a_log, dt, gq, gk, gv, ggb }) |p| a.add(p);
        a.add(plan);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = gdn.nk + gdn.nv, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V24-W3: Read-only bit-exact Heavy-Child-Last DFS DeltaNet tree verify (ZERO state mutation).
    pub fn treeVerifyFmt(
        r: RecoverSsm,
        stream: cuda.Stream,
        gq: u64,
        gk: u64,
        gv: u64,
        ggb: u64,
        log: u64,
        ctl: u64,
        state: u64,
        plan: TreeDfsPlan,
        ys: u64,
        fmt: GdnStateFmt,
    ) !void {
        if (plan.rows <= 0) return;
        const f = switch (fmt) {
            .f32 => r.tree_verify_f32 orelse return error.OptionNotBuilt,
            .f16 => r.tree_verify_f16 orelse return error.OptionNotBuilt,
            .bf16 => r.tree_verify_bf16 orelse return error.OptionNotBuilt,
        };
        var a: cuda.Args = .{};
        for ([_]u64{ gq, gk, gv, ggb, log, ctl }) |p| a.add(p);
        a.add(cint(parts.late_rows));
        a.add(state);
        a.add(plan);
        a.add(ys);
        try cuda.launch.launch(f, .{ .grid = .{ .x = gdn.nv, .y = gdn.dv / 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V24-W3: Batched 30L winning-path journal append (1 launch for all GDN layers).
    pub fn treeCommitLog30L(r: RecoverSsm, stream: cuda.Stream, batch: TreeCommitBatch, path: TreePathPlan) !void {
        if (batch.n_layers <= 0 or path.kept <= 0) return;
        const f = r.tree_commit_log_30l orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(batch);
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(path.kept), .y = gdn.nk + gdn.nv, .z = @intCast(batch.n_layers) }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V24-W3: Single-layer winning-path front (fallback when RecoverSSM ring journal `d.log == null`).
    pub fn treeCommitFront1L(
        r: RecoverSsm,
        stream: cuda.Stream,
        proj: u64,
        conv: u64,
        cw: u64,
        a_log: u64,
        dt: u64,
        gq: u64,
        gk: u64,
        gv: u64,
        ggb: u64,
        path: TreePathPlan,
    ) !void {
        if (path.kept <= 0) return;
        const f = r.tree_commit_front_1l orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, conv, cw, a_log, dt, gq, gk, gv, ggb }) |p| a.add(p);
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(path.kept), .y = gdn.nk + gdn.nv, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V24-W3: Batched 30L winning-path 3-tap conv_state shift (1 launch for all GDN layers).
    pub fn treeShift30L(r: RecoverSsm, stream: cuda.Stream, batch: TreeShiftBatch, path: TreePathPlan) !void {
        if (batch.n_layers <= 0 or path.kept <= 0) return;
        const f = r.tree_shift_30l orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(batch);
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(gdn.conv_dim, 256)), .y = @intCast(batch.n_layers), .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V24-W3: Read-only parent-indexed 4-tap dilation-3 PLE conv + H residual add + nrow save.
    pub fn pleTreeConv(
        r: RecoverSsm,
        stream: cuda.Stream,
        gated: u64,
        pss: u64,
        nc: u64,
        tail: u64,
        cw: u64,
        h: u64,
        hout: u64,
        nrow: u64,
        eps_val: f32,
        d: usize,
        s_cnt: usize,
        plan: TreeConvPlan,
    ) !void {
        if (plan.rows <= 0) return;
        const f = r.ple_tree_conv orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ gated, pss, nc, tail, cw, h, hout, nrow }) |p| a.add(p);
        a.add(eps_val);
        a.add(cint(d));
        a.add(cint(s_cnt));
        a.add(plan);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = @intCast(cdiv(d * s_cnt, 256)), .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V24-W3: Commit winning-path rows into Layer-1 9-tap PLE tail buffer.
    pub fn pleTreeShiftTail(r: RecoverSsm, stream: cuda.Stream, tail: u64, nrow: u64, wide_dim: usize, path: TreePathPlan) !void {
        if (path.kept <= 0) return;
        const f = r.ple_tree_shift_tail orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(tail);
        a.add(nrow);
        a.add(cint(wide_dim));
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(wide_dim, 256)), .y = 1, .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V24-W3: RoPE at `base_pos + depths[r]` + NVFP4 KV / BF16 IKC staging at `base_pos + r`.
    pub fn attnTreePrepKv4(
        r: RecoverSsm,
        stream: cuda.Stream,
        p: u64,
        qw: u64,
        kw: u64,
        iw: u64,
        inv: u64,
        q: u64,
        kc: u64,
        vc: u64,
        iq: u64,
        ikc: u64,
        eps_val: f32,
        pw: usize,
        nq: usize,
        nkv: usize,
        ni: usize,
        ihd: usize,
        half_d: usize,
        plan: TreeAttnPlan,
        pg: Pg,
    ) !void {
        if (plan.rows <= 0) return;
        const paged = pg.pt != 0;
        const f = (if (paged) r.attn_tree_prep_kv4_paged else r.attn_tree_prep_kv4) orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ p, qw, kw, iw, inv, q, kc, vc, iq, ikc }) |ptr| a.add(ptr);
        a.add(eps_val);
        for ([_]usize{ pw, nq, nkv, ni, ihd, half_d }) |v| a.add(cint(v));
        a.add(plan);
        if (paged) a.add(pg);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(@intCast(plan.rows), 4)), .y = @intCast(nq + nkv + ni + 1), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// V24-W3: RoPE at `base_pos + depths[r]` + BF16 KV / IKC staging at `base_pos + r`.
    pub fn attnTreePrepBf16(
        r: RecoverSsm,
        stream: cuda.Stream,
        p: u64,
        qw: u64,
        kw: u64,
        iw: u64,
        inv: u64,
        q: u64,
        kc: u64,
        vc: u64,
        iq: u64,
        ikc: u64,
        eps_val: f32,
        pw: usize,
        nq: usize,
        nkv: usize,
        ni: usize,
        ihd: usize,
        half_d: usize,
        plan: TreeAttnPlan,
        pg: Pg,
    ) !void {
        if (plan.rows <= 0) return;
        const paged = pg.pt != 0;
        const f = (if (paged) r.attn_tree_prep_bf16_paged else r.attn_tree_prep_bf16) orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ p, qw, kw, iw, inv, q, kc, vc, iq, ikc }) |ptr| a.add(ptr);
        a.add(eps_val);
        for ([_]usize{ pw, nq, nkv, ni, ihd, half_d }) |v| a.add(cint(v));
        a.add(plan);
        if (paged) a.add(pg);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = @intCast(nq + nkv + ni + 1), .z = 1 }, .block = .{ .x = 256 } }, stream, &a);
    }

    /// V24-W3: Build exact per-node ancestor-only key index list `IDS[r * idw + ..]`, `NKR[r]`, `SPR[r] = 1`
    /// for both dense (`<= 2051` keys) and sparse Top-512 QSA (up to 1M tokens) with zero sibling bleed.
    pub fn attnTreeQsaBuild(
        r: RecoverSsm,
        stream: cuda.Stream,
        iq: u64,
        ikc: u64,
        ik_w: u64,
        inv: u64,
        sc: u64,
        ids: u64,
        nkr: u64,
        spr: u64,
        eps_val: f32,
        nb: usize,
        idw_v: usize,
        top_v: usize,
        ratio_v: usize,
        hi: usize,
        di: usize,
        half_d: usize,
        plan: TreeAttnPlan,
        pg: Pg,
    ) !void {
        if (plan.rows <= 0) return;
        const paged = pg.pt != 0;
        const f = (if (paged) r.attn_tree_qsa_build_paged else r.attn_tree_qsa_build) orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        for ([_]u64{ iq, ikc, ik_w, inv, sc, ids, nkr, spr }) |ptr| a.add(ptr);
        a.add(eps_val);
        for ([_]usize{ nb, idw_v, top_v, ratio_v, hi, di, half_d }) |v| a.add(cint(v));
        a.add(plan);
        if (paged) a.add(pg);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(plan.rows), .y = 1, .z = 1 }, .block = .{ .x = 1024 } }, stream, &a);
    }

    /// V24-W3: In-place ascending compaction of winning-path `KC/VC/IKC` across all 10 DSA layers in 1 launch.
    pub fn attnTreeCompactKv10L(r: RecoverSsm, stream: cuda.Stream, batch: TreeKvCompactBatch, path: TreePathPlan) !void {
        if (batch.n_layers <= 0 or path.kept <= 0) return;
        const f = r.attn_tree_compact_kv_10l orelse return error.OptionNotBuilt;
        var a: cuda.Args = .{};
        a.add(batch);
        a.add(path);
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(batch.n_layers), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }
};

/// Batched pre-window setup for verifyMany: settle, flush if full, then emit ctl words & tail saves in <= 2 launches.
pub fn prepareVerifyMany(o: anytype, seqs: anytype, ds: anytype, idss: []const []const u32, wins: anytype) !void {
    const st = o.e.stream.*;
    const rec = o.e.batch_k.gdn_recover;
    const batch_ok = rec != null and seqs.len <= max_lanes;
    var ctls: U32SetBatch = .{};
    var tails: CopyU4Batch = .{};
    const tail_bytes = wt.ple_tail_n * wt.wide * 2;
    for (seqs, ds, idss, wins) |seq, d, ids, *w| {
        const n = ids.len;
        d.settle(seq);
        var keeps = false;
        if (d.log == null) {
            keeps = n > 1;
        } else {
            if (d.pending + n > parts.late_rows) try o.flushLate(seq, d);
            keeps = !(n == 1 and d.pending == 0);
            if (keeps) {
                const word = d.log_first | (d.pending << 16);
                if (batch_ok) {
                    ctls.item[@intCast(ctls.n)] = .{ .dst = d.log.?.ptr, .val = word };
                    ctls.n += 1;
                } else {
                    try st.d.check(st.d.api.cuMemsetD32Async(d.log.?.ptr, word, 1, st.handle), "cuMemsetD32Async");
                }
            }
        }
        d.fed0 = seq.fed;
        d.rows = n;
        d.history = seq.history;
        @memcpy(d.ids[0..n], ids);
        if (keeps) {
            const dst = d.saved.ptr + d.layout.tail_at;
            const src = seq.tail.ptr;
            if (batch_ok and ((dst | src | tail_bytes) & 15) == 0) {
                tails.item[@intCast(tails.n)] = .{ .dst = dst, .src = src, .n_u4 = @intCast(tail_bytes / 16) };
                tails.n += 1;
            } else {
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, tail_bytes, st.handle), "cuMemcpyDtoDAsync");
            }
        }
        const skip_l = d.skip_logits;
        d.skip_logits = false;
        w.* = .{ .seq = seq, .ids = ids, .keep = if (keeps) &d.keep else null, .streams = d.streams.ptr, .logits = if (skip_l) 0 else d.logits.ptr, .head_k = d.head_k };
    }
    if (rec) |r| {
        if (ctls.n > 0) try r.batchSetU32(st, ctls);
        if (tails.n > 0) try r.batchCopyU4(st, tails);
    }
}

/// Batched post-window ple_nrow save for verifyMany in 1 launch (replaces C x cuMemcpyDtoDAsync).
pub fn finishVerifyMany(o: anytype, ds: anytype, idss: []const []const u32, wins: anytype) !void {
    const st = o.e.stream.*;
    const rec = o.e.batch_k.gdn_recover;
    const batch_ok = rec != null and ds.len <= max_lanes;
    var nrows: CopyU4Batch = .{};
    const ple_nrow = o.e.batch_s.?.ple_nrow;
    var row0: usize = 0;
    for (ds, idss, wins) |d, ids, w| {
        const keeps = w.keep != null;
        if (keeps) {
            const dst = d.saved.ptr + d.layout.nrow_at;
            const src = ple_nrow + row0 * wt.wide * 2;
            const bytes = ids.len * wt.wide * 2;
            if (batch_ok and ((dst | src | bytes) & 15) == 0) {
                nrows.item[@intCast(nrows.n)] = .{ .dst = dst, .src = src, .n_u4 = @intCast(bytes / 16) };
                nrows.n += 1;
            } else {
                try st.d.check(st.d.api.cuMemcpyDtoDAsync_v2(dst, src, bytes, st.handle), "cuMemcpyDtoDAsync");
            }
        }
        d.open = keeps;
        row0 += ids.len;
    }
    if (rec) |r| {
        if (nrows.n > 0) try r.batchCopyU4(st, nrows);
    }
}

test "TF_THOR_GDN_RECOVER_SSM policy and commit threshold clamping" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(wanted("true"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!wanted("false"));
    try std.testing.expectEqual(default_commit, commitFrom(null));
    try std.testing.expectEqual(@as(u32, 1), commitFrom("0"));
    try std.testing.expectEqual(@as(u32, 20), commitFrom("20"));
    try std.testing.expectEqual(@as(u32, 40), commitFrom("999"));
    try std.testing.expectEqual(default_commit, commitFrom("bogus"));
    // V15-C4 opt flag + store_above override
    try std.testing.expect(!v15OptWanted(null, null));
    try std.testing.expect(v15OptWanted("1", null));
    try std.testing.expect(v15OptWanted(null, "1"));
    try std.testing.expect(!v15OptWanted("0", "1"));
    try std.testing.expectEqual(@as(u32, 16), commitFromEnv("16", "4"));
    try std.testing.expectEqual(@as(u32, 8), commitFromEnv(null, "8"));
    try std.testing.expectEqual(@as(u32, 40), commitFromEnv("999", "4"));
}

test "RecoverSSM ring journal accounting matches exact token count across mixed full and partial accepts" {
    const late_rows: u32 = @intCast(parts.late_rows);
    const store_above: u32 = 12;
    var committed: u32 = 0;
    var log_first: u32 = 0;
    var pending: u32 = 0;
    const accepts = [_]u32{ 8, 5, 3, 8, 1, 7, 2, 8, 4, 6, 1, 1, 8, 3, 5, 8, 7 };
    var total_tokens: u32 = 0;
    for (accepts) |keep| {
        // Before verify of window size 8: flush if pending + 8 > late_rows
        if (pending + 8 > late_rows) {
            committed += pending;
            log_first = 0;
            pending = 0;
        }
        // During verify: if pending > store_above, kernel commits all pending rows in-place at p == pending.
        const kernel_committed = pending > store_above;
        if (kernel_committed) committed += pending;
        // Post-round settle (keep == 8) or rollback (keep < 8): identical ring update!
        if (pending > store_above) {
            log_first = (log_first + pending) % late_rows;
            pending = keep;
        } else {
            pending += keep;
        }
        total_tokens += keep;
        try std.testing.expectEqual(total_tokens, committed + pending);
        try std.testing.expect(pending <= store_above + 8);
    }
    // Final flushLate commits all remaining pending rows.
    committed += pending;
    pending = 0;
    try std.testing.expectEqual(total_tokens, committed);
}

test "V16-C2 RecoverSSM opt-in policy and STORE_ABOVE=2 default journal ring bounds across depth=3..6 and depth=15" {
    const t = std.testing;
    // Default OFF preserves exact V15.1 commit=4; V16-C2 ON defaults cleanly to STORE_ABOVE=2 (no silent regression!).
    try t.expect(!v16OptWanted(null));
    try t.expect(!v16OptWanted("0"));
    try t.expect(!v16OptWanted("false"));
    try t.expect(v16OptWanted("1"));
    try t.expect(v16OptWanted("true"));
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, true));
    try t.expectEqual(@as(u32, 8), commitFromEnvV16("8", null, true));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16("2", "4", false));
    try t.expectEqual(@as(u32, 10), commitFromEnvV16(null, "10", true));

    // Exact ring bounds proof for STORE_ABOVE=2 across depth=3..6 (window n=4..7) and solo depth=15 (n=16):
    // late_rows = 48 => np + n <= store_above + 2*n <= 48 holds with ZERO flushes and ZERO ring overlap!
    const late_rows: u32 = @intCast(parts.late_rows);
    try t.expectEqual(@as(u32, 48), late_rows);
    for ([_]u32{ 4, 5, 6, 7, 16 }) |win_n| {
        try t.expect(journalWindowFitsNoFlush(2, win_n));
        var committed: u32 = 0;
        var log_first: u32 = 0;
        var pending: u32 = 0;
        var total_tokens: u32 = 0;
        var flushes: u32 = 0;
        var max_occ: u32 = 0;
        for (0..64) |step| {
            const keep: u32 = @intCast((step % win_n) + 1);
            if (pending + win_n > late_rows) {
                committed += pending;
                log_first = 0;
                pending = 0;
                flushes += 1;
            }
            const occ = pending + win_n;
            max_occ = @max(max_occ, occ);
            // Prove every slot accessed in Phase 1 [first .. first+pending) and Phase 2 [first+pending .. first+pending+win_n)
            // is strictly distinct modulo late_rows (no write-over-unread-read hazard).
            try t.expect(occ <= late_rows);
            if (pending > 2) {
                committed += pending;
                log_first = (log_first + pending) % late_rows;
                pending = keep;
            } else {
                pending += keep;
            }
            total_tokens += keep;
            try t.expectEqual(total_tokens, committed + pending);
        }
        try t.expectEqual(@as(u32, 0), flushes);
        try t.expect(max_occ <= journalMaxOccupancy(2, win_n));
    }
}

test "V16.1-L4 TF_THOR_V161_RECOVER_64REG opt-in policy, _v161 symbol selection, and STORE_ABOVE=2 preservation" {
    const t = std.testing;
    // Strict OFF invariance: unset/0/false keeps base/v15/v16 selection and commit=4 default untouched.
    try t.expect(!v161Recover64RegWanted(null));
    try t.expect(!v161Recover64RegWanted("0"));
    try t.expect(!v161Recover64RegWanted("false"));
    try t.expect(v161Recover64RegWanted("1"));
    try t.expect(v161Recover64RegWanted("true"));
    try t.expect(v161Recover64RegWanted("on"));

    // Symbol priority: v161 > v16 > v15 > base (leaves _v16 untouched for 1-flag A/B).
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolFor(false, false, false, s161, s16, s15, sbase));
    try t.expectEqualStrings(s15, chainSymbolFor(false, false, true, s161, s16, s15, sbase));
    try t.expectEqualStrings(s16, chainSymbolFor(false, true, true, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolFor(true, false, false, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolFor(true, true, true, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V161_RECOVER_64REG=1 (standalone or with v16_opt),
    // while OFF stays commit=4 and explicit overrides always win.
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, false or v161Recover64RegWanted("1")));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, true or v161Recover64RegWanted("1")));
    try t.expectEqual(@as(u32, 6), commitFromEnvV16("6", null, v161Recover64RegWanted("1")));
    try t.expect(journalWindowFitsNoFlush(2, 16));
}

test "V16.3-L2c TF_THOR_V163_RECOVER_SMEM opt-in policy, _v163 symbol priority, STORE_ABOVE=2, and 0-conflict SMEM bijection" {
    const t = std.testing;
    // Strict default-OFF invariance: unset/0/false keeps V16.1/V16.2 untouched.
    try t.expect(!v163RecoverSmemWanted(null));
    try t.expect(!v163RecoverSmemWanted("0"));
    try t.expect(!v163RecoverSmemWanted("false"));
    try t.expect(v163RecoverSmemWanted("1"));
    try t.expect(v163RecoverSmemWanted("true"));
    try t.expect(v163RecoverSmemWanted("on"));

    // Symbol priority: v163 > v161 > v16 > v15 > base.
    const s163 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163";
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolForV163(false, false, false, false, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s161, chainSymbolForV163(false, true, true, true, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV163(true, false, false, false, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV163(true, true, true, true, s163, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V163_RECOVER_SMEM=1 (standalone or combined).
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, v163RecoverSmemWanted("1")));
    try t.expectEqual(@as(u32, 8), commitFromEnvV16("8", null, v163RecoverSmemWanted("1")));

    // Mathematical proof of `gdn_v163_f4_wr` bijection on [0..31], exact element mapping for k0..k3/q0..q3,
    // and 0-way SMEM bank conflicts across every 8-thread 128-bit store & load group (8 * 4 banks = 32 distinct banks).
    const wr = struct {
        fn map(w: usize) usize {
            return (w & 16) | ((w & 1) << 3) | (((w >> 1) & 7) ^ ((w & 1) << 2));
        }
    }.map;
    var seen: [32]bool = @splat(false);
    for (0..32) |w| {
        const idx = wr(w);
        try t.expect(!seen[idx]);
        seen[idx] = true;
    }
    // Check exact k0/k1/k2/k3 logical-to-swizzled correspondence for every qlane in 0..7.
    for (0..8) |ql| {
        try t.expectEqual(ql, wr(ql * 2));
        try t.expectEqual(8 + (ql ^ 4), wr(ql * 2 + 1));
        try t.expectEqual(16 + ql, wr(16 + ql * 2));
        try t.expectEqual(24 + (ql ^ 4), wr(16 + ql * 2 + 1));
    }
    // Check 0-way bank conflicts for all 4 8-thread 16B write groups (tid = 0..7, 8..15, 16..23, 24..31).
    for (0..4) |grp| {
        var bank_group_hit: [8]bool = @splat(false);
        for (0..8) |lane8| {
            const bg = wr(grp * 8 + lane8) & 7; // 1 float4 = 4 banks -> mod 8 selects disjoint 4-bank quartet
            try t.expect(!bank_group_hit[bg]);
            bank_group_hit[bg] = true;
        }
    }
    // Check 0-way bank conflicts for all 4 quarter-warp LDS.128 reads (k0, k1, k2, k3).
    for (0..4) |pass| {
        var bank_group_hit: [8]bool = @splat(false);
        for (0..8) |ql| {
            const idx = switch (pass) {
                0 => ql,
                1 => 8 + (ql ^ 4),
                2 => 16 + ql,
                3 => 24 + (ql ^ 4),
                else => unreachable,
            };
            const bg = idx & 7;
            try t.expect(!bank_group_hit[bg]);
            bank_group_hit[bg] = true;
        }
    }
}

test "V16.4-L2a TF_THOR_V164_RECOVER_FAST opt-in policy, _v164 symbol priority, STORE_ABOVE=2, and 10-CTA SMEM budget" {
    const t = std.testing;
    // Strict default-OFF invariance: unset/0/false keeps V16.3 and commit=4 default completely untouched.
    try t.expect(!v164RecoverFastWanted(null));
    try t.expect(!v164RecoverFastWanted("0"));
    try t.expect(!v164RecoverFastWanted("false"));
    try t.expect(v164RecoverFastWanted("1"));
    try t.expect(v164RecoverFastWanted("true"));
    try t.expect(v164RecoverFastWanted("on"));

    // Symbol priority: v164 > v163 > v161 > v16 > v15 > base.
    const s164 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v164";
    const s163 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v163";
    const s161 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v161";
    const s16 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v16";
    const s15 = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16_v15";
    const sbase = "tf_thor_gdn_recover_lanes_chain_dev_v32_f16";
    try t.expectEqualStrings(sbase, chainSymbolForV164(false, false, false, false, false, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s163, chainSymbolForV164(false, true, true, true, true, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s164, chainSymbolForV164(true, false, false, false, false, s164, s163, s161, s16, s15, sbase));
    try t.expectEqualStrings(s164, chainSymbolForV164(true, true, true, true, true, s164, s163, s161, s16, s15, sbase));

    // STORE_ABOVE=2 default preserved when TF_THOR_V164_RECOVER_FAST=1 (standalone or combined); explicit override wins.
    try t.expectEqual(@as(u32, 4), commitFromEnvV16(null, null, false));
    try t.expectEqual(@as(u32, 2), commitFromEnvV16(null, null, v164RecoverFastWanted("1")));
    try t.expectEqual(@as(u32, 6), commitFromEnvV16("6", null, v164RecoverFastWanted("1")));
    try t.expect(journalWindowFitsNoFlush(2, 16));

    // StageV164 = 512 (k) + 512 (q) + 64 (v) + 8 (gb) + 8 (pad) = 1104 B -> SmemV164 = 2208 B fits 10 CTAs/SM on Thor (227 KiB).
    const stage_bytes: usize = 32 * 16 + 32 * 16 + 16 * 4 + 8 + 8;
    const smem_bytes: usize = 2 * stage_bytes;
    try t.expectEqual(@as(usize, 1104), stage_bytes);
    try t.expectEqual(@as(usize, 2208), smem_bytes);
    try t.expect(10 * (smem_bytes + 1024) <= 227 * 1024);
}

test "V24-W3 Tree ABI bit-packing round-trip across TreeConvPlan, TreeDfsPlan, TreePathPlan, TreeAttnPlan" {
    const t = std.testing;
    const parents = [_]i32{ -1, 0, 0, 1, 1, 2, 3, 5, 6, 7 };
    const plan = try lanes.draft_tree.TreePlan16.fromWindowParents(&parents);
    const gdn_cp = TreeConvPlan.fromGdn(&plan);
    const ple_cp = TreeConvPlan.fromPle(&plan);
    const dfs_p = TreeDfsPlan.fromTree(&plan);
    const attn_p = TreeAttnPlan.fromTree(&plan, 4096);

    try t.expectEqual(@as(i32, parents.len), gdn_cp.rows);
    try t.expectEqual(@as(i32, parents.len), ple_cp.rows);
    try t.expectEqual(@as(i32, parents.len), dfs_p.rows);
    try t.expectEqual(@as(i32, 4096), attn_p.base_pos);
    for (0..plan.nodes) |r| {
        for (0..4) |tap| {
            try t.expectEqual(plan.gdn_conv_src[r][tap], gdn_cp.tapSrc(r, tap));
            try t.expectEqual(plan.ple_conv_src[r][tap], ple_cp.tapSrc(r, tap));
        }
        try t.expectEqual(plan.dfs_node[r], dfs_p.nodeAt(r));
        try t.expectEqual(plan.dfs_load[r], dfs_p.loadAt(r));
        try t.expectEqual(plan.dfs_save[r], dfs_p.saveAt(r));
        try t.expectEqual(plan.depths[r], attn_p.depths[r]);
        try t.expectEqual(plan.ancestor_mask[r], attn_p.ancestor_mask[r]);
    }
    const path = [_]u32{ 0, 2, 5, 7, 9 };
    const pp = TreePathPlan.fromPath(&path);
    try t.expectEqual(@as(i32, 5), pp.kept);
    for (path, 0..) |node, i| try t.expectEqual(@as(u8, @intCast(node)), pp.at(i));
}

test "V24-W3 32 randomized tree topologies: 0-ULP bit-exact conv1d + DeltaNet DFS + 16x16 WY + PLE + KV commit vs sequential chain" {
    const t = std.testing;
    const DK: usize = 8;
    const DV: usize = 8;
    const C_DIM: usize = 2 * DK + DV; // 1 key head + 1 value head -> 24 conv channels

    const Ref = struct {
        fn roundBf16(x: f32) f32 {
            // Exact IEEE round-to-nearest-even to BF16 (matches __float2bfloat16_rn).
            const u: u32 = @bitCast(x);
            if ((u & 0x7fffffff) > 0x7f800000) return @bitCast(u | 0x00400000);
            const rounding: u32 = 0x7fff + ((u >> 16) & 1);
            return @bitCast((u +% rounding) & 0xffff0000);
        }

        fn roundF16(x: f32) f32 {
            const h: f16 = @floatCast(x);
            return @floatCast(h);
        }

        fn silu(x: f32) f32 {
            return x / (1.0 + @exp(-x));
        }

        /// Exact single-node front (4-tap conv + SiLU + L2 norm + gate/beta) from 4 tap indices.
        fn frontNode(
            proj: []const [C_DIM]f32,
            conv0: *const [3][C_DIM]f32,
            cw: *const [C_DIM][4]f32,
            taps: [4]i8,
            a_val: f32,
            b_val: f32,
            a_log: f32,
            dt_bias: f32,
            q_out: *[DK]f32,
            k_out: *[DK]f32,
            v_out: *[DV]f32,
            g_out: *f32,
            beta_out: *f32,
        ) void {
            var q_raw: [DK]f32 = undefined;
            var k_raw: [DK]f32 = undefined;
            for (0..C_DIM) |c| {
                var acc: f32 = 0;
                for (0..4) |ti| {
                    const src = taps[ti];
                    const xv = if (src < 0) conv0[@intCast(@as(i32, 3) + src)][c] else proj[@intCast(src)][c];
                    acc += xv * cw[c][ti];
                }
                const act = silu(acc);
                if (c < DK) {
                    q_raw[c] = act;
                } else if (c < 2 * DK) {
                    k_raw[c - DK] = act;
                } else {
                    v_out[c - 2 * DK] = act;
                }
            }
            var qss: f32 = 0;
            var kss: f32 = 0;
            for (0..DK) |j| {
                qss += q_raw[j] * q_raw[j];
                kss += k_raw[j] * k_raw[j];
            }
            const qinv = (1.0 / @sqrt(qss + 1e-6)) * (1.0 / @sqrt(@as(f32, @floatFromInt(DK))));
            const kinv = 1.0 / @sqrt(kss + 1e-6);
            for (0..DK) |j| {
                q_out[j] = q_raw[j] * qinv;
                k_out[j] = k_raw[j] * kinv;
            }
            const sp = a_val + dt_bias;
            const softp = if (sp > 20.0) sp else std.math.log1p(@exp(sp));
            g_out.* = @exp(-@exp(a_log) * softp);
            beta_out.* = roundBf16(1.0 / (1.0 + @exp(-b_val)));
        }

        /// Exact DeltaNet step on S[dv][dk] with optional F16 inter-step state rounding.
        fn gdnStep(
            state: *[DV][DK]f32,
            q: *const [DK]f32,
            k: *const [DK]f32,
            v: *const [DV]f32,
            g: f32,
            beta: f32,
            quant_f16: bool,
        ) [DV]f32 {
            var y: [DV]f32 = undefined;
            for (0..DV) |i| {
                var sk: f32 = 0;
                for (0..DK) |j| {
                    state[i][j] *= g;
                    sk += state[i][j] * k[j];
                }
                const delta = (v[i] - sk) * beta;
                var sq: f32 = 0;
                for (0..DK) |j| {
                    state[i][j] += delta * k[j];
                    sq += state[i][j] * q[j];
                    if (quant_f16) state[i][j] = roundF16(state[i][j]);
                }
                y[i] = sq;
            }
            return y;
        }

        /// Exact algebraic M x M lower-triangular tree-masked WY recurrence (`M_tree[i,j] = ancestor_mask[i] & (1<<j)`).
        fn wyTreeRecurrence(
            state0: *const [DV][DK]f32,
            qs: []const [DK]f32,
            ks: []const [DK]f32,
            vs: []const [DV]f32,
            gs: []const f32,
            betas: []const f32,
            plan: *const lanes.draft_tree.TreePlan16,
            ys_out: [][DV]f32,
        ) void {
            const m = plan.nodes;
            // Cumulative path decay log_g[i] = sum_{u in anc(i)} ln(g[u]).
            var cum_g: [tree_max_nodes]f64 = @splat(1.0);
            for (0..m) |i| {
                const p = plan.parents[i];
                const parent_cum: f64 = if (p < 0) 1.0 else cum_g[@intCast(p)];
                cum_g[i] = parent_cum * @as(f64, gs[i]);
            }
            // Solve strictly lower-triangular tree system (I + A_tree) W = U_rhs, where:
            //   A_tree[i, j] = beta[i] * (cum_g[i] / cum_g[j]) * dot(k[i], k[j])  for strict ancestor j of i
            //   U_rhs[i, dv] = beta[i] * (v[i, dv] - cum_g[i] * dot(S_0[dv], k[i]))
            // Then W[i, dv] equals the exact DeltaNet delta_i = beta[i] * (v[i] - (g_i * S_{p(i)}) . k[i])!
            var w_mat: [tree_max_nodes][DV]f64 = @splat(@splat(0));
            for (0..m) |i| {
                const mask = plan.ancestor_mask[i];
                for (0..DV) |dv| {
                    var s0k: f64 = 0;
                    for (0..DK) |dk| s0k += @as(f64, state0[dv][dk]) * @as(f64, ks[i][dk]);
                    var rhs: f64 = @as(f64, betas[i]) * (@as(f64, vs[i][dv]) - cum_g[i] * s0k);
                    for (0..i) |j| {
                        if (((mask >> @intCast(j)) & 1) == 0) continue;
                        var kk: f64 = 0;
                        for (0..DK) |dk| kk += @as(f64, ks[i][dk]) * @as(f64, ks[j][dk]);
                        const decay_ji = cum_g[i] / cum_g[j];
                        rhs -= @as(f64, betas[i]) * decay_ji * kk * w_mat[j][dv];
                    }
                    w_mat[i][dv] = rhs;
                }
            }
            // Output y[i, dv] = cum_g[i] * (S_0[dv] . q[i]) + sum_{j in anc(i)} (cum_g[i] / cum_g[j]) * (k[j] . q[i]) * W[j, dv].
            for (0..m) |i| {
                const mask = plan.ancestor_mask[i];
                for (0..DV) |dv| {
                    var acc: f64 = 0;
                    for (0..DK) |dk| acc += @as(f64, state0[dv][dk]) * @as(f64, qs[i][dk]);
                    acc *= cum_g[i];
                    for (0..i + 1) |j| {
                        if (((mask >> @intCast(j)) & 1) == 0) continue;
                        var kq: f64 = 0;
                        for (0..DK) |dk| kq += @as(f64, ks[j][dk]) * @as(f64, qs[i][dk]);
                        const decay_ji = cum_g[i] / cum_g[j];
                        acc += decay_ji * kq * w_mat[j][dv];
                    }
                    ys_out[i][dv] = @floatCast(acc);
                }
            }
        }
    };

    var prng = std.Random.DefaultPrng.init(0x5632345733545245);
    const rng = prng.random();

    // 4 structured + 28 randomized branching topologies (32 topologies total, M = 1..16, depth = 1..10, branching 1..4).
    const structured = [_][]const i32{
        &.{ -1 }, // M=1 single root
        &.{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, // depth-11 pure chain
        &.{ -1, 0, 0, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9 }, // wide branching M=16
        &.{ -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7 }, // full binary tree M=16
    };

    for (0..32) |tc| {
        var par_buf: [tree_max_nodes]i32 = undefined;
        var m: usize = undefined;
        if (tc < structured.len) {
            m = structured[tc].len;
            @memcpy(par_buf[0..m], structured[tc]);
        } else {
            m = 2 + rng.uintLessThan(usize, tree_max_nodes - 1); // 2..16
            par_buf[0] = -1;
            const max_branch: usize = 1 + (tc % 4); // branching factor bias 1..4
            var child_cnt: [tree_max_nodes]usize = @splat(0);
            for (1..m) |i| {
                // Pick parent respecting max_branch when possible to cover deep & bushy trees.
                var picked: usize = 0;
                var tries: usize = 0;
                while (tries < 16) : (tries += 1) {
                    const cand = rng.uintLessThan(usize, i);
                    if (child_cnt[cand] < max_branch) {
                        picked = cand;
                        break;
                    }
                    picked = cand;
                }
                par_buf[i] = @intCast(picked);
                child_cnt[picked] += 1;
            }
        }

        const plan = try lanes.draft_tree.TreePlan16.fromWindowParents(par_buf[0..m]);
        try t.expect(plan.dfs_max_slots <= 3);
        const gdn_cp = TreeConvPlan.fromGdn(&plan);
        const ple_cp = TreeConvPlan.fromPle(&plan);
        const dfs_p = TreeDfsPlan.fromTree(&plan);

        // Random pre-window state & weights (well-conditioned so F16 & F32 stay finite).
        var state0_f32: [DV][DK]f32 = undefined;
        var state0_f16: [DV][DK]f32 = undefined;
        for (0..DV) |i| for (0..DK) |j| {
            const v = (rng.float(f32) - 0.5) * 0.4;
            state0_f32[i][j] = v;
            state0_f16[i][j] = Ref.roundF16(v);
        };
        const state0_f32_orig = state0_f32;
        const state0_f16_orig = state0_f16;

        var conv0: [3][C_DIM]f32 = undefined;
        for (0..3) |ti| for (0..C_DIM) |c| {
            conv0[ti][c] = Ref.roundBf16((rng.float(f32) - 0.5) * 0.8);
        };
        const conv0_orig = conv0;

        var cw: [C_DIM][4]f32 = undefined;
        for (0..C_DIM) |c| for (0..4) |ti| {
            cw[c][ti] = Ref.roundBf16((rng.float(f32) - 0.5) * 0.5);
        };
        const a_log: f32 = -1.2;
        const dt_bias: f32 = -0.3;

        var proj: [tree_max_nodes][C_DIM]f32 = undefined;
        var a_in: [tree_max_nodes]f32 = undefined;
        var b_in: [tree_max_nodes]f32 = undefined;
        for (0..m) |r| {
            for (0..C_DIM) |c| proj[r][c] = Ref.roundBf16((rng.float(f32) - 0.5) * 0.8);
            a_in[r] = Ref.roundBf16((rng.float(f32) - 0.5) * 1.0);
            b_in[r] = Ref.roundBf16((rng.float(f32) - 0.5) * 1.0);
        }

        // 1. Run our bit-packed TreeConvPlan front + Heavy-Child-Last DFS tree verify (F32 and F16).
        var tree_q: [tree_max_nodes][DK]f32 = undefined;
        var tree_k: [tree_max_nodes][DK]f32 = undefined;
        var tree_v: [tree_max_nodes][DV]f32 = undefined;
        var tree_g: [tree_max_nodes]f32 = undefined;
        var tree_beta: [tree_max_nodes]f32 = undefined;
        for (0..m) |r| {
            var taps: [4]i8 = undefined;
            for (0..4) |ti| taps[ti] = gdn_cp.tapSrc(r, ti);
            Ref.frontNode(proj[0..m], &conv0, &cw, taps, a_in[r], b_in[r], a_log, dt_bias, &tree_q[r], &tree_k[r], &tree_v[r], &tree_g[r], &tree_beta[r]);
        }

        var tree_y_f32: [tree_max_nodes][DV]f32 = undefined;
        var tree_y_f16: [tree_max_nodes][DV]f32 = undefined;
        {
            var cur_f32 = state0_f32;
            var cur_f16 = state0_f16;
            var ckpt_f32: [3][DV][DK]f32 = undefined;
            var ckpt_f16: [3][DV][DK]f32 = undefined;
            for (0..m) |st| {
                const ld = dfs_p.loadAt(st);
                if (ld >= 0) {
                    cur_f32 = ckpt_f32[@intCast(ld)];
                    cur_f16 = ckpt_f16[@intCast(ld)];
                }
                const r = dfs_p.nodeAt(st);
                tree_y_f32[r] = Ref.gdnStep(&cur_f32, &tree_q[r], &tree_k[r], &tree_v[r], tree_g[r], tree_beta[r], false);
                tree_y_f16[r] = Ref.gdnStep(&cur_f16, &tree_q[r], &tree_k[r], &tree_v[r], tree_g[r], tree_beta[r], true);
                const sv = dfs_p.saveAt(st);
                if (sv >= 0) {
                    ckpt_f32[@intCast(sv)] = cur_f32;
                    ckpt_f16[@intCast(sv)] = cur_f16;
                }
            }
        }
        // Assert ZERO corruption of pre-window state & conv_state during tree verify!
        try t.expectEqual(state0_f32_orig, state0_f32);
        try t.expectEqual(state0_f16_orig, state0_f16);
        try t.expectEqual(conv0_orig, conv0);

        // 2. Algebraic 16x16 tree-masked WY recurrence cross-check.
        var wy_y: [tree_max_nodes][DV]f32 = undefined;
        Ref.wyTreeRecurrence(&state0_f32, tree_q[0..m], tree_k[0..m], tree_v[0..m], tree_g[0..m], tree_beta[0..m], &plan, wy_y[0..m]);

        // 3. Ground Truth: for EVERY node i = 0..m-1, run sequential chain along root -> i!
        var deepest_node: usize = 0;
        for (0..m) |target| {
            if (plan.depths[target] > plan.depths[deepest_node]) deepest_node = target;
            const len = @as(usize, plan.depths[target]) + 1;
            var s_f32 = state0_f32;
            var s_f16 = state0_f16;
            var c_win = conv0;
            var last_y_f32: [DV]f32 = undefined;
            var last_y_f16: [DV]f32 = undefined;

            for (0..len) |step| {
                const node = plan.anc_paths[target][step];
                // Sequential 4-tap conv from running c_win[0..2] + current proj[node].
                const seq_taps = [4]i8{ -3, -2, -1, @intCast(node) };
                var sq: [DK]f32 = undefined;
                var sk: [DK]f32 = undefined;
                var sv: [DV]f32 = undefined;
                var sg: f32 = undefined;
                var sb: f32 = undefined;
                Ref.frontNode(proj[0..m], &c_win, &cw, seq_taps, a_in[node], b_in[node], a_log, dt_bias, &sq, &sk, &sv, &sg, &sb);
                last_y_f32 = Ref.gdnStep(&s_f32, &sq, &sk, &sv, sg, sb, false);
                last_y_f16 = Ref.gdnStep(&s_f16, &sq, &sk, &sv, sg, sb, true);
                // Shift 3-tap conv window sequentially.
                c_win[0] = c_win[1];
                c_win[1] = c_win[2];
                c_win[2] = proj[node];
            }

            // Assert 0-ULP BIT-EXACT equivalence between tree DFS and sequential chain (BOTH F32 and F16)!
            for (0..DV) |dv| {
                try t.expectEqual(@as(u32, @bitCast(last_y_f32[dv])), @as(u32, @bitCast(tree_y_f32[target][dv])));
                try t.expectEqual(@as(u32, @bitCast(last_y_f16[dv])), @as(u32, @bitCast(tree_y_f16[target][dv])));
                // Algebraic WY recurrence matches sequential chain tightly (< 1e-4 FP32).
                try t.expect(@abs(wy_y[target][dv] - last_y_f32[dv]) < 1e-4);
            }
        }

        // 4. Verify winning-path commit (root-only, partial, and deepest full-branch acceptance) + PLE dilated conv + KV compaction!
        var tail0: [9]f32 = undefined;
        for (0..9) |i| tail0[i] = Ref.roundBf16((rng.float(f32) - 0.5) * 0.7);
        var ple_rows: [tree_max_nodes]f32 = undefined;
        for (0..m) |r| ple_rows[r] = Ref.roundBf16((rng.float(f32) - 0.5) * 0.7);
        const ple_cw = [4]f32{ 0.25, -0.5, 0.75, 1.0 };

        // Check PLE 4-tap dilation-3 conv bit-exactness for every node against sequential root->node chain.
        for (0..m) |target| {
            var tree_acc: f32 = 0;
            for (0..4) |ti| {
                const src = ple_cp.tapSrc(target, ti);
                const xv = if (src < 0) tail0[@intCast(@as(i32, 9) + src)] else ple_rows[@intCast(src)];
                tree_acc += ple_cw[ti] * xv;
            }
            // Sequential 9-tap tail chain along anc_paths[target].
            var seq_tail = tail0;
            const len = @as(usize, plan.depths[target]) + 1;
            var seq_acc: f32 = 0;
            for (0..len) |step| {
                const node = plan.anc_paths[target][step];
                // 4-tap dilation-3: taps at offsets -9, -6, -3, 0 -> tail[0], tail[3], tail[6], cur.
                seq_acc = ple_cw[0] * seq_tail[0] + ple_cw[1] * seq_tail[3] + ple_cw[2] * seq_tail[6] + ple_cw[3] * ple_rows[node];
                for (0..8) |j| seq_tail[j] = seq_tail[j + 1];
                seq_tail[8] = ple_rows[node];
            }
            try t.expectEqual(@as(u32, @bitCast(seq_acc)), @as(u32, @bitCast(tree_acc)));
        }

        // Winning-path commit check for: root-only (len=1), mid-branch, and deepest leaf.
        const win_targets = [_]usize{ 0, deepest_node / 2, deepest_node };
        for (win_targets) |wt_node| {
            const kept = @as(usize, plan.depths[wt_node]) + 1;
            var path_u32: [tree_max_nodes]u32 = undefined;
            for (0..kept) |i| path_u32[i] = plan.anc_paths[wt_node][i];
            try t.expect(plan.validateAcceptedPath(path_u32[0..kept]));
            const pp = TreePathPlan.fromPath(path_u32[0..kept]);

            // Commit via exact TreePathPlan (mirrors tf_thor_gdn_tree_commit_front_1l + shift_30l + ple_tree_shift_tail + compact_kv_10l).
            var comm_s_f32 = state0_f32;
            var comm_s_f16 = state0_f16;
            for (0..kept) |i| {
                var taps: [4]i8 = undefined;
                for (0..4) |ti| {
                    const idx: i32 = @as(i32, @intCast(i)) + @as(i32, @intCast(ti)) - 3;
                    taps[ti] = if (idx < 0) @intCast(idx) else @intCast(pp.at(@intCast(idx)));
                }
                const r = pp.at(i);
                var cq: [DK]f32 = undefined;
                var ck: [DK]f32 = undefined;
                var cv: [DV]f32 = undefined;
                var cg: f32 = undefined;
                var cb: f32 = undefined;
                Ref.frontNode(proj[0..m], &conv0, &cw, taps, a_in[r], b_in[r], a_log, dt_bias, &cq, &ck, &cv, &cg, &cb);
                _ = Ref.gdnStep(&comm_s_f32, &cq, &ck, &cv, cg, cb, false);
                _ = Ref.gdnStep(&comm_s_f16, &cq, &ck, &cv, cg, cb, true);
            }
            var comm_conv: [3][C_DIM]f32 = undefined;
            for (0..3) |ti| {
                const sidx = ti + kept;
                comm_conv[ti] = if (sidx < 3) conv0[sidx] else proj[pp.at(sidx - 3)];
            }
            var comm_tail: [9]f32 = undefined;
            for (0..9) |ti| {
                const sidx = ti + kept;
                comm_tail[ti] = if (sidx < 9) tail0[sidx] else ple_rows[pp.at(sidx - 9)];
            }
            // In-place KV compaction check (zero clobber since topological order => path[i] >= i).
            var kv_buf: [tree_max_nodes]u32 = undefined;
            for (0..m) |r| kv_buf[r] = @intCast(1000 + r);
            for (0..kept) |i| {
                const src_rel = pp.at(i);
                try t.expect(src_rel >= i);
                if (src_rel != i) kv_buf[i] = kv_buf[src_rel];
            }
            for (0..kept) |i| try t.expectEqual(@as(u32, 1000) + path_u32[i], kv_buf[i]);

            // Sequential reference along path_u32[0..kept].
            var ref_s_f32 = state0_f32;
            var ref_s_f16 = state0_f16;
            var ref_conv = conv0;
            var ref_tail = tail0;
            for (0..kept) |i| {
                const r = path_u32[i];
                const seq_taps = [4]i8{ -3, -2, -1, @intCast(r) };
                var sq: [DK]f32 = undefined;
                var sk: [DK]f32 = undefined;
                var sv: [DV]f32 = undefined;
                var sg: f32 = undefined;
                var sb: f32 = undefined;
                Ref.frontNode(proj[0..m], &ref_conv, &cw, seq_taps, a_in[r], b_in[r], a_log, dt_bias, &sq, &sk, &sv, &sg, &sb);
                _ = Ref.gdnStep(&ref_s_f32, &sq, &sk, &sv, sg, sb, false);
                _ = Ref.gdnStep(&ref_s_f16, &sq, &sk, &sv, sg, sb, true);
                ref_conv[0] = ref_conv[1];
                ref_conv[1] = ref_conv[2];
                ref_conv[2] = proj[r];
                for (0..8) |j| ref_tail[j] = ref_tail[j + 1];
                ref_tail[8] = ple_rows[r];
            }

            // 0-ULP bit-exact final state, conv_state, and PLE tail after winning-path commit!
            for (0..DV) |dv| for (0..DK) |dk| {
                try t.expectEqual(@as(u32, @bitCast(ref_s_f32[dv][dk])), @as(u32, @bitCast(comm_s_f32[dv][dk])));
                try t.expectEqual(@as(u32, @bitCast(ref_s_f16[dv][dk])), @as(u32, @bitCast(comm_s_f16[dv][dk])));
            };
            for (0..3) |ti| for (0..C_DIM) |c| {
                try t.expectEqual(@as(u32, @bitCast(ref_conv[ti][c])), @as(u32, @bitCast(comm_conv[ti][c])));
            };
            for (0..9) |ti| {
                try t.expectEqual(@as(u32, @bitCast(ref_tail[ti])), @as(u32, @bitCast(comm_tail[ti])));
            }
        }
    }
}

test "V24 Wave-2B GDN norm fusion env parsing (default OFF)" {
    const t = std.testing;
    try t.expectEqualStrings("TF_THOR_V24_GDN_NORM_FUSE", v24_gdn_norm_fuse_env);
    try t.expect(!v24GdnNormFuseWanted(null));
    try t.expect(!v24GdnNormFuseWanted("0"));
    try t.expect(!v24GdnNormFuseWanted("off"));
    try t.expect(v24GdnNormFuseWanted("1"));
    try t.expect(v24GdnNormFuseWanted("on"));
    try t.expect(v24GdnNormFuseWanted("true"));
}
