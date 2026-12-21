//! Thor (sm_110a) 64-lane mixed contiguous + paged NVFP4 attention & QSA dispatch (1 launch/op across 2..64 lanes).
//! Policy: default ON on cc 11.0 when kv_nvfp4 is active; TF_THOR_ATTN_LANES=0 disables cleanly.
const std = @import("std");
const cuda = @import("cuda");
const state = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
const Pg = @import("cuda_glue.zig").Pg;
const Heads = @import("cuda_heads.zig").Heads;

pub const env = "TF_THOR_ATTN_LANES";
pub const v21_qsa_top512_env = "TF_THOR_V21_QSA_TOP512";

pub fn v21QsaTop512EnabledFor(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn v21QsaTop512Enabled() bool {
    const raw = if (std.c.getenv(v21_qsa_top512_env)) |v| std.mem.span(v) else null;
    return v21QsaTop512EnabledFor(raw);
}

pub const SelectTier = enum { legacy_128, v21_16k_256, v21_64k_512 };

pub fn chooseSelectTier(v21_on: bool, max_blocks: usize, has_16k: bool, has_64k: bool) SelectTier {
    if (!v21_on) return .legacy_128;
    if (max_blocks > 4096 and has_64k) return .v21_64k_512;
    if (has_16k) return .v21_16k_256;
    return .legacy_128;
}
pub const capability: usize = 110;

/// V24 SG-6 Kernel A (Split-KV G8 + Union-KV Batched M=2..16) constants & zero-alloc `s.qids` scratch layout.
pub const v24_union_smem: u32 = 73088;
pub const v24_union_build_smem: u32 = 65536;
pub const v24_union_max_m: usize = 16;
/// `score_grid >= 10` => `ends >= 2305` => `pos0 + 1 >= 2290` => every row in `0..16` is guaranteed sparse across graph replays.
pub const v24_union_min_score_grid: usize = 10;
/// `score_grid <= 511` => `max_blk <= 32704 < 32768` => fits the 64 KiB SMEM bitset across every graph replay.
pub const v24_union_max_score_grid: usize = 511;

pub const V24SplitPlan = struct {
    nch: usize,
    ch: usize,
};

pub fn v24SplitPlan(m: usize) V24SplitPlan {
    if (m <= 1) return .{ .nch = 32, .ch = 64 };
    if (m <= 4) return .{ .nch = 16, .ch = 128 };
    return .{ .nch = 8, .ch = 256 };
}

pub fn v24UnionNch(m: usize) usize {
    if (m <= 4) return 20;
    if (m <= 8) return 15;
    return 10;
}

pub fn v24CanUseUnionKv(m: usize, score_grid: usize, has_union: bool) bool {
    return has_union and m >= 2 and m <= v24_union_max_m and score_grid >= v24_union_min_score_grid and score_grid <= v24_union_max_score_grid;
}

pub const V24UnionScratch = struct {
    u_blks: u64,
    u_bmask: u64,
    u_tail_tok: u64,
    u_tail_mask: u64,
    u_meta: u64,
    end_off: usize,
};

pub fn v24UnionScratch(qids: u64) V24UnionScratch {
    const base_off: usize = v24_union_max_m * wt.index_idw * 4;
    const base = qids + base_off;
    return .{
        .u_blks = base + 0,
        .u_bmask = base + 32768,
        .u_tail_tok = base + 49152,
        .u_tail_mask = base + 49280,
        .u_meta = base + 49344,
        .end_off = base_off + 49360,
    };
}
pub const max_lanes: usize = 128;

pub const LaneMeta = extern struct {
    pg_pt: u64 = 0,
    pg_ps: i64 = 0,
    pg_ptok: c_int = 0,
    shift: c_int = 0,
    pos: c_int = 0,
    rows: c_int = 0,
    row0: c_int = 0,
    _pad: c_int = 0,
};

pub const ptrs_bytes: usize = (wt.layers_n / 4) * max_lanes * 4 * 8;
pub const meta_off: usize = ptrs_bytes;
pub const meta_bytes: usize = max_lanes * @sizeOf(LaneMeta);
pub const rlane_off: usize = meta_off + meta_bytes;
pub const rlane_bytes: usize = state.att_rows * 4;
pub const lanes_bytes: usize = rlane_off + rlane_bytes;

comptime {
    std.debug.assert(@sizeOf(LaneMeta) == 40);
    std.debug.assert(meta_off % 8 == 0);
    std.debug.assert(rlane_off % 4 == 0);
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

pub fn wanted(explicit: ?[]const u8) bool {
    return !isFalse(explicit);
}

pub fn wantedEnv() bool {
    const raw = if (std.c.getenv(env)) |v| std.mem.span(v) else null;
    return wanted(raw);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

pub const AttnLanes64 = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    pool: cuda.Function,
    scores: cuda.Function,
    select: cuda.Function,
    select_v21_16k: ?cuda.Function,
    select_v21_64k: ?cuda.Function,
    chunks: cuda.Function,
    chunks_g8: ?cuda.Function,
    merge: cuda.Function,
    v24_chunks_g8: ?cuda.Function = null,
    v24_chunks_g8_paged: ?cuda.Function = null,
    v24_union_build: ?cuda.Function = null,
    v24_union_chunks: ?cuda.Function = null,
    v24_union_chunks_paged: ?cuda.Function = null,
    v24_merge: ?cuda.Function = null,

    pub fn load(d: *const cuda.Driver) !?AttnLanes64 {
        if (!wantedEnv()) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_lane.len == 0) return null;
        if ((try d.currentCapability()) != capability or wt.head_dim != 256 or wt.index_heads != 4) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .prep = mod.function("tf_thor_kv4_prep_lanes64") catch return null,
            .pool = mod.function("tf_thor_qsa_pool_lanes64") catch return null,
            .scores = mod.function("tf_thor_qsa_scores_lanes64") catch return null,
            .select = mod.function("tf_thor_qsa_select_lanes64") catch return null,
            .select_v21_16k = mod.function("tf_thor_qsa_select_lanes64_v21") catch null,
            .select_v21_64k = mod.function("tf_thor_qsa_select_lanes64_v21_64k") catch null,
            .chunks = mod.function("tf_thor_kv4_chunks_lanes64") catch return null,
            .chunks_g8 = mod.function("tf_thor_kv4_chunks_lanes64_g8") catch return null,
            .merge = mod.function("tf_thor_attn_merge_lanes64") catch return null,
            .v24_chunks_g8 = mod.function("tf_thor_v24_kv4_chunks_g8") catch null,
            .v24_chunks_g8_paged = mod.function("tf_thor_v24_kv4_chunks_g8_paged") catch null,
            .v24_union_build = blk: {
                if (mod.function("tf_thor_v24_qsa_union_build")) |f| {
                    f.allowDynamicShared(v24_union_build_smem) catch break :blk null;
                    break :blk f;
                } else |_| break :blk null;
            },
            .v24_union_chunks = blk: {
                if (mod.function("tf_thor_v24_kv4_union_chunks")) |f| {
                    f.allowDynamicShared(v24_union_smem) catch break :blk null;
                    break :blk f;
                } else |_| break :blk null;
            },
            .v24_union_chunks_paged = blk: {
                if (mod.function("tf_thor_v24_kv4_union_chunks_paged")) |f| {
                    f.allowDynamicShared(v24_union_smem) catch break :blk null;
                    break :blk f;
                } else |_| break :blk null;
            },
            .v24_merge = mod.function("tf_thor_v24_attn_merge") catch null,
        };
    }

    pub fn unload(a: *AttnLanes64) void {
        a.mod.unload();
    }

    pub fn hasV24Split(a: AttnLanes64, paged: bool) bool {
        if (a.v24_merge == null) return false;
        return if (paged) a.v24_chunks_g8_paged != null else a.v24_chunks_g8 != null;
    }

    pub fn hasV24Union(a: AttnLanes64, paged: bool) bool {
        if (a.v24_merge == null or a.v24_union_build == null) return false;
        return if (paged) a.v24_union_chunks_paged != null else a.v24_union_chunks != null;
    }

    /// V24 SG-6 Kernel A1 + A3: 20-SM Split-KV G8 (M=1..16, evict_first KV loads) + float4 merge.
    pub fn runV24SplitKv(
        a: AttnLanes64,
        stream: cuda.Stream,
        q: u64,
        kc: u64,
        vc: u64,
        pos: u64,
        po: u64,
        pm: u64,
        pl: u64,
        ao: u64,
        ids: u64,
        nk: u64,
        spr: u64,
        m: usize,
        h: Heads,
        qsa: bool,
        pg: Pg,
    ) !void {
        if (m == 0) return;
        const f_ch = if (pg.pt != 0) (a.v24_chunks_g8_paged orelse return error.MissingV24Kv4) else (a.v24_chunks_g8 orelse return error.MissingV24Kv4);
        const f_mg = a.v24_merge orelse return error.MissingV24Kv4;
        const sp = v24SplitPlan(m);
        {
            var args: cuda.Args = .{};
            for ([_]u64{ q, kc, vc, pos, po, pm, pl, ids, nk, spr }) |p| args.add(p);
            for ([_]usize{ h.q, h.kv, h.q / h.kv, sp.ch, sp.nch }) |v| args.add(cint(v));
            args.add(@as(f32, 0.0625));
            args.add(cint(wt.index_idw));
            args.add(@as(c_int, @intFromBool(qsa)));
            if (pg.pt != 0) args.add(pg);
            try cuda.launch.launch(f_ch, .{ .grid = .{ .x = @intCast(sp.nch), .y = @intCast(h.kv), .z = @intCast(m) }, .block = .{ .x = 128 } }, stream, &args);
        }
        {
            var args: cuda.Args = .{};
            for ([_]u64{ po, pm, pl, pos, ao, nk, spr }) |p| args.add(p);
            for ([_]usize{ h.q, sp.ch, sp.nch }) |v| args.add(cint(v));
            args.add(@as(c_int, @intFromBool(qsa)));
            args.add(@as(c_int, 0));
            try cuda.launch.launch(f_mg, .{ .grid = .{ .x = @intCast(m), .y = @intCast(h.q), .z = 1 }, .block = .{ .x = 64 } }, stream, &args);
        }
    }

    /// V24 SG-6 Kernel A2 + A3: Exact deduplicated Union-KV Batched M=2..16 + float4 merge (zero extra GPU allocs).
    pub fn runV24UnionKv(
        a: AttnLanes64,
        stream: cuda.Stream,
        q: u64,
        kc: u64,
        vc: u64,
        pos: u64,
        po: u64,
        pm: u64,
        pl: u64,
        ao: u64,
        ids: u64,
        nk: u64,
        spr: u64,
        m: usize,
        h: Heads,
        pg: Pg,
    ) !void {
        if (m < 2 or m > v24_union_max_m) return error.UnexpectedTensor;
        const f_bld = a.v24_union_build orelse return error.MissingV24Kv4;
        const f_ch = if (pg.pt != 0) (a.v24_union_chunks_paged orelse return error.MissingV24Kv4) else (a.v24_union_chunks orelse return error.MissingV24Kv4);
        const f_mg = a.v24_merge orelse return error.MissingV24Kv4;
        const us = v24UnionScratch(ids);
        const nch = v24UnionNch(m);
        {
            var args: cuda.Args = .{};
            for ([_]u64{ ids, pos, us.u_blks, us.u_bmask, us.u_tail_tok, us.u_tail_mask, us.u_meta }) |p| args.add(p);
            for ([_]usize{ m, wt.index_idw, wt.index_top, wt.index_ratio }) |v| args.add(cint(v));
            try cuda.launch.launch(f_bld, .{ .grid = .{ .x = 1, .y = 1, .z = 1 }, .block = .{ .x = 512 }, .shared = v24_union_build_smem }, stream, &args);
        }
        {
            var args: cuda.Args = .{};
            for ([_]u64{ q, kc, vc, us.u_blks, us.u_bmask, us.u_tail_tok, us.u_tail_mask, us.u_meta, po, pm, pl }) |p| args.add(p);
            for ([_]usize{ m, h.q, h.kv, h.q / h.kv, nch }) |v| args.add(cint(v));
            args.add(@as(f32, 0.0625));
            if (pg.pt != 0) args.add(pg);
            try cuda.launch.launch(f_ch, .{ .grid = .{ .x = @intCast(cdiv(m, 4)), .y = @intCast(h.kv), .z = @intCast(nch) }, .block = .{ .x = 128 }, .shared = v24_union_smem }, stream, &args);
        }
        {
            var args: cuda.Args = .{};
            for ([_]u64{ po, pm, pl, pos, ao, nk, spr }) |p| args.add(p);
            for ([_]usize{ h.q, 0, nch }) |v| args.add(cint(v));
            args.add(@as(c_int, 1));
            args.add(@as(c_int, 1));
            try cuda.launch.launch(f_mg, .{ .grid = .{ .x = @intCast(m), .y = @intCast(h.q), .z = 1 }, .block = .{ .x = 64 } }, stream, &args);
        }
    }
};

/// Whether a shared pass takes 64-lane mixed contiguous+paged NVFP4 attention on Thor.
pub fn useAttn64(pass: anytype, n: usize) bool {
    const K = switch (@typeInfo(@TypeOf(pass.k))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass.k),
    };
    if (comptime !@hasField(K, "thor_attn_lanes")) return false;
    if (pass.k.thor_attn_lanes == null or pass.lanes.len < 2 or pass.lanes.len > max_lanes or n == 0 or n > state.att_rows) return false;
    if (wt.index_heads != 4 or !pass.m.layers[0].heads.eql(.full)) return false;
    for (pass.lanes) |l| {
        if (l.seq.media != null or !l.seq.kv_nvfp4 or l.rows == 0 or l.rows > 64) return false;
        if (l.seq.kc.len > wt.layers_n / 4 or l.seq.scores != pass.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return false;
    }
    return true;
}

/// Uploads the 64-lane table (cache pointers + per-lane contiguous/paged metadata + row->lane map).
pub fn stageAttn64(pass: anytype) !void {
    const tab = pass.s.hostLanes()[0..lanes_bytes];
    @memset(tab, 0);
    const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..ptrs_bytes]));
    const metas: []LaneMeta = @alignCast(std.mem.bytesAsSlice(LaneMeta, tab[meta_off .. meta_off + meta_bytes]));
    const rlane: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[rlane_off .. rlane_off + rlane_bytes]));
    @memset(rlane, -1);
    var row0: usize = 0;
    for (pass.lanes, 0..) |l, i| {
        for (0..l.seq.kc.len) |ai| {
            ptrs[(ai * max_lanes + i) * 4 ..][0..4].* = .{ l.seq.kc[ai].ptr, l.seq.vc[ai].ptr, l.seq.ikc[ai].ptr, l.seq.pooled[ai].ptr };
        }
        metas[i] = .{
            .pg_pt = l.seq.pg.pt,
            .pg_ps = l.seq.pg.ps,
            .pg_ptok = l.seq.pg.ptok,
            .shift = @as(c_int, @intCast(l.pos)) - @as(c_int, @intCast(row0)),
            .pos = @intCast(l.pos),
            .rows = @intCast(l.rows),
            .row0 = @intCast(row0),
        };
        for (0..l.rows) |r| rlane[row0 + r] = @intCast(i);
        row0 += l.rows;
    }
    try pass.upload(pass.s.lanes_tab, tab);
}

/// Runs all 64 lanes' NVFP4 prep, QSA pool/scores/select, split-KV chunks, and merge in 5-6 launches total.
pub fn attn64(pass: anytype, lw: anytype, ai: usize, pa: u64) !void {
    const k64 = pass.k.thor_attn_lanes orelse return error.NativeGlueRequired;
    const s = pass.s;
    const n = pass.rows;
    const n_lanes = pass.lanes.len;
    const lp = s.lanes_tab + ai * max_lanes * 4 * 8;
    const meta = s.lanes_tab + meta_off;
    const rlane = s.lanes_tab + rlane_off;
    var max_rows: usize = 0;
    var max_blocks: usize = 0;
    var chunks: usize = 0;
    var cap: usize = 0;
    for (pass.lanes) |l| {
        const ends = l.pos + l.rows;
        max_rows = @max(max_rows, l.rows);
        if (ends / wt.index_ratio > wt.index_top) max_blocks = @max(max_blocks, @min(state.scoreStride(l.seq.cap), cdiv(ends, wt.index_ratio)));
        chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), 512));
        cap = @max(cap, l.seq.cap);
    }
    const nb = state.scoreStride(cap);
    const scores = pass.lanes[0].seq.scores;
    const h = lw.heads;

    // 1. NVFP4 prep (Q/IQ/IKC BF16 + K/V 144B NVFP4, mixed contiguous & paged)
    {
        var a: cuda.Args = .{};
        for ([_]u64{ pa, lp, meta, rlane, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, s.q, s.iq }) |p| a.add(p);
        a.add(wt.eps);
        for ([_]usize{ n, h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.prep, .{ .grid = .{ .x = @intCast(cdiv(n, 4)), .y = @intCast(h.q + h.kv + wt.index_heads + 1), .z = 1 }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    const PassT = switch (@typeInfo(@TypeOf(pass))) {
        .pointer => |ptr| ptr.child,
        else => @TypeOf(pass),
    };
    const eff_max_rows: usize = @max(max_rows, if (comptime @hasField(PassT, "lanes_widest_cap")) pass.lanes_widest_cap else 0);
    // 2. QSA pool
    {
        var a: cuda.Args = .{};
        for ([_]u64{ lp, meta, lw.ik_scale.ptr, s.inv }) |p| a.add(p);
        a.add(wt.eps);
        for ([_]usize{ wt.index_dim, wt.half, wt.index_ratio }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.pool, .{ .grid = .{ .x = @intCast(eff_max_rows / wt.index_ratio + 2), .y = @intCast(n_lanes), .z = 1 }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 3. QSA scores (grid rounded to 64-block score_grid buckets so SharedKey graphs never replay with a stale grid)
    if (max_blocks > 0) {
        const grid_x = cdiv(max_blocks, 64) * 2;
        var a: cuda.Args = .{};
        for ([_]u64{ s.iq, lp, meta, scores }) |p| a.add(p);
        for ([_]usize{ nb, wt.index_ratio, wt.index_top }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.scores, .{ .grid = .{ .x = @intCast(grid_x), .y = 1, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 4. QSA radix select (V27 Track A1 zero-MATCH.ANY Top-512 when enabled; else V21 Strike 4D / legacy)
    {
        var a: cuda.Args = .{};
        for ([_]u64{ scores, meta, rlane, s.qids, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ nb, wt.index_idw, wt.index_top, wt.index_ratio }) |v| a.add(cint(v));
        var v27_done = false;
        const KSel = switch (@typeInfo(@TypeOf(pass.k))) {
            .pointer => |ptr| ptr.child,
            else => @TypeOf(pass.k),
        };
        if (comptime @hasField(KSel, "thor_select")) {
            if (@import("cuda_thor_select.zig").v27QsaTop512Enabled()) {
                if (pass.k.thor_select) |ts| {
                    if (ts.hasV27LanesTop512()) {
                        try ts.runV27LanesTop512(pass.stream, &a, n, max_blocks);
                        v27_done = true;
                    }
                }
            }
        }
        if (!v27_done) {
            const tier = chooseSelectTier(v21QsaTop512Enabled(), max_blocks, k64.select_v21_16k != null, k64.select_v21_64k != null);
            const sel_fn = switch (tier) {
                .v21_64k_512 => k64.select_v21_64k.?,
                .v21_16k_256 => k64.select_v21_16k.?,
                .legacy_128 => k64.select,
            };
            const sel_blk: u32 = switch (tier) {
                .v21_64k_512 => 512,
                .v21_16k_256 => 256,
                .legacy_128 => 128,
            };
            try cuda.launch.launch(sel_fn, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = sel_blk } }, pass.stream, &a);
        }
    }
    // 5. NVFP4 split-KV attention chunks
    {
        var a: cuda.Args = .{};
        for ([_]u64{ s.q, lp, meta, rlane, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch }) |v| a.add(cint(v));
        a.add(@as(f32, 0.0625));
        a.add(cint(wt.index_idw));
        a.add(@as(c_int, 1));
        const use_g8 = (h.q / h.kv <= 8) and (k64.chunks_g8 != null);
        const chunks_fn = if (use_g8) k64.chunks_g8.? else k64.chunks;
        const grid: cuda.launch.Dim3 = if (use_g8)
            .{ .x = @intCast(chunks), .y = @intCast(h.kv), .z = @intCast(n) }
        else
            .{ .x = @intCast(n), .y = @intCast(h.kv), .z = @intCast(chunks) };
        try cuda.launch.launch(chunks_fn, .{ .grid = grid, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 6. Attention merge
    {
        var a: cuda.Args = .{};
        for ([_]u64{ s.po, s.pm, s.pl, meta, rlane, s.ao, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch, 1 }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.merge, .{ .grid = .{ .x = @intCast(n), .y = @intCast(h.q), .z = 1 }, .block = .{ .x = 64 } }, pass.stream, &a);
    }
}

test "TF_THOR_ATTN_LANES policy and 64-lane metadata table layout" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!wanted("false"));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(LaneMeta));
    try std.testing.expectEqual(@as(usize, 56320), lanes_bytes);
}


test "V21 Strike 4D: multi-lane QSA Top-512 defaults OFF and selects 16K/64K register-cached tiers cleanly" {
    const t = std.testing;
    try t.expect(!v21QsaTop512EnabledFor(null));
    try t.expect(!v21QsaTop512EnabledFor("0"));
    try t.expect(v21QsaTop512EnabledFor("1"));
    try t.expect(v21QsaTop512EnabledFor("true"));
    try t.expectEqual(SelectTier.legacy_128, chooseSelectTier(false, 8192, true, true));
    try t.expectEqual(SelectTier.v21_16k_256, chooseSelectTier(true, 1024, true, true));
    try t.expectEqual(SelectTier.v21_16k_256, chooseSelectTier(true, 4096, true, true));
    try t.expectEqual(SelectTier.v21_64k_512, chooseSelectTier(true, 4097, true, true));
    try t.expectEqual(SelectTier.v21_64k_512, chooseSelectTier(true, 12000, true, true));
}

test "V24 SG-6 Kernel A: Split-KV G8 & Union-KV buffer bounds, slot budgets, and graph-bucket safety" {
    const t = std.testing;
    const po_slots: usize = state.att_rows * wt.nch; // 512 * 5 = 2560
    const qids_bytes: usize = state.fused_rows * wt.index_idw * 4; // 1024 * 2052 * 4 = 8,404,992 B

    // Split-KV G8: M * nch <= 2560 and nch * ch == 2048 across M = 1..16.
    for (1..17) |m| {
        const sp = v24SplitPlan(m);
        try t.expectEqual(@as(usize, 2048), sp.nch * sp.ch);
        try t.expect(m * sp.nch <= po_slots);
    }
    try t.expectEqual(@as(usize, 32), v24SplitPlan(1).nch);
    try t.expectEqual(@as(usize, 64), v24SplitPlan(1).ch);

    // Union-KV: M * nch <= 2560, scratch strictly 16B aligned inside s.qids tail.
    for (2..17) |m| {
        const nch = v24UnionNch(m);
        try t.expect(m * nch <= po_slots);
    }
    const us = v24UnionScratch(0x10000);
    try t.expectEqual(@as(u64, 0), us.u_blks & 15);
    try t.expectEqual(@as(u64, 0), us.u_bmask & 15);
    try t.expectEqual(@as(u64, 0), us.u_tail_tok & 15);
    try t.expectEqual(@as(u64, 0), us.u_tail_mask & 15);
    try t.expectEqual(@as(u64, 0), us.u_meta & 15);
    try t.expect(us.end_off <= qids_bytes);

    // Union-KV graph-bucket safety: rejects M=1, M>16, dense/boundary buckets (<10), and >131K (>511).
    try t.expect(!v24CanUseUnionKv(1, 128, true));
    try t.expect(!v24CanUseUnionKv(17, 128, true));
    try t.expect(!v24CanUseUnionKv(7, 9, true));
    try t.expect(v24CanUseUnionKv(7, 10, true));
    try t.expect(v24CanUseUnionKv(7, 128, true));
    try t.expect(v24CanUseUnionKv(16, 511, true));
    try t.expect(!v24CanUseUnionKv(16, 512, true));
    try t.expect(!v24CanUseUnionKv(7, 128, false));
}
