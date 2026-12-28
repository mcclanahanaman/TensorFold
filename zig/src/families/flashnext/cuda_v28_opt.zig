//! Thor Forge V28 opt-in lossless optimizations (ALL strictly default OFF -> 100% V27-RC invariance):
//!   - Track 2 (`TF_THOR_V28_SPEC_OVERLAP=1|2`): Split solo speculative verify `Key` CUDA graph
//!     (`1` = split at `ple_layer=2`, `2` = split at layer `4`), hiding ~850-950 us Tegra CPU
//!     `cuGraphLaunch` submission latency behind GPU execution while keeping safe `capture_after=1`.
//!   - Track 3A (`TF_THOR_V28_C8_GRAPH=1`): Lift C8 speculative CUDA graph coverage from 21.8% -> >=90%
//!     by restoring `capture_after=1` on canonical uniform `lanes in {2,4,8}` shapes, gating inner
//!     6-node `HC_GRAPH` micro-graphs to `rows > 64`, and keeping short copies on uniform depth.
//!   - Track 3B (`TF_THOR_V28_VL1_TAU=<f32>`, `TF_THOR_V28_VL1_MIN_B=<u32>`): 0-TV lossless in-graph
//!     Batched VL1 MoE dead-row pruning (masking dead speculative tail rows `r > k_eff[b]` to
//!     `picks=-1, wts=0` before `plan_kernel` while strictly capping acceptance at `<= k_eff[b]`).
const std = @import("std");
const parts = @import("cuda_batch_state.zig");
const taps = @import("cuda_batch_taps.zig");

pub const spec_overlap_env = "TF_THOR_V28_SPEC_OVERLAP";
pub const c8_graph_env = "TF_THOR_V28_C8_GRAPH";
pub const vl1_tau_env = "TF_THOR_V28_VL1_TAU";
pub const vl1_min_b_env = "TF_THOR_V28_VL1_MIN_B";

/// Maximum rows supported by the fixed in-graph `vl1_alive` device staging slice.
pub const vl1_max_rows: usize = 1024;
/// Fixed 16-byte-aligned offset inside `s.lanes_dev` for `vl1_alive [vl1_max_rows]u8`.
/// Strictly disjoint from `[0..dev_roll_off)`, `DevTapJob[dev_max_lanes]`, `PleLanesMetaLayout`
/// (ends <= `dev_roll_off + 16384`), and top-anchored `RLANE` (`lanes_dev_bytes - 16384`).
pub const dev_vl1_alive_off: usize = parts.dev_roll_off + 49152;

comptime {
    if (dev_vl1_alive_off % 16 != 0) @compileError("dev_vl1_alive_off must be 16-byte aligned");
    const min_after_ple = parts.dev_roll_off + parts.dev_max_lanes * @sizeOf(taps.DevTapJob) + 16384;
    if (dev_vl1_alive_off < min_after_ple) @compileError("dev_vl1_alive_off overlaps PleLanesMeta");
    // Leave >= 64 KiB at the top of lanes_dev for RLANE (max 2880 * 4 = 11520 B).
    if (dev_vl1_alive_off + vl1_max_rows + 65536 > parts.lanes_dev_bytes) {
        @compileError("dev_vl1_alive_off overlaps RLANE");
    }
}

pub fn parseBoolEnv(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn specOverlapModeFor(raw: ?[]const u8) u8 {
    const s = raw orelse return 0;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return 0;
    if (std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "2") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on")) return 2;
    return 0;
}

pub fn specOverlapMode() u8 {
    const raw = if (std.c.getenv(spec_overlap_env)) |p| std.mem.span(p) else null;
    return specOverlapModeFor(raw);
}

pub fn c8GraphEnabledFor(raw: ?[]const u8) bool {
    return parseBoolEnv(raw);
}

pub fn c8GraphEnabled() bool {
    const raw = if (std.c.getenv(c8_graph_env)) |p| std.mem.span(p) else null;
    return c8GraphEnabledFor(raw);
}

/// True iff `(lanes, rows)` is a canonical uniform small-batch speculative shape (`2 <= B <= 8`,
/// `rows > lanes`, `rows % lanes == 0`, `2 <= rows/lanes <= 8`) that should capture on hit #2 (`capture_after=1`).
pub fn isCanonicalUniformC8Shape(rows: u32, lanes: u32) bool {
    if (lanes < 2 or lanes > 8) return false;
    if (rows <= lanes or (rows % lanes) != 0) return false;
    const m = rows / lanes;
    return m >= 2 and m <= 8;
}

fn parseOneTau(raw: []const u8) f32 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0 or std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off")) return 0.0;
    const v = std.fmt.parseFloat(f32, t) catch return 0.0;
    if (!std.math.isFinite(v) or v <= 0.0) return 0.0;
    return @min(v, 0.99);
}

/// Parses either a single scalar tau (`"0.08"`) or batch-tiered `"tau_c8,tau_c32,tau_c64"` (`B<=8`, `9..32`, `>32`).
pub fn vl1TauForBatch(raw: ?[]const u8, n_lanes: usize) f32 {
    const s = raw orelse return 0.0;
    if (std.mem.indexOfScalar(u8, s, ',') == null) return parseOneTau(s);
    var it = std.mem.splitScalar(u8, s, ',');
    const t8 = parseOneTau(it.next() orelse "");
    const t32 = parseOneTau(it.next() orelse "");
    const t64 = parseOneTau(it.next() orelse "");
    if (n_lanes <= 8) return t8;
    if (n_lanes <= 32) return t32;
    return t64;
}

pub fn vl1TauFor(raw: ?[]const u8) f32 {
    return vl1TauForBatch(raw, 32);
}

pub fn vl1TauForN(n_lanes: usize) f32 {
    const raw = if (std.c.getenv(vl1_tau_env)) |p| std.mem.span(p) else null;
    return vl1TauForBatch(raw, n_lanes);
}

pub fn vl1Tau() f32 {
    return vl1TauForN(32);
}

pub fn vl1MinBFor(raw: ?[]const u8) usize {
    const s = raw orelse return 2;
    const t = std.mem.trim(u8, s, " \t\r\n");
    const v = std.fmt.parseInt(usize, t, 10) catch return 2;
    return @max(v, 2);
}

pub fn vl1MinB() usize {
    const raw = if (std.c.getenv(vl1_min_b_env)) |p| std.mem.span(p) else null;
    return vl1MinBFor(raw);
}

pub fn vl1EnabledForBatch(n_lanes: usize) bool {
    return n_lanes >= vl1MinB() and vl1TauForN(n_lanes) > 0.0;
}

/// Pure 0-TV survival cutoff from drafter step confidences `conf[0..d_b]`:
/// returns `k_eff in [0..d_b]` (live rows for this lane are `0..k_eff` inclusive).
pub fn computeVl1KCap(conf: []const f32, tau: f32) u32 {
    if (tau <= 0.0 or conf.len == 0) return @intCast(conf.len);
    var surv: f32 = 1.0;
    for (conf, 0..) |c, j| {
        const clamped = if (std.math.isFinite(c)) std.math.clamp(c, 0.0, 1.0) else 0.0;
        surv *= clamped;
        if (surv < tau) return @intCast(j);
    }
    return @intCast(conf.len);
}

/// Bit-packed V28 graph fingerprint (0 when all V28 flags inactive -> 100% V27-RC key invariance).
pub fn v28GraphFingerprint(spec_overlap: u8, c8_graph: bool, vl1_active: bool) u64 {
    if (spec_overlap == 0 and !c8_graph and !vl1_active) return 0;
    var bits: u64 = 0x5632_3800_0000_0000;
    bits |= @as(u64, spec_overlap & 0x3);
    if (c8_graph) bits |= 1 << 2;
    if (vl1_active) bits |= 1 << 3;
    return bits;
}

// ---- Per-batch VL1 side-channel (single-threaded scheduler loop, 0 heap allocs) ----
pub const Vl1CapRec = struct {
    stream_key: usize = 0,
    pending: u32 = 0,
    first_draft: u32 = 0,
    d_b: u32 = 0,
    k_eff: u32 = 0,
};

var cap_recs: [128]Vl1CapRec = @splat(.{});
var cap_count: usize = 0;

var active_vl1_on: bool = false;
var active_vl1_rows: usize = 0;
var active_vl1_alive: [vl1_max_rows]u8 = @splat(1);

pub fn clearVl1Caps() void {
    cap_count = 0;
}

pub fn recordVl1Cap(stream_key: usize, pending: u32, first_draft: u32, d_b: u32, k_eff: u32) void {
    if (cap_count >= cap_recs.len) return;
    cap_recs[cap_count] = .{ .stream_key = stream_key, .pending = pending, .first_draft = first_draft, .d_b = d_b, .k_eff = @min(k_eff, d_b) };
    cap_count += 1;
}

pub fn lookupVl1Cap(stream_key: usize, pending: u32, first_draft: u32, d_b: u32) ?u32 {
    for (cap_recs[0..cap_count]) |rec| {
        if (rec.stream_key == stream_key and rec.pending == pending and rec.first_draft == first_draft and rec.d_b == d_b) {
            return rec.k_eff;
        }
    }
    return null;
}

pub fn beginActiveVl1(alive: []const u8) void {
    if (alive.len == 0 or alive.len > vl1_max_rows) {
        active_vl1_on = false;
        active_vl1_rows = 0;
        return;
    }
    @memcpy(active_vl1_alive[0..alive.len], alive);
    active_vl1_rows = alive.len;
    active_vl1_on = true;
}

pub fn endActiveVl1() void {
    active_vl1_on = false;
    active_vl1_rows = 0;
}

pub fn activeVl1Slice(n_rows: usize) ?[]const u8 {
    if (!active_vl1_on or active_vl1_rows != n_rows) return null;
    return active_vl1_alive[0..n_rows];
}

test "V28 opt-in parsers default OFF and canonical C8/VL1 math is exact" {
    const t = std.testing;
    try t.expectEqual(@as(u8, 0), specOverlapModeFor(null));
    try t.expectEqual(@as(u8, 0), specOverlapModeFor("0"));
    try t.expectEqual(@as(u8, 2), specOverlapModeFor("1"));
    try t.expectEqual(@as(u8, 2), specOverlapModeFor("2"));
    try t.expect(!c8GraphEnabledFor(null));
    try t.expect(c8GraphEnabledFor("1"));
    try t.expect(isCanonicalUniformC8Shape(40, 8));
    try t.expect(isCanonicalUniformC8Shape(32, 8));
    try t.expect(isCanonicalUniformC8Shape(30, 6));
    try t.expect(isCanonicalUniformC8Shape(35, 7));
    try t.expect(isCanonicalUniformC8Shape(20, 4));
    try t.expect(!isCanonicalUniformC8Shape(39, 8));
    try t.expect(!isCanonicalUniformC8Shape(8, 8));
    try t.expect(!isCanonicalUniformC8Shape(45, 9));

    try t.expectEqual(@as(f32, 0.0), vl1TauFor(null));
    try t.expectApproxEqAbs(@as(f32, 0.25), vl1TauFor("0.25"), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.0), vl1TauForBatch("0,0.08,0.12", 8), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.08), vl1TauForBatch("0,0.08,0.12", 32), 1e-6);
    try t.expectApproxEqAbs(@as(f32, 0.12), vl1TauForBatch("0,0.08,0.12", 64), 1e-6);
    try t.expectEqual(@as(u32, 4), computeVl1KCap(&.{ 0.9, 0.9, 0.9, 0.9 }, 0.25));
    try t.expectEqual(@as(u32, 2), computeVl1KCap(&.{ 0.8, 0.5, 0.5, 0.9 }, 0.25)); // 0.8 -> 0.4 -> 0.2 < 0.25 at j=2
    try t.expectEqual(@as(u32, 0), computeVl1KCap(&.{ 0.1, 0.9 }, 0.25));

    try t.expectEqual(@as(u64, 0), v28GraphFingerprint(0, false, false));
    try t.expect(v28GraphFingerprint(1, false, false) != v28GraphFingerprint(2, false, false));
    try t.expect(v28GraphFingerprint(0, true, false) != v28GraphFingerprint(0, true, true));

    clearVl1Caps();
    recordVl1Cap(0x1234, 42, 777, 4, 2);
    try t.expectEqual(@as(?u32, 2), lookupVl1Cap(0x1234, 42, 777, 4));
    try t.expectEqual(@as(?u32, null), lookupVl1Cap(0x1234, 42, 778, 4));
    try t.expectEqual(@as(?u32, null), lookupVl1Cap(0x1234, 99, 777, 4));
    beginActiveVl1(&.{ 1, 1, 1, 0, 0 });
    try t.expectEqualSlices(u8, &.{ 1, 1, 1, 0, 0 }, activeVl1Slice(5).?);
    try t.expectEqual(@as(?[]const u8, null), activeVl1Slice(4));
    endActiveVl1();
    try t.expectEqual(@as(?[]const u8, null), activeVl1Slice(5));
}
