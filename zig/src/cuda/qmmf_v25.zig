//! V25 A1 decode saturation: strictly bit-exact (0-bit-diff) MXFP8 Split-K/BN=32/64 kernels,
//! gated behind default-OFF TF_THOR_V25_QMMF_SPLITK=1.
const std = @import("std");
const q = @import("qmmf.zig");
const launch_ = @import("launch.zig");
const Driver = @import("driver.zig").Driver;
const Function = @import("module.zig").Function;
const Stream = @import("stream.zig").Stream;

pub const splitk_env = "TF_THOR_V25_QMMF_SPLITK";

pub fn flagOnFor(val: ?[]const u8) bool {
    const raw = val orelse return false;
    const s = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

pub fn splitKEnabled() bool {
    return flagOnFor(if (std.c.getenv(splitk_env)) |p| std.mem.span(p) else null);
}

pub fn mx8Shared(bn: u32, stages: u32) u32 {
    const stage = (16 * q.group * 2 + bn * q.group + bn * 2 + 127) / 128 * 128;
    const partials = (bn / 32) * 4 * 128 * 4;
    return @max(stages * stage, partials);
}

pub const Mx8Set = struct {
    n32_s3_p_f32: Function,
    n64_s2_p_bf16: Function,
    n32_s3_p_bf16: Function,
};

pub const Set = struct {
    mx8: ?Mx8Set = null,
};

pub const Winner = enum {
    n32_s3_p_f32,
    n64_s2_p_bf16,
    n32_s3_p_bf16,
};

pub const Plan = struct {
    winner: Winner,
    bn: u32,
    stages: u32,
    sk: u32,
    reduce: bool,
};

pub fn apply(l: *q.Lane, d: *const Driver) void {
    const cap = d.currentCapability() catch 0;
    if (!splitKEnabled() or cap < 90) return;
    const f_out = l.mod.function("tf_qmmf_v25_mx8_n32_s3_p_f32") catch return;
    f_out.allowDynamicShared(mx8Shared(32, 3)) catch return;
    const f_up = l.mod.function("tf_qmmf_v25_mx8_n64_s2_p_bf16") catch return;
    f_up.allowDynamicShared(mx8Shared(64, 2)) catch return;
    const f_in = l.mod.function("tf_qmmf_v25_mx8_n32_s3_p_bf16") catch return;
    f_in.allowDynamicShared(mx8Shared(32, 3)) catch return;
    l.v25 = .{ .mx8 = .{ .n32_s3_p_f32 = f_out, .n64_s2_p_bf16 = f_up, .n32_s3_p_bf16 = f_in } };
}

/// Strictly selects proven 0-bit-diff Phase-2D winners at exact baseline K-slices.
pub fn planMxfp8(w: q.Weight, out: q.Out, has_part: bool) ?Plan {
    if (w.k == 0 or w.k % q.group != 0) return null;
    const sk = q.slices(w);
    if (sk == 0 or (w.k / q.group) % sk != 0) return null;

    if (out == .f32 and sk == 8 and has_part and ((w.n == 2048 and w.k == 4096) or (w.n <= 512 and w.k >= 4096))) {
        return .{ .winner = .n32_s3_p_f32, .bn = 32, .stages = 3, .sk = 8, .reduce = true };
    }
    if (out == .bf16 and sk == 1 and w.n >= 4096 and w.k <= 512) {
        return .{ .winner = .n64_s2_p_bf16, .bn = 64, .stages = 2, .sk = 1, .reduce = false };
    }
    if (out == .bf16 and sk == 1 and w.n >= 8192 and w.k >= 1024) {
        return .{ .winner = .n32_s3_p_bf16, .bn = 32, .stages = 3, .sk = 1, .reduce = false };
    }
    return null;
}

pub fn dispatchMxfp8(
    set: Set,
    l: q.Lane,
    s: Stream,
    x: u64,
    ldx: usize,
    m: usize,
    w: q.Weight,
    y: u64,
    out: q.Out,
    part: u64,
) !bool {
    const mx8 = set.mx8 orelse return false;
    if (m == 0 or m > 16 or w.mode != .mxfp8) return false;
    const p = planMxfp8(w, out, part != 0) orelse return false;

    const f = switch (p.winner) {
        .n32_s3_p_f32 => mx8.n32_s3_p_f32,
        .n64_s2_p_bf16 => mx8.n64_s2_p_bf16,
        .n32_s3_p_bf16 => mx8.n32_s3_p_bf16,
    };
    const tiles_n = (w.n + p.bn - 1) / p.bn;

    var args: launch_.Args = .{};
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(if (p.reduce) part else @as(u64, 0));
    args.add(@as(i32, @intCast(m)));
    args.add(@as(i32, @intCast(w.n)));
    args.add(@as(i32, @intCast(w.k)));
    args.add(@as(i32, @intCast(p.sk)));
    args.add(@as(i32, @intCast(w.npad)));
    args.add(@as(i32, @intCast(if (m == 1) w.k else ldx)));
    args.add(@as(i32, 1));

    try launch_.launch(f, .{
        .grid = .{ .x = @intCast(tiles_n), .y = 1, .z = p.sk },
        .block = .{ .x = 128, .y = 1, .z = 1 },
        .shared = mx8Shared(p.bn, p.stages),
        .pdl = l.pdl,
    }, s, &args);

    if (p.reduce) {
        const total: usize = m * w.n;
        var r: launch_.Args = .{};
        r.add(part);
        r.add(y);
        r.add(@as(i64, @intCast(total)));
        r.add(@as(i32, @intCast(p.sk)));
        r.add(w.scale);
        try launch_.launch(l.reduce[@backingInt(out)], .{
            .grid = .{ .x = @intCast((total + 255) / 256), .y = 1, .z = 1 },
            .block = .{ .x = 256, .y = 1, .z = 1 },
            .pdl = l.pdl,
        }, s, &r);
    }
    return true;
}

test "V25 A1 flags default OFF and planMxfp8 matches strictly 0-bit-diff winners at baseline SK" {
    const t = std.testing;
    try t.expect(!flagOnFor(null));
    try t.expect(!flagOnFor("0"));
    try t.expect(flagOnFor("1"));
    try t.expectEqual(@as(u32, 12672), mx8Shared(32, 3));
    try t.expectEqual(@as(u32, 12544), mx8Shared(64, 2));

    const out_proj: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 2048, .k = 4096, .npad = 2048 };
    const p_out = planMxfp8(out_proj, .f32, true).?;
    try t.expectEqual(Winner.n32_s3_p_f32, p_out.winner);
    try t.expectEqual(@as(u32, 8), p_out.sk);
    try t.expect(p_out.reduce);
    try t.expect(planMxfp8(out_proj, .f32, false) == null);

    const hc_down: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 260, .k = 8192, .npad = 384 };
    const p_down = planMxfp8(hc_down, .f32, true).?;
    try t.expectEqual(Winner.n32_s3_p_f32, p_down.winner);
    try t.expectEqual(@as(u32, 8), p_down.sk);

    const hc_up: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 8192, .k = 256, .npad = 8192 };
    const p_up = planMxfp8(hc_up, .bf16, true).?;
    try t.expectEqual(Winner.n64_s2_p_bf16, p_up.winner);
    try t.expectEqual(@as(u32, 1), p_up.sk);

    const gdn_in: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 12352, .k = 2048, .npad = 12416 };
    const p_gdn = planMxfp8(gdn_in, .bf16, true).?;
    try t.expectEqual(Winner.n32_s3_p_bf16, p_gdn.winner);
    try t.expectEqual(@as(u32, 1), p_gdn.sk);

    const attn_in: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 9856, .k = 2048, .npad = 9856 };
    try t.expect(planMxfp8(attn_in, .bf16, true) == null);
}

test "V25 A1 dispatchMxfp8 launches exact grids, SMEM, reduce_kernel, and baseline fallbacks" {
    const t = std.testing;
    const abi = @import("abi.zig");
    const driver = @import("driver.zig");
    const Trace = struct {
        var calls: usize = 0;
        var last_id: usize = 0;
        var gx: u32 = 0;
        var gz: u32 = 0;
        var smem: u32 = 0;
        var red_calls: usize = 0;
        fn launchEx(c: *const abi.LaunchConfig, f: abi.Function, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (@intFromPtr(f.?) == 999) { red_calls += 1; return abi.success; }
            calls += 1;
            last_id = @intFromPtr(f.?);
            gx = c.grid_x;
            gz = c.grid_z;
            smem = c.shared_bytes;
            return abi.success;
        }
        fn launch(f: abi.Function, grid_x: c_uint, _: c_uint, grid_z: c_uint, _: c_uint, _: c_uint, _: c_uint, shared_bytes: c_uint, _: abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            if (@intFromPtr(f.?) == 999) { red_calls += 1; return abi.success; }
            calls += 1;
            last_id = @intFromPtr(f.?);
            gx = grid_x;
            gz = grid_z;
            smem = shared_bytes;
            return abi.success;
        }
    };
    var drv: driver.Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuLaunchKernelEx = Trace.launchEx;
    drv.api.cuLaunchKernel = Trace.launch;
    const s: Stream = .{ .d = &drv, .handle = null };
    const red: Function = .{ .d = &drv, .handle = @ptrFromInt(999) };
    var lane: q.Lane = undefined;
    lane.pdl = false;
    lane.clusters = true;
    lane.reduce = @splat(red);
    const set: Set = .{ .mx8 = .{
        .n32_s3_p_f32 = .{ .d = &drv, .handle = @ptrFromInt(101) },
        .n64_s2_p_bf16 = .{ .d = &drv, .handle = @ptrFromInt(102) },
        .n32_s3_p_bf16 = .{ .d = &drv, .handle = @ptrFromInt(103) },
    } };

    const out_proj: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 2048, .k = 4096, .npad = 2048 };
    Trace.calls = 0; Trace.red_calls = 0;
    try t.expect(try dispatchMxfp8(set, lane, s, 0x1000, 4096, 1, out_proj, 0x2000, .f32, 0x3000));
    try t.expectEqual(@as(usize, 101), Trace.last_id);
    try t.expectEqual(@as(usize, 1), Trace.red_calls);
    try t.expectEqual(@as(u32, 64), Trace.gx);
    try t.expectEqual(@as(u32, 8), Trace.gz);
    try t.expectEqual(mx8Shared(32, 3), Trace.smem);

    const hc_down: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 260, .k = 8192, .npad = 384 };
    Trace.calls = 0; Trace.red_calls = 0;
    try t.expect(try dispatchMxfp8(set, lane, s, 0x1000, 8192, 6, hc_down, 0x2000, .f32, 0x3000));
    try t.expectEqual(@as(u32, 9), Trace.gx);
    try t.expectEqual(@as(u32, 8), Trace.gz);
    try t.expectEqual(@as(usize, 1), Trace.red_calls);

    const hc_up: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 8192, .k = 256, .npad = 8192 };
    Trace.calls = 0; Trace.red_calls = 0;
    try t.expect(try dispatchMxfp8(set, lane, s, 0x1000, 256, 1, hc_up, 0x2000, .bf16, 0x3000));
    try t.expectEqual(@as(usize, 102), Trace.last_id);
    try t.expectEqual(@as(u32, 128), Trace.gx);
    try t.expectEqual(@as(u32, 1), Trace.gz);
    try t.expectEqual(@as(usize, 0), Trace.red_calls);

    const gdn_in: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 12352, .k = 2048, .npad = 12416 };
    Trace.calls = 0; Trace.red_calls = 0;
    try t.expect(try dispatchMxfp8(set, lane, s, 0x1000, 2048, 1, gdn_in, 0x2000, .bf16, 0x3000));
    try t.expectEqual(@as(usize, 103), Trace.last_id);
    try t.expectEqual(@as(u32, 386), Trace.gx);
    try t.expectEqual(@as(u32, 1), Trace.gz);

    const attn_in: q.Weight = .{ .mode = .mxfp8, .codes = 1, .scales = 2, .n = 9856, .k = 2048, .npad = 9856 };
    try t.expect(!(try dispatchMxfp8(set, lane, s, 0x1000, 2048, 6, attn_in, 0x2000, .bf16, 0x3000)));
}
