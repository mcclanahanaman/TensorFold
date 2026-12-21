//! Plain cross-stream sharing has its own capability, without widening a stream's verification window.
const std = @import("std");
const setup = @import("config.zig");
const Engine = @import("engine.zig").Engine;
const be = @import("backend.zig");
const sm = @import("stream.zig");
const fake = @import("fake.zig");
const a = std.testing.allocator;

const Watch = struct {
    var inner_verify: *const fn (*anyopaque, []const be.Window, []be.Verified) anyerror!void = undefined;
    var inner_queue: *const fn (*anyopaque, *sm.Stream, be.Feed, u64) anyerror!u64 = undefined;
    var widest: usize = 0;
    var queues: usize = 0;
    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        widest = @max(widest, windows.len);
        for (windows) |w| try std.testing.expectEqual(@as(usize, 1), w.rows());
        try inner_verify(ptr, windows, out);
    }
    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, position: u64) !u64 {
        queues += 1;
        return inner_queue(ptr, s, feed, position);
    }
};
const Result = struct { tokens: [4][32]u32 = undefined, widest: usize, queues: usize };
fn run(n: usize, sharing: bool, sampled: bool, drafts: bool, staggered: bool) !Result {
    var target: fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var backend = target.backend();
    var hooks = backend.vtable.*;
    Watch.inner_verify = hooks.verify;
    Watch.inner_queue = hooks.queue;
    Watch.widest = 0;
    Watch.queues = 0;
    hooks.verify = Watch.verify;
    hooks.queue = Watch.queue;
    backend.vtable = &hooks;
    var cfg = try setup.Config.init(a, .{ .plain_share = sharing, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 4, .max_streams = 4 }, 16, 15);
    defer cfg.deinit(a);
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(a, &cfg, backend, clock.clock());
    defer engine.deinit();
    var streams: [4]sm.Stream = undefined;
    const prompt = [_]u32{ 1, 5, 9, 2, 8, 3, 7 };
    for (streams[0..n], 0..) |*s, i| s.* = try sm.Stream.init(a, .{ .id = "plain", .prompt = prompt[0 .. 3 + i], .max_new = 32, .drafts = drafts, .sampling = if (sampled) .{ .seed = 7 + i, .temperature = 0.7, .top_k = 20, .top_p = 0.95 } else null });
    defer for (streams[0..n]) |*s| s.deinit(a);
    for (streams[0..n], 0..) |*s, i| {
        try engine.addStream(s);
        if (staggered and i == 0) for (0..4) |_| try engine.step();
    }
    var steps: usize = 0;
    while (engine.activeCount() > 0) : (steps += 1) {
        if (steps > 256) return error.RoundLoopDidNotFinish;
        try engine.step();
    }
    var result: Result = .{ .widest = Watch.widest, .queues = Watch.queues };
    for (streams[0..n], 0..) |*s, i| {
        try std.testing.expectEqual(@as(usize, 32), s.emitted().len);
        @memcpy(&result.tokens[i], s.emitted());
    }
    try std.testing.expectEqual(@as(usize, 0), target.drafts_calls);
    try std.testing.expectEqual(@as(u64, 0), engine.drafted);
    return result;
}

test "plain sharing: width one may share streams without increasing drafts or copies" {
    var c = try setup.Config.init(a, .{ .plain_share = true, .gpu_tokens = true, .hidden_rows = true, .batch_rows = 4, .max_streams = 4 }, 16, 15);
    defer c.deinit(a);
    try std.testing.expect(c.family_streams and c.pipelined);
    try std.testing.expectEqual(@as(u32, 4), c.batch_streams);
    try std.testing.expectEqual(@as(u32, 1), c.family_width);
    try std.testing.expectEqual(@as(u32, 1), c.base_width);
    try std.testing.expectEqual(@as(u32, 0), c.max_copy);
    try std.testing.expectEqual(@as(u32, 0), c.most_drafts);
    try std.testing.expect(!c.family_mtp);
    for ([_]setup.Model{
        .{ .hidden_rows = true },
        .{ .plain_share = true },
        .{ .plain_share = true, .hidden_rows = true, .streams_exact = false },
    }) |m| {
        var off = try setup.Config.init(a, m, 16, 15);
        defer off.deinit(a);
        try std.testing.expect(!off.family_streams);
        try std.testing.expectEqual(@as(u32, 1), off.batch_streams);
    }
}

test "plain sharing: synchronous streams equal pipelined solo and keep the lone path" {
    for ([_]bool{ false, true }) |sampled| for ([_]bool{ false, true }) |drafts| {
        for ([_]usize{ 1, 2, 3, 4 }) |n| for ([_]bool{ false, true }) |staggered| {
            const before = try run(n, false, sampled, drafts, staggered);
            const after = try run(n, true, sampled, drafts, staggered);
            for (0..n) |i| try std.testing.expectEqualSlices(u32, &before.tokens[i], &after.tokens[i]);
            if (n > 1) try std.testing.expectEqual(n, after.widest) else {
                try std.testing.expectEqual(@as(usize, 0), after.widest);
                try std.testing.expectEqual(before.queues, after.queues);
            }
        };
    };
}

test "V27 C1: B=1 -> B=8 -> B=4 -> B=1 & mid-batch EOS queue_many exact token equivalence" {
    const QmWatch = struct {
        var inner_queue: *const fn (*anyopaque, *sm.Stream, be.Feed, u64) anyerror!u64 = undefined;
        var qm_calls: usize = 0;
        var max_qm_b: usize = 0;
        var saw_b8: bool = false;
        var saw_b4: bool = false;

        fn queueMany(
            ptr: *anyopaque,
            ss: []const *sm.Stream,
            feeds: []const be.Feed,
            positions: []const u64,
            out_handles: []u64,
        ) !bool {
            if (ss.len < 2 or ss.len > 8) return false;
            // Mimic shouldSkipFinalBatchQueue: skip queuing a wasted step when any stream is on its final token
            for (ss) |s| if (s.budgetLeft() <= 1) return false;
            qm_calls += 1;
            max_qm_b = @max(max_qm_b, ss.len);
            if (ss.len == 8) saw_b8 = true;
            if (ss.len == 4) saw_b4 = true;
            for (ss, feeds, positions, out_handles) |s, fd, pos, *oh| {
                oh.* = try inner_queue(ptr, s, fd, pos);
            }
            return true;
        }
    };

    const RunOut = struct {
        lens: [8]usize = @splat(0),
        toks: [8][40]u32 = undefined,
        qm_calls: usize = 0,
        saw_b8: bool = false,
        saw_b4: bool = false,
    };

    const runScenario = struct {
        fn go(enable_qm: bool, sampled: bool) !RunOut {
            var target: fake.Fake = .{ .gpa = a };
            defer target.deinit();
            var backend = target.backend();
            var hooks = backend.vtable.*;
            QmWatch.inner_queue = hooks.queue;
            QmWatch.qm_calls = 0;
            QmWatch.max_qm_b = 0;
            QmWatch.saw_b8 = false;
            QmWatch.saw_b4 = false;
            if (enable_qm) hooks.queue_many = QmWatch.queueMany;
            backend.vtable = &hooks;

            var cfg = try setup.Config.init(a, .{
                .plain_share = true,
                .gpu_tokens = true,
                .hidden_rows = true,
                .batch_rows = 8,
                .max_streams = 8,
            }, 16, 15);
            defer cfg.deinit(a);
            var clock: fake.FixedClock = .{};
            var engine = Engine.init(a, &cfg, backend, clock.clock());
            defer engine.deinit();

            const prompt = [_]u32{ 1, 5, 9, 2, 8, 3, 7, 4, 6, 10 };
            // Budgets create exact transitions: B=1 (solo warmup) -> B=8 -> B=4 (4 finish early) -> B=1 (last survivor)
            const budgets = [8]u32{ 36, 12, 12, 12, 12, 24, 24, 24 };
            var streams: [8]sm.Stream = undefined;
            for (&streams, 0..) |*s, i| {
                // Stream 5 also carries an early stop token matching fake's deterministic sequence to exercise mid-batch EOS!
                s.* = try sm.Stream.init(a, .{
                    .id = "v27c8",
                    .prompt = prompt[0 .. 3 + (i % 5)],
                    .max_new = budgets[i],
                    .drafts = false,
                    .sampling = if (sampled) .{ .seed = 100 + i, .temperature = 0.7, .top_k = 16, .top_p = 0.95 } else null,
                });
            }
            defer for (&streams) |*s| s.deinit(a);

            // Start B=1 solo for 3 steps, then burst in streams 1..7 -> B=8!
            try engine.addStream(&streams[0]);
            for (0..3) |_| try engine.step();
            var batch7: [7]*sm.Stream = undefined;
            for (1..8) |i| batch7[i - 1] = &streams[i];
            var errs: [7]?anyerror = @splat(null);
            var done: [7]bool = @splat(false);
            engine.addStreams(&batch7, &errs, &done);
            for (errs) |err| if (err) |e| return e;

            var steps: usize = 0;
            while (engine.activeCount() > 0) : (steps += 1) {
                if (steps > 256) return error.RoundLoopDidNotFinish;
                try engine.step();
            }

            var out: RunOut = .{
                .qm_calls = QmWatch.qm_calls,
                .saw_b8 = QmWatch.saw_b8,
                .saw_b4 = QmWatch.saw_b4,
            };
            for (&streams, 0..) |*s, i| {
                out.lens[i] = s.emitted().len;
                try std.testing.expectEqual(@as(usize, budgets[i]), out.lens[i]);
                @memcpy(out.toks[i][0..out.lens[i]], s.emitted());
            }
            return out;
        }
    }.go;

    for ([_]bool{ false, true }) |sampled| {
        const base = try runScenario(false, sampled);
        const v27_res = try runScenario(true, sampled);
        try std.testing.expectEqual(@as(usize, 0), base.qm_calls);
        try std.testing.expect(v27_res.qm_calls > 10);
        try std.testing.expect(v27_res.saw_b8);
        try std.testing.expect(v27_res.saw_b4);
        for (0..8) |i| {
            try std.testing.expectEqual(base.lens[i], v27_res.lens[i]);
            try std.testing.expectEqualSlices(u32, base.toks[i][0..base.lens[i]], v27_res.toks[i][0..v27_res.lens[i]]);
        }
    }
}
