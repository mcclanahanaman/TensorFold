//! CPU-only unit tests (`CUDA_VISIBLE_DEVICES=""`) for V27 Track C1 (`TF_THOR_V27_C8_PIPE=1`).
const std = @import("std");
const cuda = @import("cuda");
const c8 = @import("cuda_v27_c8_pipe.zig");
const PipeRingB8 = c8.PipeRingB8;
const max_b = c8.max_b;

// ---- CPU-only unit tests (CUDA_VISIBLE_DEVICES="") ------------------------------------------------------------

test "V27 C1: TF_THOR_V27_C8_PIPE defaults OFF and policy helpers preserve V26 invariance when OFF" {
    const t = std.testing;
    try t.expect(!c8.c8PipeEnabledFor(null));
    try t.expect(!c8.c8PipeEnabledFor(""));
    try t.expect(!c8.c8PipeEnabledFor("0"));
    try t.expect(!c8.c8PipeEnabledFor("false"));
    try t.expect(c8.c8PipeEnabledFor("1"));
    try t.expect(c8.c8PipeEnabledFor(" true "));
    try t.expect(c8.c8PipeEnabledFor("ON"));

    // Strictly requires BOTH guards: 1 <= n <= 16 AND 2 <= lanes <= max_b (8)
    try t.expect(!c8.c8MoeUseTile16For(false, 8, 8, true));
    try t.expect(c8.c8MoeUseTile16For(true, 1, 2, true));
    try t.expect(c8.c8MoeUseTile16For(true, 8, 8, true));
    try t.expect(c8.c8MoeUseTile16For(true, 16, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 0, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 17, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 32, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 40, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 64, 8, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 8, 8, false));
    // Strictly excludes C32/C64 (lanes > max_b) and solo (lanes <= 1)
    try t.expect(!c8.c8MoeUseTile16For(true, 8, 0, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 8, 1, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 16, 1, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 16, 9, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 16, 32, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 16, 64, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 32, 32, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 64, 64, true));

    try t.expectEqual(@as(usize, 0), c8.c8DrawBatchSlimBytesFor(false, true, 0, 40));
    try t.expectEqual(@as(usize, 640), c8.c8DrawBatchSlimBytesFor(true, true, 0, 40));
    try t.expectEqual(@as(usize, 0), c8.c8DrawBatchSlimBytesFor(true, true, 20, 40));
    try t.expectEqual(@as(usize, 0), c8.c8DrawBatchSlimBytesFor(true, false, 0, 40));
}

test "V27 C1: PipeRingB8 mock lifecycle across B=1->8->4->1 transitions, mid-batch EOS, and exact slot indexing" {
    const t = std.testing;
    const abi = cuda.abi;
    const Fake = struct {
        var host_storage: [PipeRingB8.total_host_bytes]u8 align(16) = @splat(0);
        var dev_cands: [max_b][4]f32 = @splat(.{ 0, 0, 0, 0 });
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var dev_allocs: usize = 0;
        var dev_frees: usize = 0;
        var ev_creates: usize = 0;
        var ev_destroys: usize = 0;
        var ev_records: usize = 0;
        var ev_syncs: usize = 0;
        var d2h_copies: usize = 0;
        var last_d2h_bytes: usize = 0;

        fn reset() void {
            host_storage = @splat(0);
            dev_cands = @splat(.{ 0, 0, 0, 0 });
            host_allocs = 0;
            host_frees = 0;
            dev_allocs = 0;
            dev_frees = 0;
            ev_creates = 0;
            ev_destroys = 0;
            ev_records = 0;
            ev_syncs = 0;
            d2h_copies = 0;
            last_d2h_bytes = 0;
        }

        fn setBatch(toks: []const i32) void {
            for (toks, 0..) |tok, i| dev_cands[i] = .{ 11.0, 12.0, @bitCast(tok), 0.0 };
        }

        fn memHostAlloc(pp: *?*anyopaque, bytes: usize, _: c_uint) callconv(.c) abi.Result {
            if (bytes != PipeRingB8.total_host_bytes) return 1;
            host_allocs += 1;
            pp.* = @ptrCast(&host_storage);
            return 0;
        }
        fn memFreeHost(_: ?*anyopaque) callconv(.c) abi.Result { host_frees += 1; return 0; }
        fn memAlloc(p: *abi.DevicePtr, bytes: usize) callconv(.c) abi.Result {
            if (bytes != PipeRingB8.dev_best_bytes) return 1;
            dev_allocs += 1;
            p.* = 0xBEEF0000;
            return 0;
        }
        fn memFree(_: abi.DevicePtr) callconv(.c) abi.Result { dev_frees += 1; return 0; }
        fn evCreate(pe: *abi.Event, flags: c_uint) callconv(.c) abi.Result {
            if (flags != abi.event_disable_timing) return 1;
            ev_creates += 1;
            pe.* = @ptrFromInt(0x2000 + ev_creates);
            return 0;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result { ev_destroys += 1; return 0; }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result { ev_records += 1; return 0; }
        fn evSync(_: abi.Event) callconv(.c) abi.Result { ev_syncs += 1; return 0; }
        fn d2hAsync(dst: ?*anyopaque, src: abi.DevicePtr, n: usize, _: abi.Stream) callconv(.c) abi.Result {
            if (src != 0xBEEF0000 or n == 0 or n > PipeRingB8.slot_bytes) return 1;
            d2h_copies += 1;
            last_d2h_bytes = n;
            const out: [*]u8 = @ptrCast(dst.?);
            @memcpy(out[0..n], std.mem.asBytes(&dev_cands)[0..n]);
            return 0;
        }
    };

    Fake.reset();
    var d: cuda.Driver = undefined;
    d.api.cuMemHostAlloc = Fake.memHostAlloc;
    d.api.cuMemFreeHost = Fake.memFreeHost;
    d.api.cuMemAlloc_v2 = Fake.memAlloc;
    d.api.cuMemFree_v2 = Fake.memFree;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventDestroy_v2 = Fake.evDestroy;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventSynchronize = Fake.evSync;
    d.api.cuMemcpyDtoHAsync_v2 = Fake.d2hAsync;

    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var ring: PipeRingB8 = .{};
    defer ring.deinit();

    // 0 allocations before first B>=2 batch
    try t.expect(!ring.hasPending());
    try t.expectEqual(@as(usize, 0), Fake.host_allocs);
    try t.expectEqual(@as(usize, 0), Fake.dev_allocs);

    // Transition B=1 -> B=8: record step 0 for 8 streams
    const h0 = [_]u64{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const k8 = [_]usize{ 0x100, 0x200, 0x300, 0x400, 0x500, 0x600, 0x700, 0x800 };
    const g8 = [_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 };
    Fake.setBatch(&.{ 100, 101, 102, 103, 104, 105, 106, 107 });
    try ring.recordAsyncBatch(&h0, stream, &k8, &g8, 1);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, 1), Fake.dev_allocs);
    try t.expectEqual(@as(usize, 128), Fake.last_d2h_bytes);
    try t.expectEqual(@as(u8, 1), ring.lastAttnMode());
    try t.expect(ring.canChainBatch(&h0, &k8, &g8));

    // Chain step 1 at B=8 while step 0 is unread
    const h1 = [_]u64{ 20, 21, 22, 23, 24, 25, 26, 27 };
    Fake.setBatch(&.{ 200, 201, 202, 203, 204, 205, 206, 207 });
    try ring.recordAsyncBatch(&h1, stream, &k8, &g8, 1);
    ring.markFedNextBatch(h0[0]);
    try t.expect(!ring.canChainBatch(&h0, &k8, &g8));
    try t.expect(ring.canChainBatch(&h1, &k8, &g8));

    // Read all 8 handles from step 0 -> MUST perform exactly 1 event sync across all 8 reads!
    const syncs_before = Fake.ev_syncs;
    for (h0, 0..) |h, i| {
        const res = (try ring.readHandle(h)).?;
        try t.expectEqual(@as(u32, @intCast(100 + i)), res.token);
        try t.expect(res.fed_next);
        try t.expectEqual(k8[i], res.stream_key);
        try t.expectEqual(g8[i], res.seq_gen);
    }
    try t.expectEqual(syncs_before + 1, Fake.ev_syncs);
    try t.expect((try ring.readHandle(h0[0])) == null); // already consumed

    // Simulate mid-batch EOS on lanes 4..7: shrink B=8 -> B=4!
    for (4..8) |i| {
        ring.invalidateSeq(k8[i], g8[i]);
        const drop = (try ring.readHandle(h1[i])).?;
        try t.expectEqual(@as(usize, 0), drop.stream_key);
    }
    // Surviving lanes 0..3 cannot GPU-chain as B=4 onto B=8 slot -> canChainBatch is false!
    try t.expect(!ring.canChainBatch(h1[0..4], k8[0..4], g8[0..4]));
    // Surviving lanes 0..3 still read their already-computed step-1 tokens cleanly!
    for (0..4) |i| {
        const res = (try ring.readHandle(h1[i])).?;
        try t.expectEqual(@as(u32, @intCast(200 + i)), res.token);
        try t.expect(!res.fed_next);
    }
    try t.expect(!ring.hasPending());

    // Continue at B=4, then transition B=4 -> B=1 (3 streams EOS)
    const h2 = [_]u64{ 30, 31, 32, 33 };
    Fake.setBatch(&.{ 300, 301, 302, 303 });
    try ring.recordAsyncBatch(&h2, stream, k8[0..4], g8[0..4], 1);
    try t.expectEqual(@as(usize, 64), Fake.last_d2h_bytes);
    try ring.drain(); // e.g., B=4 -> B=1 handoff drains before solo M1_PIPE
    try t.expect(!ring.hasPending());
    // All 4 unread tokens remain readable after drain()!
    for (0..4) |i| {
        const res = (try ring.readHandle(h2[i])).?;
        try t.expectEqual(@as(u32, @intCast(300 + i)), res.token);
    }

    // Wrap-around stress over 36 consecutive B=2 batches
    for (0..36) |step| {
        const hb = [_]u64{ 1000 + step * 2, 1001 + step * 2 };
        Fake.setBatch(&.{ @intCast(500 + step), @intCast(600 + step) });
        try ring.recordAsyncBatch(&hb, stream, k8[0..2], g8[0..2], 2);
        const r0 = (try ring.readHandle(hb[0])).?;
        const r1 = (try ring.readHandle(hb[1])).?;
        try t.expectEqual(@as(u32, @intCast(500 + step)), r0.token);
        try t.expectEqual(@as(u32, @intCast(600 + step)), r1.token);
    }

    ring.deinit();
    try t.expectEqual(@as(usize, 1), Fake.host_frees);
    try t.expectEqual(@as(usize, 1), Fake.dev_frees);
    try t.expectEqual(@as(usize, PipeRingB8.slots), Fake.ev_destroys);
}

test "V27 C1: c8SharedCaptureAfterFor eliminates variable-width C8 speculative cuMemAlloc capture stalls" {
    const t = std.testing;
    // Default OFF: unchanged
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(40, 8, 2, false));
    // Opt-in ON: variable-width C8 speculative (rows > lanes, 2<=lanes<=8) defers rare shapes to 12 hits
    try t.expectEqual(@as(u8, 12), c8.c8SharedCaptureAfterFor(40, 8, 2, true));
    try t.expectEqual(@as(u8, 12), c8.c8SharedCaptureAfterFor(25, 4, 2, true));
    // Stationary plain B=2..8 (rows == lanes) and solo (lanes == 1) stay untouched!
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(8, 8, 2, true));
    try t.expectEqual(@as(u8, 1), c8.c8SharedCaptureAfterFor(1, 1, 1, true));
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(64, 16, 2, true));
}

test "V27 Wave-4A: master toggle TF_THOR_V27_LOSSLESS precedence for C8_PIPE" {
    const t = std.testing;
    try t.expect(!c8.c8PipeEnabledForEnv(null, null));
    try t.expect(c8.c8PipeEnabledForEnv(null, "1"));
    try t.expect(!c8.c8PipeEnabledForEnv("0", "1"));
    try t.expect(c8.c8PipeEnabledForEnv("1", "0"));
    // Unbucketed speculative C8 keeps 12-hit capture gate; plain B=8 and C32/C64 stay unchanged
    try t.expectEqual(@as(u8, 12), c8.c8SharedCaptureAfterFor(40, 8, 2, true));
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(8, 8, 2, true));
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(128, 32, 2, true));
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterFor(192, 64, 2, true));
}
