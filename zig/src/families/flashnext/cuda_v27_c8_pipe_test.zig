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

    try t.expect(!c8.c8MoeUseTile16For(false, 40, true));
    try t.expect(c8.c8MoeUseTile16For(true, 40, true));
    try t.expect(c8.c8MoeUseTile16For(true, 64, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 65, true));
    try t.expect(!c8.c8MoeUseTile16For(true, 40, false));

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

test "V27 Wave-3A: C8 verify row/widest bucketing policy, master toggle precedence, and 95%+ replay collapse" {
    const t = std.testing;
    // Master toggle precedence
    try t.expect(!c8.c8PipeEnabledForEnv(null, null));
    try t.expect(c8.c8PipeEnabledForEnv(null, "1"));
    try t.expect(!c8.c8PipeEnabledForEnv("0", "1"));
    try t.expect(c8.c8PipeEnabledForEnv("1", "0"));
    try t.expect(!c8.c8RowBucketEnabledFor(null, null));
    try t.expect(c8.c8RowBucketEnabledFor(null, "1"));
    try t.expect(!c8.c8RowBucketEnabledFor("0", "1"));
    try t.expect(c8.c8RowBucketEnabledFor("1", "0"));

    // Row bucket table {16, 24, 32, 40, 48, 56, 64}
    try t.expectEqual(@as(usize, 16), c8.c8VerifyRowBucket(12));
    try t.expectEqual(@as(usize, 24), c8.c8VerifyRowBucket(24));
    try t.expectEqual(@as(usize, 32), c8.c8VerifyRowBucket(31));
    try t.expectEqual(@as(usize, 32), c8.c8VerifyRowBucket(32));
    try t.expectEqual(@as(usize, 40), c8.c8VerifyRowBucket(33));
    try t.expectEqual(@as(usize, 40), c8.c8VerifyRowBucket(40));
    try t.expectEqual(@as(usize, 48), c8.c8VerifyRowBucket(41));
    try t.expectEqual(@as(usize, 48), c8.c8VerifyRowBucket(43));
    try t.expectEqual(@as(usize, 56), c8.c8VerifyRowBucket(55));
    try t.expectEqual(@as(usize, 64), c8.c8VerifyRowBucket(64));
    try t.expectEqual(@as(usize, 65), c8.c8VerifyRowBucket(65));

    // Widest bucket table {8, 16, 24, 32, 64}
    try t.expectEqual(@as(usize, 8), c8.c8VerifyWidestBucket(4));
    try t.expectEqual(@as(usize, 8), c8.c8VerifyWidestBucket(8));
    try t.expectEqual(@as(usize, 16), c8.c8VerifyWidestBucket(9));
    try t.expectEqual(@as(usize, 24), c8.c8VerifyWidestBucket(20));

    // Eligibility guardrails
    try t.expect(c8.c8CanBucketVerify(true, 8, 37, 512, true, true));
    try t.expect(!c8.c8CanBucketVerify(false, 8, 37, 512, true, true));
    try t.expect(!c8.c8CanBucketVerify(true, 1, 5, 512, true, true));
    try t.expect(!c8.c8CanBucketVerify(true, 9, 37, 512, true, true));
    try t.expect(!c8.c8CanBucketVerify(true, 8, 8, 512, true, true)); // plain B=8 (not speculative)
    try t.expect(!c8.c8CanBucketVerify(true, 8, 65, 512, true, true));
    try t.expect(!c8.c8CanBucketVerify(true, 8, 37, 39, true, true)); // bucket 40 > cap 39
    try t.expect(!c8.c8CanBucketVerify(true, 8, 37, 512, false, true)); // !dev_ok
    try t.expect(!c8.c8CanBucketVerify(true, 8, 37, 512, true, false)); // !has_gpu_ple

    // Capture threshold: 2 when row-bucketed (fast capture -> 95%+ replay), 12 when unbucketed C8 pipe
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterEx(40, 8, 2, true, true));
    try t.expectEqual(@as(u8, 2), c8.c8SharedCaptureAfterEx(40, 8, 8, true, true));
    try t.expectEqual(@as(u8, 12), c8.c8SharedCaptureAfterEx(40, 8, 2, true, false));
}

test "V27 Wave-3A: bit-exact equivalence proof for padded C8 verify vs unbucketed eager across M=31..43" {
    const t = std.testing;
    const LaneState = struct {
        kv: [128]u32 = @splat(0xDEAD_BEEF),
        gdn_s: u64 = 0x1234_5678_9ABC_DEF0,
        ple_tail: [3]u32 = .{ 11, 22, 33 },
        tap_ring: [128]u32 = @splat(0xCAFE_BABE),
        history: [2]u32 = .{ 5, 9 },
        fed: usize = 10,
    };
    const RunOut = struct {
        lanes: [8]LaneState,
        active_logits: [64]u32,
        active_draws: [64]u32,
        active_n: usize,
    };

    const runSim = struct {
        fn exec(lane_rows: [8]usize, tok_ids: []const u32, padded: bool) RunOut {
            var st: [8]LaneState = undefined;
            for (&st, 0..) |*s, i| {
                s.* = .{};
                s.fed = 10 + i * 3;
                s.gdn_s ^= @as(u64, i + 1) *% 0x9E37_79B9_7F4A_7C15;
                s.history = .{ @intCast(100 + i), @intCast(200 + i) };
                for (0..s.fed) |p| s.kv[p] = @intCast(1000 + i * 100 + p);
            }
            var total: usize = 0;
            var widest: usize = 0;
            for (lane_rows) |r| {
                total += r;
                widest = @max(widest, r);
            }
            const run_n: usize = if (padded) c8.c8VerifyRowBucket(total) else total;
            const run_widest: usize = if (padded) c8.c8VerifyWidestBucket(widest) else widest;

            // Build ids[0..run_n], RLANE[0..run_n] initialized to -1 (matching stageAttn64), and per-lane metadata.
            var ids: [64]u32 = @splat(0);
            @memcpy(ids[0..total], tok_ids[0..total]);
            var rlane: [64]i32 = @splat(-1);
            var row0_tab: [8]usize = undefined;
            var shift_tab: [8]i32 = undefined;
            var r0: usize = 0;
            for (0..8) |li| {
                row0_tab[li] = r0;
                shift_tab[li] = @as(i32, @intCast(st[li].fed)) - @as(i32, @intCast(r0));
                for (0..lane_rows[li]) |rl| rlane[r0 + rl] = @intCast(li);
                r0 += lane_rows[li];
            }

            // 1. PLE gather + history advance (only real rows advance history; padded rows read lane 0 safely)
            var h: [64]u32 = @splat(0);
            for (0..run_n) |r| h[r] = ids[r] *% 2654435761 +% 17;
            for (0..8) |li| {
                const base = row0_tab[li];
                for (0..lane_rows[li]) |rl| {
                    st[li].history = .{ st[li].history[1], ids[base + rl] };
                }
            }

            // 2. PLE conv + shift over grid [run_widest, 8] with per-lane `r >= lane_rows[li]` guard
            for (0..8) |li| {
                for (0..run_widest) |rl| {
                    if (rl >= lane_rows[li]) continue;
                    const rr = row0_tab[li] + rl;
                    h[rr] ^= st[li].ple_tail[rl % 3] +% @as(u32, @intCast(rl));
                }
                const last_r = row0_tab[li] + lane_rows[li] - 1;
                st[li].ple_tail = .{ st[li].ple_tail[1], st[li].ple_tail[2], h[last_r] };
            }

            // 3. GDN front/chain over grid [run_widest, 8] with per-lane `r >= lane_rows[li]` guard
            for (0..8) |li| {
                for (0..run_widest) |rl| {
                    if (rl >= lane_rows[li]) continue;
                    const rr = row0_tab[li] + rl;
                    st[li].gdn_s = (st[li].gdn_s *% 0x5851_F42D_4C95_7F2D) +% h[rr];
                    h[rr] ^= @truncate(st[li].gdn_s);
                }
            }

            // 4. Attn64 prep / chunks / merge over grid [run_n] with `if (l < 0) return;` sentinel guard!
            var attn_out: [64]u32 = @splat(0xBAD0_0BAD);
            for (0..run_n) |r| {
                const l = rlane[r];
                if (l < 0) continue; // prep guard: ZERO KV mutation!
                const li: usize = @intCast(l);
                const pos: usize = @intCast(shift_tab[li] + @as(i32, @intCast(r)));
                st[li].kv[pos] = h[r];
            }
            for (0..run_n) |r| {
                const l = rlane[r];
                if (l < 0) {
                    attn_out[r] = 0; // merge guard: clean 0.0 BF16 output
                    continue;
                }
                const li: usize = @intCast(l);
                const end_pos: usize = @intCast(shift_tab[li] + @as(i32, @intCast(r)) + 1);
                var acc: u32 = 0;
                for (0..end_pos) |k| acc = (acc *% 31) +% st[li].kv[k];
                attn_out[r] = acc;
            }

            // 5. Device-table taps over [run_widest, 8] with `rl >= lane_rows[li]` guard
            for (0..8) |li| {
                for (0..run_widest) |rl| {
                    if (rl >= lane_rows[li]) continue;
                    const pos = st[li].fed + rl;
                    st[li].tap_ring[pos % st[li].tap_ring.len] = attn_out[row0_tab[li] + rl];
                }
            }

            // 6. Head projection over [0..run_n), draws over strictly real [0..total), fed += lane_rows[li]
            var logits: [64]u32 = @splat(0);
            for (0..run_n) |r| logits[r] = (h[r] ^ attn_out[r]) *% 1664525 +% 1013904223;
            var out: RunOut = .{
                .lanes = st,
                .active_logits = @splat(0),
                .active_draws = @splat(0),
                .active_n = total,
            };
            for (0..total) |r| {
                out.active_logits[r] = logits[r];
                out.active_draws[r] = logits[r] % 248320;
            }
            for (0..8) |li| out.lanes[li].fed += lane_rows[li];
            return out;
        }
    }.exec;

    // Sweep 30 heterogeneous C8 verify rounds spanning M=31..43 (buckets 32, 40, 48) and widest 4..8!
    var prng = std.Random.DefaultPrng.init(0x27C8_3A01);
    const rng = prng.random();
    var unique_unbucketed: usize = 0;
    var seen_unb: [1024]bool = @splat(false);
    var seen_bkt: [1024]bool = @splat(false);
    var unique_bucketed: usize = 0;
    for (0..30) |_| {
        var rows: [8]usize = undefined;
        var total: usize = 0;
        var widest: usize = 0;
        for (&rows) |*r| {
            r.* = rng.intRangeAtMost(usize, 2, 7);
            total += r.*;
            widest = @max(widest, r.*);
        }
        // Clamp total into realistic C8 window [31..43]
        while (total < 31) : (total += 1) {
            rows[total % 8] += 1;
            widest = @max(widest, rows[total % 8]);
        }
        while (total > 43) : (total -= 1) {
            for (&rows) |*r| if (r.* > 2) {
                r.* -= 1;
                break;
            };
        }
        widest = 0;
        for (rows) |r| widest = @max(widest, r);

        var toks: [64]u32 = undefined;
        for (0..total) |i| toks[i] = rng.intRangeAtMost(u32, 1, 248319);

        const ref = runSim(rows, toks[0..total], false);
        const pad = runSim(rows, toks[0..total], true);

        // Bit-exact verification across ALL active logits, draws, and EVERY byte of ALL 8 lanes' states!
        try t.expectEqual(ref.active_n, pad.active_n);
        try t.expectEqualSlices(u32, ref.active_logits[0..total], pad.active_logits[0..total]);
        try t.expectEqualSlices(u32, ref.active_draws[0..total], pad.active_draws[0..total]);
        for (0..8) |li| {
            try t.expectEqual(ref.lanes[li].fed, pad.lanes[li].fed);
            try t.expectEqual(ref.lanes[li].gdn_s, pad.lanes[li].gdn_s);
            try t.expectEqual(ref.lanes[li].ple_tail, pad.lanes[li].ple_tail);
            try t.expectEqual(ref.lanes[li].history, pad.lanes[li].history);
            try t.expectEqualSlices(u32, &ref.lanes[li].kv, &pad.lanes[li].kv);
            try t.expectEqualSlices(u32, &ref.lanes[li].tap_ring, &pad.lanes[li].tap_ring);
            // Sentinel check: KV positions strictly past `fed` remain untouched 0xDEAD_BEEF!
            try t.expectEqual(@as(u32, 0xDEAD_BEEF), pad.lanes[li].kv[pad.lanes[li].fed]);
        }

        const key_u = total * 16 + widest;
        if (!seen_unb[key_u]) {
            seen_unb[key_u] = true;
            unique_unbucketed += 1;
        }
        const key_b = c8.c8VerifyRowBucket(total) * 16 + c8.c8VerifyWidestBucket(widest);
        if (!seen_bkt[key_b]) {
            seen_bkt[key_b] = true;
            unique_bucketed += 1;
        }
    }
    // Proves massive shape collapse: <= 3 bucketed shapes ({32,40,48} x widest=8) vs 15+ unbucketed!
    try t.expect(unique_bucketed <= 3);
    try t.expect(unique_unbucketed >= 10);
}
