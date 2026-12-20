//! V26 Track 1: Solo M=1 CUDA graph coverage fix (`TF_THOR_V26_M1_GRAPH_FIX=1`) and
//! 1-step-ahead async GPU decode pipelining (`TF_THOR_V26_M1_PIPE=1`).
//!
//! All new behaviors are strictly opt-in (default OFF) and preserve exact `0 ULP` bit-exact greedy parity.
const std = @import("std");
const cuda = @import("cuda");
const parts = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");
const window_graph = @import("cuda_window_graph.zig");

const vocab = wt.vocab;
const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };

/// Lever P1: Solo M=1 `PlainSoloChunk` on `e.graphs.plain_solo` (`lanes = &.{}`, `direct_best` into
/// `d_best_out`, in-graph GPU PLE gather, `capture_after = 1`, optional `pre_ple`/`post_ple` split) +
/// `sharedCaptureAfterV24` `lanes == 1, rows == 1 -> 1` fix. Strictly default OFF.
pub const m1_graph_fix_env = "TF_THOR_V26_M1_GRAPH_FIX";

/// Optional sub-toggle for `PlainSoloChunk` `pre_ple`/`post_ple` split-graph launch overlap.
/// Defaults ON when `M1_GRAPH_FIX=1` or `M1_PIPE=1` is active; set `0`/`false`/`off` to run monolithic.
pub const m1_graph_split_env = "TF_THOR_V26_M1_GRAPH_SPLIT";

/// Lever P2: 1-step-ahead async GPU pipelining for solo M=1 greedy plain decode (`facts().gpu_tokens = true`,
/// `queueFn`/`readFn` backed by `tf_thor_ple4_pipe_step` + `e.graphs.plain_solo` + `PipeRing`).
/// Strictly default OFF.
pub const m1_pipe_env = "TF_THOR_V26_M1_PIPE";

pub fn parseOptInFlag(v: ?[]const u8) bool {
    const s = v orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn parseDefaultOnFlag(v: ?[]const u8) bool {
    const s = v orelse return true;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (t.len == 0) return true;
    return !(std.mem.eql(u8, t, "0") or std.ascii.eqlIgnoreCase(t, "false") or std.ascii.eqlIgnoreCase(t, "off"));
}

pub fn m1GraphFixEnabledFor(v: ?[]const u8) bool {
    return parseOptInFlag(v);
}

pub fn m1GraphFixEnabled() bool {
    const v = if (std.c.getenv(m1_graph_fix_env)) |p| std.mem.span(p) else null;
    return m1GraphFixEnabledFor(v);
}

pub fn m1GraphSplitEnabledFor(v: ?[]const u8) bool {
    return parseDefaultOnFlag(v);
}

pub fn m1GraphSplitEnabled() bool {
    const v = if (std.c.getenv(m1_graph_split_env)) |p| std.mem.span(p) else null;
    return m1GraphSplitEnabledFor(v);
}

pub fn m1PipeEnabledFor(v: ?[]const u8) bool {
    return parseOptInFlag(v);
}

pub fn m1PipeEnabled() bool {
    const v = if (std.c.getenv(m1_pipe_env)) |p| std.mem.span(p) else null;
    return m1PipeEnabledFor(v);
}

/// Device scratch offsets inside `s.lanes_dev` for solo M=1 (`lanes.len == 0`) execution.
/// Strictly disjoint from `h2.cand.ptr`, `dev_ple_off..dev_roll_off`, and `DevTapJob[0..dev_max_lanes]`.
/// Multi-lane `PleLanesMetaLayout` only uses this region when `lanes.len > 0` after `PipeRing.drain()`.
pub const d_prev_toks_off: usize = window_graph.ple_lanes_meta_off; // [2]i32 (8 B, padded to 16 B)
pub const d_best_out_off: usize = window_graph.ple_lanes_meta_off + 16; // [4]f32 (16 B)
pub const scratch_end_off: usize = d_best_out_off + 16;

comptime {
    if (d_prev_toks_off % 16 != 0) @compileError("d_prev_toks_off must be 16-byte aligned");
    if (d_best_out_off % 16 != 0) @compileError("d_best_out_off must be 16-byte aligned");
    if (scratch_end_off > parts.lanes_dev_bytes) @compileError("v26 m1 pipe scratch exceeds lanes_dev_bytes");
}

/// True iff `queueFn` can safely skip launching a trailing decode step whose token will never be emitted
/// (either the already-pending token exhausts `budgetLeft()`, or `seq.fed` already reached `seq.cap`).
///
/// Accounts cleanly for all three `Engine.queueNext` call sites:
/// - `open.zig:480` and `engine.zig:474`: pending token not yet committed (`position > prompt_len + emitted_len` -> `uncommitted = 1`).
/// - `engine.zig:461` (`verify -> pipe` resume): `s.pending` already committed (`position == prompt_len + emitted_len` -> `uncommitted = 0`).
pub fn shouldSkipFinalQueue(
    prompt_len: usize,
    emitted_len: usize,
    budget_left: i64,
    position: u64,
    seq_fed: usize,
    seq_cap: usize,
) bool {
    if (seq_fed >= seq_cap) return true;
    const committed_end: u64 = @as(u64, @intCast(prompt_len)) + @as(u64, @intCast(emitted_len));
    const uncommitted: i64 = if (position > committed_end) 1 else 0;
    return budget_left <= uncommitted;
}

/// Pinned host ring + non-timing CUDA event ring for 1-step-ahead async M=1 greedy decode.
/// Lazy-allocated on first `recordAsync` (`0` bytes allocated when `TF_THOR_V26_M1_PIPE` is OFF).
pub const PipeRing = struct {
    pub const slots: usize = 16;
    pub const slot_bytes: usize = 16; // [4]f32 ([top, lse, idx_bits, 0])
    pub const total_bytes: usize = slots * slot_bytes;

    pub const SlotMeta = struct {
        handle: u64 = 0,
        active: bool = false,
        fed_next: bool = false,
        /// Stable `*lanes.Stream` address (as `usize`) — never a `HashMap` value pointer.
        stream_key: usize = 0,
        seq_gen: u64 = 0,
    };

    pub const ReadResult = struct {
        token: u32,
        fed_next: bool,
        stream_key: usize,
        seq_gen: u64,
    };

    host: ?cuda.HostBuffer = null,
    events: [slots]?cuda.Event = @splat(null),
    meta: [slots]SlotMeta = @splat(.{}),
    last_active_slot: ?usize = null,

    pub fn initLazy(self: *PipeRing, d: *const cuda.Driver) !void {
        if (self.host != null) return;
        var buf = try cuda.HostBuffer.alloc(d, total_bytes);
        errdefer buf.free();
        @memset(buf.bytes, 0);
        var created: usize = 0;
        errdefer {
            for (0..created) |i| {
                if (self.events[i]) |*ev| ev.deinit();
                self.events[i] = null;
            }
        }
        for (0..slots) |i| {
            self.events[i] = try cuda.Event.init(d, false);
            created += 1;
        }
        self.host = buf;
    }

    pub fn deinit(self: *PipeRing) void {
        for (&self.events) |*ev_opt| {
            if (ev_opt.*) |*ev| ev.deinit();
            ev_opt.* = null;
        }
        if (self.host) |*b| b.free();
        self.host = null;
        self.meta = @splat(.{});
        self.last_active_slot = null;
    }

    pub fn hasPending(self: *const PipeRing) bool {
        return self.last_active_slot != null;
    }

    /// True iff `handle` is the exact immediately-preceding unchained GPU step for `(stream_key, seq_gen)`,
    /// guaranteeing `s.ids[0]`, `d_prev_toks`, and `d_best_out` on GPU still hold step `k`'s exact outputs.
    pub fn canChainFrom(self: *const PipeRing, handle: u64, stream_key: usize, seq_gen: u64) bool {
        const last = self.last_active_slot orelse return false;
        const m = self.meta[last];
        return m.active and !m.fed_next and m.handle == handle and m.stream_key == stream_key and m.seq_gen == seq_gen;
    }

    /// Record that step `k+1` has been queued directly from step `k`'s GPU output on `stream`,
    /// so `readAsync(handle)` will advance host `seq.history` with `token_k`.
    pub fn markFedNext(self: *PipeRing, handle: u64) void {
        const idx: usize = @intCast(handle % slots);
        if (self.meta[idx].active and self.meta[idx].handle == handle) {
            self.meta[idx].fed_next = true;
        }
    }

    /// Ensure a newly issued host handle never aliases an unread stale async slot from 16 handles prior.
    pub fn clearHostHandle(self: *PipeRing, handle: u64) void {
        const idx: usize = @intCast(handle % slots);
        if (self.meta[idx].active) {
            if (self.events[idx]) |ev| ev.synchronize() catch {};
            self.meta[idx] = .{};
            if (self.last_active_slot == idx) self.last_active_slot = null;
        }
    }

    /// Enqueue async 16-byte D2H copy of `d_best_out` into pinned `host[idx]` and record non-timing event.
    pub fn recordAsync(
        self: *PipeRing,
        handle: u64,
        stream: cuda.Stream,
        d_best_out: u64,
        stream_key: usize,
        seq_gen: u64,
    ) !void {
        try self.initLazy(stream.d);
        const idx: usize = @intCast(handle % slots);
        if (self.meta[idx].active) {
            if (self.events[idx]) |ev| try ev.synchronize();
            self.meta[idx] = .{};
            if (self.last_active_slot == idx) self.last_active_slot = null;
        }
        const dst = self.host.?.bytes[idx * slot_bytes ..][0..slot_bytes];
        try stream.d.check(
            stream.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, d_best_out, slot_bytes, stream.handle),
            "cuMemcpyDtoHAsync",
        );
        try self.events[idx].?.record(stream);
        self.meta[idx] = .{
            .handle = handle,
            .active = true,
            .fed_next = false,
            .stream_key = stream_key,
            .seq_gen = seq_gen,
        };
        self.last_active_slot = idx;
    }

    /// Wait ONLY on `handle`'s event (allowing a newer chained step `k+1` to keep executing on GPU!),
    /// decode the greedy argmax token via `full.pickBest`, and release the slot.
    /// Returns `null` if `handle` is not an active async pipe handle (caller reads host `drawn` ring).
    pub fn readAsync(self: *PipeRing, handle: u64) !?ReadResult {
        const idx: usize = @intCast(handle % slots);
        const m = self.meta[idx];
        if (!m.active or m.handle != handle) return null;
        try self.events[idx].?.synchronize();
        const bytes = self.host.?.bytes[idx * slot_bytes ..][0..slot_bytes];
        const reduced: [4]f32 = @bitCast(bytes.*);
        self.meta[idx].active = false;
        if (self.last_active_slot == idx) self.last_active_slot = null;
        const tok = try full.pickBest(reduced);
        return .{
            .token = tok,
            .fed_next = m.fed_next,
            .stream_key = m.stream_key,
            .seq_gen = m.seq_gen,
        };
    }

    /// Synchronize the most recently queued async step on the CUDA stream (FIFO implies all prior steps
    /// finished too) and disallow chaining onto stale device state while keeping unread slots readable.
    pub fn drain(self: *PipeRing) !void {
        const last = self.last_active_slot orelse return;
        self.last_active_slot = null;
        if (self.events[last]) |ev| try ev.synchronize();
    }

    /// Clear `stream_key` for a stream being released so no subsequent read can touch a freed stream.
    pub fn invalidateSeq(self: *PipeRing, stream_key: usize, seq_gen: u64) void {
        for (&self.meta) |*m| {
            if (m.stream_key == stream_key and (seq_gen == 0 or m.seq_gen == seq_gen)) {
                m.stream_key = 0;
            }
        }
    }
};

// ---- CPU-only unit tests (CUDA_VISIBLE_DEVICES="") ------------------------------------------------------------

test "window graph: V26 M1 flags default OFF and split defaults ON when active" {
    const t = std.testing;
    try t.expect(!m1GraphFixEnabledFor(null));
    try t.expect(!m1GraphFixEnabledFor(""));
    try t.expect(!m1GraphFixEnabledFor("0"));
    try t.expect(!m1GraphFixEnabledFor("false"));
    try t.expect(m1GraphFixEnabledFor("1"));
    try t.expect(m1GraphFixEnabledFor(" true "));
    try t.expect(m1GraphFixEnabledFor("ON"));

    try t.expect(!m1PipeEnabledFor(null));
    try t.expect(!m1PipeEnabledFor("0"));
    try t.expect(m1PipeEnabledFor("1"));
    try t.expect(m1PipeEnabledFor("on"));

    try t.expect(m1GraphSplitEnabledFor(null));
    try t.expect(m1GraphSplitEnabledFor(""));
    try t.expect(m1GraphSplitEnabledFor("1"));
    try t.expect(!m1GraphSplitEnabledFor("0"));
    try t.expect(!m1GraphSplitEnabledFor("false"));
    try t.expect(!m1GraphSplitEnabledFor(" OFF "));
}

test "window graph: V26 M1 scratch offsets aligned and strictly within lanes_dev" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 0), d_prev_toks_off % 16);
    try t.expectEqual(@as(usize, 0), d_best_out_off % 16);
    try t.expectEqual(d_prev_toks_off + 16, d_best_out_off);
    try t.expect(scratch_end_off <= parts.lanes_dev_bytes);
}

test "window graph: V26 shouldSkipFinalQueue covers open, decode, verify-resume, answer_max, and seq_cap" {
    const t = std.testing;
    // open.zig:480 (prompt=10, emitted=0, position=11 -> uncommitted=1)
    try t.expect(shouldSkipFinalQueue(10, 0, 1, 11, 10, 11)); // max_new=1 -> skip
    try t.expect(!shouldSkipFinalQueue(10, 0, 3, 11, 10, 13)); // max_new=3 -> run

    // engine.zig:474 decode step 1 (prompt=10, emitted=1, position=12 -> uncommitted=1)
    try t.expect(!shouldSkipFinalQueue(10, 1, 2, 12, 11, 13)); // need t2 -> run
    // engine.zig:474 decode step 2 (prompt=10, emitted=2, position=13 -> uncommitted=1, budget_left=1)
    try t.expect(shouldSkipFinalQueue(10, 2, 1, 13, 12, 13)); // t2 exhausts max_new=3 -> skip wasted t3!

    // engine.zig:461 verify -> pipe resume (prompt=10, emitted=2, position=12 -> uncommitted=0, budget_left=1)
    try t.expect(!shouldSkipFinalQueue(10, 2, 1, 12, 11, 13)); // s.pending already committed, MUST compute t2!
    try t.expect(shouldSkipFinalQueue(10, 3, 0, 13, 12, 13)); // budget_left=0 -> skip

    // answer_max exhausted by pending token (emitted=50, max_new=100, answer budget_left=1, position=61)
    try t.expect(shouldSkipFinalQueue(10, 50, 1, 61, 60, 110));

    // seq_cap hit even if budget_left > 1
    try t.expect(shouldSkipFinalQueue(10, 2, 10, 13, 13, 13));
}

test "window graph: V26 PipeRing mock lifecycle: lazy alloc, chaining, fed_next, drain, wrap-around, teardown" {
    const t = std.testing;
    const abi = cuda.abi;

    const Fake = struct {
        var host_storage: [PipeRing.total_bytes]u8 align(16) = @splat(0);
        var dev_cand: [4]f32 = .{ 0, 0, 0, 0 };
        var host_allocs: usize = 0;
        var host_frees: usize = 0;
        var ev_creates: usize = 0;
        var ev_destroys: usize = 0;
        var ev_records: usize = 0;
        var ev_syncs: usize = 0;
        var d2h_copies: usize = 0;

        fn reset() void {
            host_storage = @splat(0);
            dev_cand = .{ 0, 0, 0, 0 };
            host_allocs = 0;
            host_frees = 0;
            ev_creates = 0;
            ev_destroys = 0;
            ev_records = 0;
            ev_syncs = 0;
            d2h_copies = 0;
        }

        fn setCand(tok: i32) void {
            dev_cand = .{ 12.5, 13.0, @bitCast(tok), 0.0 };
        }

        fn memHostAlloc(pp: *?*anyopaque, bytes: usize, _: c_uint) callconv(.c) abi.Result {
            if (bytes != PipeRing.total_bytes) return 1;
            host_allocs += 1;
            pp.* = @ptrCast(&host_storage);
            return 0;
        }
        fn memFreeHost(_: ?*anyopaque) callconv(.c) abi.Result {
            host_frees += 1;
            return 0;
        }
        fn evCreate(pe: *abi.Event, flags: c_uint) callconv(.c) abi.Result {
            if (flags != abi.event_disable_timing) return 1;
            ev_creates += 1;
            pe.* = @ptrFromInt(0x1000 + ev_creates);
            return 0;
        }
        fn evDestroy(_: abi.Event) callconv(.c) abi.Result {
            ev_destroys += 1;
            return 0;
        }
        fn evRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
            ev_records += 1;
            return 0;
        }
        fn evSync(_: abi.Event) callconv(.c) abi.Result {
            ev_syncs += 1;
            return 0;
        }
        fn d2hAsync(dst: ?*anyopaque, src: abi.DevicePtr, n: usize, _: abi.Stream) callconv(.c) abi.Result {
            if (n != PipeRing.slot_bytes or src != 0xCAFE0000) return 1;
            d2h_copies += 1;
            const out: [*]u8 = @ptrCast(dst.?);
            @memcpy(out[0..n], std.mem.asBytes(&dev_cand));
            return 0;
        }
    };

    Fake.reset();
    var d: cuda.Driver = undefined;
    d.api.cuMemHostAlloc = Fake.memHostAlloc;
    d.api.cuMemFreeHost = Fake.memFreeHost;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventDestroy_v2 = Fake.evDestroy;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventSynchronize = Fake.evSync;
    d.api.cuMemcpyDtoHAsync_v2 = Fake.d2hAsync;

    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(1) };
    var ring: PipeRing = .{};
    defer ring.deinit();

    // 0 allocations before first use
    try t.expect(!ring.hasPending());
    try t.expectEqual(@as(usize, 0), Fake.host_allocs);
    try t.expectEqual(@as(usize, 0), Fake.ev_creates);

    // Record step 0 (handle 10) for stream 0xAAA, gen 7 -> produces tok 42
    Fake.setCand(42);
    try ring.recordAsync(10, stream, 0xCAFE0000, 0xAAA, 7);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, PipeRing.slots), Fake.ev_creates);
    try t.expect(ring.hasPending());
    try t.expect(ring.canChainFrom(10, 0xAAA, 7));
    try t.expect(!ring.canChainFrom(10, 0xBBB, 7)); // wrong stream
    try t.expect(!ring.canChainFrom(10, 0xAAA, 8)); // wrong gen
    try t.expect(!ring.canChainFrom(9, 0xAAA, 7)); // wrong handle

    // Queue step 1 (handle 11) chained from handle 10 -> produces tok 99
    Fake.setCand(99);
    try ring.recordAsync(11, stream, 0xCAFE0000, 0xAAA, 7);
    ring.markFedNext(10);
    // Handle 10 is no longer last_active_slot (11 is)
    try t.expect(!ring.canChainFrom(10, 0xAAA, 7));
    try t.expect(ring.canChainFrom(11, 0xAAA, 7));

    // Read handle 10 while handle 11 remains active!
    const r10 = (try ring.readAsync(10)).?;
    try t.expectEqual(@as(u32, 42), r10.token);
    try t.expect(r10.fed_next);
    try t.expectEqual(@as(usize, 0xAAA), r10.stream_key);
    try t.expectEqual(@as(u64, 7), r10.seq_gen);
    try t.expect(ring.hasPending()); // handle 11 still pending!
    try t.expect((try ring.readAsync(10)) == null); // already consumed

    // Simulate landInflight on handle 11 (NOT chained -> fed_next == false)
    const r11 = (try ring.readAsync(11)).?;
    try t.expectEqual(@as(u32, 99), r11.token);
    try t.expect(!r11.fed_next);
    try t.expect(!ring.hasPending());

    // Simulate forcedNext drain + invalidateSeq + wrap-around over 40 handles
    Fake.setCand(777);
    try ring.recordAsync(12, stream, 0xCAFE0000, 0xAAA, 7);
    try ring.drain();
    try t.expect(!ring.hasPending());
    try t.expect(!ring.canChainFrom(12, 0xAAA, 7));
    ring.invalidateSeq(0xAAA, 7);
    const r12 = (try ring.readAsync(12)).?;
    try t.expectEqual(@as(u32, 777), r12.token);
    try t.expectEqual(@as(usize, 0), r12.stream_key); // invalidated cleanly!

    for (0..40) |step| {
        const h: u64 = 100 + step;
        Fake.setCand(@intCast(1000 + step));
        try ring.recordAsync(h, stream, 0xCAFE0000, 0xCCC, 9);
        const r = (try ring.readAsync(h)).?;
        try t.expectEqual(@as(u32, @intCast(1000 + step)), r.token);
    }

    ring.deinit();
    try t.expectEqual(@as(usize, 1), Fake.host_frees);
    try t.expectEqual(@as(usize, PipeRing.slots), Fake.ev_destroys);
}
