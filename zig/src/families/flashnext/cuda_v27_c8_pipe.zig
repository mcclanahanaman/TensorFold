//! V27 Track C1 (`TF_THOR_V27_C8_PIPE=1`, strictly default OFF, 100% lossless 0-ULP):
//! - Extends V26's 1-step-ahead async GPU `PipeRing` cleanly to `B = 2..8` concurrent streams (`PipeRingB8`),
//!   eliminating per-step host blocking syncs with seamless `B=1 <-> B=2..8` and mid-batch EOS transitions.
//! - Slim pinned async D2H (`rows * 16 B` vs `200 KiB`) for greedy `C8` verification draws.
//! - Routes `C8` grouped verification (`M = 24..64`) onto zero-bank-conflict 2-CTA/SM `nat16_v26` and 20-SM wave-filled `qmmf_rht4`.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const v26_pipe = @import("cuda_v26_m1_pipe.zig");

const vocab = wt.vocab;
const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };

pub const v27_lossless_env = "TF_THOR_V27_LOSSLESS";
pub const c8_pipe_env = "TF_THOR_V27_C8_PIPE";
pub const c8_row_bucket_env = "TF_THOR_V27_C8_ROW_BUCKET";
pub const max_b: usize = 8;
/// Wave-3A C8 speculative verify row buckets (8-row aligned to M_TILE=16 / MoE nat16_v26):
/// collapses fluctuating C8 verify batches M=31..43 (13 shapes) into 3 steady graph shapes {32, 40, 48}.
pub const c8_verify_row_buckets = [_]usize{ 16, 24, 32, 40, 48, 56, 64 };
/// Wave-3A C8 per-lane widest buckets: collapses heterogeneous per-lane widths (e.g. 4..8) into 1 shape (8).
pub const c8_verify_widest_buckets = [_]usize{ 8, 16, 24, 32, 64 };
pub const c8_bucket_capture_after: u8 = 2;

pub fn parseFlagWithMaster(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific != null) return v26_pipe.parseOptInFlag(specific);
    return v26_pipe.parseOptInFlag(master);
}

pub fn c8PipeEnabledFor(v: ?[]const u8) bool {
    return v26_pipe.parseOptInFlag(v);
}

pub fn c8PipeEnabledForEnv(specific: ?[]const u8, master: ?[]const u8) bool {
    return parseFlagWithMaster(specific, master);
}

pub fn c8PipeEnabled() bool {
    const v = if (std.c.getenv(c8_pipe_env)) |p| std.mem.span(p) else null;
    const m = if (std.c.getenv(v27_lossless_env)) |p| std.mem.span(p) else null;
    return c8PipeEnabledForEnv(v, m);
}

pub fn c8RowBucketEnabledFor(specific: ?[]const u8, master: ?[]const u8) bool {
    return parseFlagWithMaster(specific, master);
}

pub fn c8RowBucketEnabled() bool {
    const v = if (std.c.getenv(c8_row_bucket_env)) |p| std.mem.span(p) else null;
    const m = if (std.c.getenv(v27_lossless_env)) |p| std.mem.span(p) else null;
    return c8RowBucketEnabledFor(v, m);
}

pub fn c8VerifyRowBucket(active_rows: usize) usize {
    if (active_rows == 0) return 0;
    for (c8_verify_row_buckets) |b| if (active_rows <= b) return b;
    return active_rows;
}

pub fn c8VerifyWidestBucket(widest: usize) usize {
    if (widest == 0) return 0;
    for (c8_verify_widest_buckets) |b| if (widest <= b) return b;
    return widest;
}

/// True iff this multi-lane speculative verify pass should pad `[active_rows .. bucket_rows)` with `-1` sentinel
/// `RLANE` masking so `B = 2..8` verify rounds replay ~95%+ CUDA graphs with ZERO KV/GDN/PLE/logit pollution.
pub fn c8CanBucketVerify(
    row_bucket_on: bool,
    n_lanes: usize,
    active_rows: usize,
    max_cap_rows: usize,
    dev_ok: bool,
    has_gpu_ple: bool,
) bool {
    if (!row_bucket_on or !dev_ok or !has_gpu_ple) return false;
    if (n_lanes < 2 or n_lanes > max_b) return false;
    if (active_rows <= n_lanes or active_rows > 64) return false;
    const b = c8VerifyRowBucket(active_rows);
    return b <= max_cap_rows;
}

/// True iff `cuda_moe_native` should keep `M = 1..64` (`C8` verify) on `tile=16` zero-bank-conflict `nat16_v26`
/// instead of switching to 1-CTA/SM bank-conflicting `tile=32` (`b36_min_rows=32`) at `n = 32..64`.
pub fn c8MoeUseTile16For(c8_pipe_on: bool, n: usize, has_nat16_v26: bool) bool {
    return c8_pipe_on and has_nat16_v26 and n >= 1 and n <= 64;
}

/// Returns slim D2H byte count (`rows * 16 B`) for greedy-only `drawsManyEx` when `TF_THOR_V27_C8_PIPE=1`,
/// or `0` to preserve exact V26 full-buffer download behavior.
/// V27 Track C1 (`TF_THOR_V27_C8_PIPE=1`): Gate variable-width speculative C8 shared-graph capture
/// (`lanes in 2..8`, `rows > lanes`, where ~55 transient `(rows, widest)` shapes trigger 14 ms
/// `cuGraphInstantiateWithFlags` / `cuMemAlloc_v2` stalls totaling 836.8 ms on Gate-0 Nsys!) to `12` hits,
/// while keeping stationary plain `B=2..8` (`rows == lanes`) and solo `lanes == 1` immediate/unchanged.
pub const c8_spec_capture_after: u8 = 12;

pub fn c8SharedCaptureAfterFor(rows: u32, lanes: u32, base: u8, c8_pipe_on: bool) u8 {
    return c8SharedCaptureAfterEx(rows, lanes, base, c8_pipe_on, false);
}

pub fn c8SharedCaptureAfterEx(rows: u32, lanes: u32, base: u8, c8_pipe_on: bool, c8_row_bucket_on: bool) u8 {
    if (lanes >= 2 and lanes <= max_b and rows > lanes) {
        if (c8_row_bucket_on and rows <= 64) return @min(base, c8_bucket_capture_after);
        if (c8_pipe_on) return @max(base, c8_spec_capture_after);
    }
    return base;
}

pub fn c8DrawBatchSlimBytesFor(c8_pipe_on: bool, greedy: bool, k: usize, rows: usize) usize {
    if (!c8_pipe_on or !greedy or k != 0 or rows == 0) return 0;
    return rows * 16;
}

/// True iff every stream in a `B=2..8` pipelined batch would waste a trailing step past budget or `seq.cap`.
pub fn shouldSkipFinalBatchQueue(
    prompt_lens: []const usize,
    emitted_lens: []const usize,
    budgets_left: []const i64,
    positions: []const u64,
    seq_feds: []const usize,
    seq_caps: []const usize,
) bool {
    if (prompt_lens.len == 0) return true;
    var all_done = true;
    for (0..prompt_lens.len) |i| {
        if (seq_feds[i] >= seq_caps[i]) return true; // never OOB any stream's KV cache
        if (!v26_pipe.shouldSkipFinalQueue(
            prompt_lens[i],
            emitted_lens[i],
            budgets_left[i],
            positions[i],
            seq_feds[i],
            seq_caps[i],
        )) all_done = false;
    }
    return all_done;
}

/// Lazy pinned host ring + fixed-address `dev_best [max_b, 4] f32` + non-timing CUDA event ring
/// for `B = 2..8` 1-step-ahead async GPU-pipelined greedy decode (`0` bytes allocated when flag OFF).
pub const PipeRingB8 = struct {
    pub const slots: usize = 16;
    pub const row_bytes: usize = 16; // [4]f32 ([top, lse, idx_bits, 0])
    pub const slot_bytes: usize = max_b * row_bytes; // 128 B
    pub const total_host_bytes: usize = slots * slot_bytes; // 2048 B
    pub const dev_best_bytes: usize = slot_bytes; // 128 B

    pub const SlotMeta = struct {
        active: bool = false,
        synced: bool = false,
        fed_next: bool = false,
        count: u8 = 0,
        attn_mode: u8 = 0, // 0=none, 1=attn64 LaneMeta, 2=legacy lanes_tab
        handles: [max_b]u64 = @splat(0),
        stream_keys: [max_b]usize = @splat(0),
        seq_gens: [max_b]u64 = @splat(0),
        lane_read: [max_b]bool = @splat(false),
    };

    pub const ReadResult = struct {
        token: u32,
        fed_next: bool,
        stream_key: usize,
        seq_gen: u64,
    };

    host: ?cuda.HostBuffer = null,
    dev_best: ?cuda.DeviceBuffer = null,
    events: [slots]?cuda.Event = @splat(null),
    meta: [slots]SlotMeta = @splat(.{}),
    next_slot: usize = 0,
    last_active_slot: ?usize = null,

    pub fn initLazy(self: *PipeRingB8, d: *const cuda.Driver) !void {
        if (self.host != null) return;
        var hbuf = try cuda.HostBuffer.alloc(d, total_host_bytes);
        errdefer hbuf.free();
        @memset(hbuf.bytes, 0);
        var dbuf = try cuda.DeviceBuffer.alloc(d, dev_best_bytes);
        errdefer dbuf.free();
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
        self.host = hbuf;
        self.dev_best = dbuf;
    }

    pub fn deinit(self: *PipeRingB8) void {
        for (&self.events) |*ev_opt| {
            if (ev_opt.*) |*ev| ev.deinit();
            ev_opt.* = null;
        }
        if (self.dev_best) |*b| b.free();
        if (self.host) |*b| b.free();
        self.dev_best = null;
        self.host = null;
        self.meta = @splat(.{});
        self.next_slot = 0;
        self.last_active_slot = null;
    }

    pub fn devBestPtr(self: *const PipeRingB8) u64 {
        return if (self.dev_best) |b| b.ptr else 0;
    }

    pub fn hasPending(self: *const PipeRingB8) bool {
        return self.last_active_slot != null;
    }

    pub fn lastAttnMode(self: *const PipeRingB8) u8 {
        const last = self.last_active_slot orelse return 0;
        return self.meta[last].attn_mode;
    }

    /// True iff `handles[0..B]` is the exact immediately-preceding unchained GPU batch for the same
    /// `(stream_keys[0..B], seq_gens[0..B])` in identical lane order.
    pub fn canChainBatch(
        self: *const PipeRingB8,
        handles: []const u64,
        stream_keys: []const usize,
        seq_gens: []const u64,
    ) bool {
        if (handles.len < 2 or handles.len > max_b or handles.len != stream_keys.len or handles.len != seq_gens.len) return false;
        const last = self.last_active_slot orelse return false;
        const m = self.meta[last];
        if (!m.active or m.fed_next or m.count != handles.len) return false;
        for (0..handles.len) |i| {
            if (m.handles[i] != handles[i] or m.stream_keys[i] != stream_keys[i] or m.seq_gens[i] != seq_gens[i]) return false;
        }
        return true;
    }

    /// Mark the batch owning `handle0` as having fed its GPU outputs directly into step `k+1`,
    /// so `readHandle` advances each lane's host `seq.history`.
    pub fn markFedNextBatch(self: *PipeRingB8, handle0: u64) void {
        for (&self.meta) |*m| {
            if (m.active and m.count > 0 and m.handles[0] == handle0) {
                m.fed_next = true;
                return;
            }
        }
    }

    /// Enqueue async `B * 16` byte D2H from fixed `dev_best` into pinned `host[slot]` + record non-timing event.
    pub fn recordAsyncBatch(
        self: *PipeRingB8,
        handles: []const u64,
        stream: cuda.Stream,
        stream_keys: []const usize,
        seq_gens: []const u64,
        attn_mode: u8,
    ) !void {
        if (handles.len < 2 or handles.len > max_b or handles.len != stream_keys.len or handles.len != seq_gens.len) return error.Invalid;
        try self.initLazy(stream.d);
        const slot = self.next_slot;
        self.next_slot = (self.next_slot + 1) % slots;
        if (self.meta[slot].active) {
            if (!self.meta[slot].synced) if (self.events[slot]) |ev| try ev.synchronize();
            self.meta[slot] = .{};
            if (self.last_active_slot == slot) self.last_active_slot = null;
        }
        const nbytes = handles.len * row_bytes;
        const dst = self.host.?.bytes[slot * slot_bytes ..][0..nbytes];
        try stream.d.check(
            stream.d.api.cuMemcpyDtoHAsync_v2(dst.ptr, self.dev_best.?.ptr, nbytes, stream.handle),
            "cuMemcpyDtoHAsync_v2",
        );
        try self.events[slot].?.record(stream);
        var m: SlotMeta = .{
            .active = true,
            .synced = false,
            .fed_next = false,
            .count = @intCast(handles.len),
            .attn_mode = attn_mode,
        };
        for (0..handles.len) |i| {
            m.handles[i] = handles[i];
            m.stream_keys[i] = stream_keys[i];
            m.seq_gens[i] = seq_gens[i];
            m.lane_read[i] = false;
        }
        self.meta[slot] = m;
        self.last_active_slot = slot;
    }

    /// Synchronize the owning batch event ONCE per batch, read lane `i`'s argmax token, and release the slot
    /// once every lane in that batch has been read. Returns `null` if `handle` is not tracked in this ring.
    pub fn readHandle(self: *PipeRingB8, handle: u64) !?ReadResult {
        for (&self.meta, 0..) |*m, slot| {
            if (!m.active) continue;
            const cnt: usize = m.count;
            for (0..cnt) |i| {
                if (m.handles[i] == handle and !m.lane_read[i]) {
                    if (!m.synced) {
                        try self.events[slot].?.synchronize();
                        m.synced = true;
                    }
                    const bytes = self.host.?.bytes[slot * slot_bytes + i * row_bytes ..][0..row_bytes];
                    const reduced: [4]f32 = @bitCast(bytes.*);
                    m.lane_read[i] = true;
                    var any_unread = false;
                    for (0..cnt) |j| {
                        if (!m.lane_read[j]) {
                            any_unread = true;
                            break;
                        }
                    }
                    if (!any_unread) {
                        m.active = false;
                        if (self.last_active_slot == slot) self.last_active_slot = null;
                    }
                    const tok = try full.pickBest(reduced);
                    return .{
                        .token = tok,
                        .fed_next = m.fed_next,
                        .stream_key = m.stream_keys[i],
                        .seq_gen = m.seq_gens[i],
                    };
                }
            }
        }
        return null;
    }

    /// Prevent a freshly recycled host handle from aliasing any unread stale lane entry.
    pub fn clearHostHandle(self: *PipeRingB8, handle: u64) void {
        for (&self.meta, 0..) |*m, slot| {
            if (!m.active) continue;
            const cnt: usize = m.count;
            for (0..cnt) |i| {
                if (m.handles[i] == handle and !m.lane_read[i]) {
                    if (!m.synced) if (self.events[slot]) |ev| ev.synchronize() catch {};
                    m.synced = true;
                    m.lane_read[i] = true;
                    var any_unread = false;
                    for (0..cnt) |j| if (!m.lane_read[j]) { any_unread = true; break; };
                    if (!any_unread) {
                        m.active = false;
                        if (self.last_active_slot == slot) self.last_active_slot = null;
                    }
                    return;
                }
            }
        }
    }

    /// Synchronize the most recent GPU batch and disallow GPU chaining while keeping unread tokens readable.
    pub fn drain(self: *PipeRingB8) !void {
        const last = self.last_active_slot orelse return;
        self.last_active_slot = null;
        if (!self.meta[last].synced) {
            if (self.events[last]) |ev| try ev.synchronize();
            for (&self.meta) |*m| if (m.active) { m.synced = true; };
        }
    }

    /// Clear `stream_key` for a released stream across all active slots so no read can touch a freed stream.
    pub fn invalidateSeq(self: *PipeRingB8, stream_key: usize, seq_gen: u64) void {
        for (&self.meta) |*m| {
            if (!m.active) continue;
            for (0..m.count) |i| {
                if (m.stream_keys[i] == stream_key and (seq_gen == 0 or m.seq_gens[i] == seq_gen)) {
                    m.stream_keys[i] = 0;
                }
            }
        }
    }
};


test {
    _ = @import("cuda_v27_c8_pipe_test.zig");
}
