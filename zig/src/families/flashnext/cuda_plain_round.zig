//! Fast single-GPU Plain (--no-drafts) decode round: two-stage Head2 + GPU argmax/top-k + CUDA graph.
//! 100% bit-exact to Engine.round + tokenAt; falls back cleanly for TP, masks, host-logits, or wide sampling.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const batch = prompt.batch;
const pocket = @import("cuda_pocket.zig");
const mtp = @import("cuda_mtp.zig");
const draw = @import("cuda_mtp_draw.zig");
const head2 = @import("cuda_head2.zig");
const window_graph = @import("cuda_window_graph.zig");
const v26_pipe = @import("cuda_v26_m1_pipe.zig");
const v27_c8_pipe = @import("cuda_v27_c8_pipe.zig");
const wt = @import("cuda_prompt_wt.zig");
const be = lanes.backend;

const round_streams: usize = 128;
const vocab = wt.vocab;
const full = @import("core").proposal_rows.Scores{ .vocab = vocab, .logical = vocab, .stride = vocab };

/// TF_THOR_PLAIN_FAST=0 disables the single-GPU Head2 + graph plain round; default on for cc 11.0.
pub fn enabled(driver: *const cuda.Driver) bool {
    if (std.c.getenv("TF_THOR_PLAIN_FAST")) |v| return !std.mem.eql(u8, std.mem.span(v), "0");
    return (driver.currentCapability() catch 0) == 110;
}

/// Choose a shared Head2 k for a plain chunk (1: all greedy; k>1: all greedy or same top_k <= 64 with topkOn; 0: fallback).
pub fn chooseHeadK(wins: []const be.Window, at_window: []const usize, topk_on: bool) u8 {
    var k: u8 = 0;
    for (at_window) |wi| {
        const w = wins[wi];
        if (w.masks.len != 0) return 0;
        const sm = w.stream.sampling;
        if (!mtp.isSampled(sm)) {
            if (k == 0) k = 1;
            continue;
        }
        if (!topk_on or !draw.usable(sm.?)) return 0;
        const sk: u8 = @intCast(sm.?.top_k);
        if (k > 1 and k != sk) return 0;
        k = sk;
    }
    return k;
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

/// True iff `Head2.projectBest` will execute directly in solo M=1 (`cuda_batch_head.fast` + `head_k == 1` + no check)
/// and write `[1, 4] f32` directly into `hooks.head2_best`, skipping `fill_ninf_k` and `fn_row_best` (-104 us/tok).
fn canDirectBestN(p: anytype, h2: *const head2.Head2, head_k: u8, n: usize) bool {
    if (head_k != 1 or h2.check != null or n == 0) return false;
    if (p.m.head2 == null) return false;
    const w = p.m.head.native orelse return false;
    if (!head2.fastHeadEligible(head_k, p.m.collective != null, p.m.head.n, n)) return false;
    return w.mode == .bf16 and w.scale == 1.0 and cuda.qmmf.slices(w) == 1 and n < cuda.qmmf.prompt_rows;
}

fn canDirectBest(p: anytype, h2: *const head2.Head2, head_k: u8) bool {
    return canDirectBestN(p, h2, head_k, 1);
}

/// Stage solo M=1 (`lanes.len == 0`) inputs (`s.ids`, `s.pos`, and `d_prev_toks[0..2]` inside `s.lanes_dev`),
/// fence pinned uploads, mark `p.staged = true`, and advance host `seq.history`.
fn stagePlainSolo(p: anytype, ids: []const u32, pos0: usize) !void {
    const sc = p.s;
    if (ids.len != 1 or 1 > sc.cap) return error.UnexpectedTensor;
    try sc.ready();
    p.pos0 = pos0;
    const was = p.prepared;
    p.prepared = true;
    defer p.prepared = was;
    try p.stage(ids);
    const dev = sc.hostLanesDev();
    const prev_dst: []i32 = @alignCast(std.mem.bytesAsSlice(i32, dev[v26_pipe.d_prev_toks_off..][0..8]));
    prev_dst[0] = @intCast(p.seq.history[0]);
    prev_dst[1] = @intCast(p.seq.history[1]);
    try p.upload(sc.lanes_dev + v26_pipe.d_prev_toks_off, dev[v26_pipe.d_prev_toks_off..][0..8]);
    try sc.uploaded();
    @import("cuda_ple.zig").Ngram.advanceHistory(p.seq.history[0..], ids);
    p.staged = true;
}

/// V26 Track 1: Solo M=1 (`lanes.len == 0`) graph pass with in-graph GPU PLE4 gather (`d_prev_toks`),
/// direct `Head2` argmax into `d_best_out`, and optional `pre_ple`/`post_ple` split-graph launch overlap.
fn PlainSoloChunk(comptime P: type) type {
    return struct {
        const Self = @This();
        p: *P,
        ids: []const u32,
        pos0: usize,
        h2: *const head2.Head2,
        out: u64,
        d_prev_toks: u64,
        d_best_out: u64,
        head_k: u8,
        need_best_fallback: bool,
        need_topk: bool,
        split_enabled: bool,

        fn launchPle(r: Self) !void {
            const sc = r.p.s;
            try r.p.m.ngram.gatherGpuTokens(
                r.p.stream,
                sc.ids,
                r.d_prev_toks,
                0,
                0,
                sc.ple_emb,
                sc.ple_xs,
                1,
            );
        }

        fn launchPostHead(r: Self) !void {
            const st = r.p.stream;
            if (r.need_best_fallback) {
                var a: cuda.Args = .{};
                a.add(r.out);
                a.add(cint(vocab));
                a.add(@as(c_longlong, vocab));
                a.add(r.d_best_out);
                try cuda.launch.launch(r.h2.best_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, st, &a);
            }
            if (r.need_topk) {
                if (r.h2.topk_split) |ts| {
                    try ts.run(st, r.out, vocab, vocab, 1, r.head_k, r.h2.seeds_v.ptr, r.h2.seeds_c.ptr);
                } else {
                    var a: cuda.Args = .{};
                    a.add(r.out);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(cint(r.head_k));
                    a.add(r.h2.seeds_v.ptr);
                    a.add(r.h2.seeds_c.ptr);
                    try cuda.launch.launch(r.h2.topk_fn, .{ .grid = .{ .x = 1 }, .block = .{ .x = 1024 } }, st, &a);
                }
            }
        }

        pub fn run(r: Self) !void {
            r.p.split = .full;
            try r.launchPle();
            try r.p.chunk(r.ids, r.pos0, null);
            try r.launchPostHead();
        }

        pub fn wantsSplit(r: Self) bool {
            return r.split_enabled and r.p.m.layers.len > wt.ple_layer;
        }

        pub fn prePass(r: Self) Pre {
            return .{ .r = r };
        }

        pub fn postPass(r: Self) Post {
            return .{ .r = r };
        }

        pub const Pre = struct {
            r: Self,
            pub fn run(self: @This()) !void {
                self.r.p.split = .pre_ple;
                defer self.r.p.split = .full;
                try self.r.launchPle();
                try self.r.p.chunk(self.r.ids, self.r.pos0, null);
            }
        };

        pub const Post = struct {
            r: Self,
            pub fn run(self: @This()) !void {
                self.r.p.split = .post_ple;
                defer self.r.p.split = .full;
                try self.r.p.chunk(self.r.ids, self.r.pos0, null);
                try self.r.launchPostHead();
            }
        };
    };
}

/// V27 Track C1: Multi-lane B=2..8 graph pass with in-graph GPU PLE4 gather (`gatherGpuLanes`),
/// direct `Head2` argmax into fixed `d_best_out [B, 4] f32`, and optional `pre_ple`/`post_ple` split-graph overlap.
fn PlainBatchChunk(comptime P: type) type {
    return struct {
        const Self = @This();
        p: *P,
        ids: []const u32,
        h2: *const head2.Head2,
        out: u64,
        d_lane_of_row: u64,
        d_row_in_lane: u64,
        d_lane_prev: u64,
        d_best_out: u64,
        n: usize,
        need_best_fallback: bool,
        split_enabled: bool,

        fn launchPle(r: Self) !void {
            const sc = r.p.s;
            try r.p.m.ngram.gatherGpuLanes(
                r.p.stream,
                sc.ids,
                r.d_lane_of_row,
                r.d_row_in_lane,
                r.d_lane_prev,
                sc.ple_emb,
                sc.ple_xs,
                r.n,
            );
        }

        fn launchPostHead(r: Self) !void {
            if (r.need_best_fallback) {
                var a: cuda.Args = .{};
                a.add(r.out);
                a.add(cint(vocab));
                a.add(@as(c_longlong, vocab));
                a.add(r.d_best_out);
                try cuda.launch.launch(r.h2.best_fn, .{ .grid = .{ .x = @intCast(r.n) }, .block = .{ .x = 1024 } }, r.p.stream, &a);
            }
        }

        pub fn run(r: Self) !void {
            r.p.split = .full;
            try r.launchPle();
            try r.p.chunk(r.ids, 0, null);
            try r.launchPostHead();
        }

        pub fn wantsSplit(r: Self) bool {
            return r.split_enabled and r.p.m.layers.len > wt.ple_layer;
        }

        pub fn prePass(r: Self) Pre { return .{ .r = r }; }
        pub fn postPass(r: Self) Post { return .{ .r = r }; }

        pub const Pre = struct {
            r: Self,
            pub fn run(self: @This()) !void {
                self.r.p.split = .pre_ple;
                defer self.r.p.split = .full;
                try self.r.launchPle();
                try self.r.p.chunk(self.r.ids, 0, null);
            }
        };

        pub const Post = struct {
            r: Self,
            pub fn run(self: @This()) !void {
                self.r.p.split = .post_ple;
                defer self.r.p.split = .full;
                try self.r.p.chunk(self.r.ids, 0, null);
                try self.r.launchPostHead();
            }
        };
    };
}

fn PlainChunk(comptime P: type) type {
    return struct {
        p: *P,
        ids: []const u32,
        h2: *const head2.Head2,
        out: u64,
        n: usize,
        head_k: u8,
        need_best: bool,
        need_topk: bool,

        pub fn run(r: @This()) !void {
            try r.p.chunk(r.ids, 0, null);
            const st = r.p.stream;
            if (r.need_best) {
                var a: cuda.Args = .{};
                a.add(r.out);
                a.add(cint(vocab));
                a.add(@as(c_longlong, vocab));
                a.add(r.h2.cand.ptr);
                try cuda.launch.launch(r.h2.best_fn, .{ .grid = .{ .x = @intCast(r.n) }, .block = .{ .x = 1024 } }, st, &a);
            }
            if (r.need_topk) {
                if (r.h2.topk_split) |ts| {
                    try ts.run(st, r.out, vocab, vocab, r.n, r.head_k, r.h2.seeds_v.ptr, r.h2.seeds_c.ptr);
                } else {
                    var a: cuda.Args = .{};
                    a.add(r.out);
                    a.add(cint(vocab));
                    a.add(@as(c_longlong, vocab));
                    a.add(cint(r.head_k));
                    a.add(r.h2.seeds_v.ptr);
                    a.add(r.h2.seeds_c.ptr);
                    try cuda.launch.launch(r.h2.topk_fn, .{ .grid = .{ .x = @intCast(r.n) }, .block = .{ .x = 1024 } }, st, &a);
                }
            }
        }
    };
}

/// Run plain (non-drafting) windows in chunks of up to 32 streams; uses Head2 + GPU draw + CUDA graph when eligible.
pub fn run(self: anytype, comptime Tri: type, wins: []const be.Window, out: []be.Verified, seqs: []*prompt.Seq, ids: []const u32, at_window: []const usize) !void {
    const e = self.engine;
    const can_fast = self.ranks == null and e.head2 != null and enabled(e.driver) and !@import("cuda_batch_state.zig").verifyHostLogits();
    const topk_on = can_fast and head2.topkOn();
    var at: usize = 0;
    while (at < seqs.len) : (at += round_streams) {
        const n = @min(round_streams, seqs.len - at);
        const c_seqs = seqs[at..][0..n];
        const c_ids = ids[at..][0..n];
        const c_at = at_window[at..][0..n];
        const head_k: u8 = if (can_fast and n <= head2.max_rows) chooseHeadK(wins, c_at, topk_on) else 0;
        if (head_k == 0) {
            if (self.ranks) |r|
                try r.round(Tri, self.tri(), c_seqs, c_ids, self.logits.ptr)
            else
                try e.round(Tri, self.tri(), c_seqs, c_ids, self.logits.ptr);
            for (c_seqs, c_at) |q, wi| out[wi].sampled[0] = try self.tokenAt(q, wins[wi].stream, wins[wi].positions[0], wins[wi].masks);
            continue;
        }
        try runFast(self, Tri, wins, out, c_seqs, c_ids, c_at, head_k);
    }
}

fn runFast(self: anytype, comptime Tri: type, wins: []const be.Window, out: []be.Verified, seqs: []*prompt.Seq, ids: []const u32, at_window: []const usize, head_k: u8) !void {
    const e = self.engine;
    const h2 = e.head2.?;
    const n = seqs.len;
    var cap: usize = 0;
    var need_best = false;
    var need_topk = false;
    for (seqs, at_window) |q, wi| {
        if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
        cap = @max(cap, q.cap);
        if (mtp.isSampled(wins[wi].stream.sampling)) need_topk = true else need_best = true;
    }
    var lane_buf: [round_streams]batch.Lane = undefined;
    var untaught_buf: [round_streams]bool = undefined;
    var scale_buf: [round_streams]f32 = undefined;
    const s = try e.reserve(n);
    const scores = try e.reserveScores(cap, 1);
    for (seqs, lane_buf[0..n], untaught_buf[0..n]) |q, *l, *u| {
        l.* = .{ .seq = q.view(scores), .pos = q.fed, .rows = 1 };
        u.* = q.untaught;
    }
    const reads = pocket.reads(untaught_buf[0..n], scale_buf[0..n]);
    defer e.taught_rows = 0;
    if (reads == .some and e.pockets.mask() != 0) e.taught_rows = try e.pockets.rowScales(e.driver, e.stream, scale_buf[0..n]);
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = self.tri(),
        .k = &e.batch_k,
        .s = s,
        .m = if (reads == .none) e.shipped() else e.model(),
        .seq = lane_buf[0].seq,
        .lanes = lane_buf[0..n],
        .hooks = .{ .logits = .all, .logits_out = self.logits.ptr, .head_k = head_k },
    };
    const has_media = for (seqs) |q| {
        if (q.media != null) break true;
    } else false;
    defer @import("cuda_batch_taps.zig").clearDevStaged();
    var best_src: u64 = h2.cand.ptr;
    const use_v26_solo = n == 1 and v26_pipe.m1GraphFixEnabled() and
        window_graph.enabled() and window_graph.hasGpuPle(p.m.ngram) and
        p.m.pocket == null and !has_media and s.lanes_dev != 0;
    if (use_v26_solo) {
        const d_prev_toks = s.lanes_dev + v26_pipe.d_prev_toks_off;
        const d_best_out = s.lanes_dev + v26_pipe.d_best_out_off;
        const direct_best = need_best and canDirectBest(&p, h2, head_k);
        p.lanes = &.{};
        p.hooks.head2_best = if (direct_best) d_best_out else 0;
        const key = window_graph.Key.init(seqs[0], seqs[0].fed, 1, s, scores, @intFromPtr(p.m.layers.ptr), p.hooks);
        const solo_runner: PlainSoloChunk(batch.Pass(Tri)) = .{
            .p = &p,
            .ids = ids,
            .pos0 = seqs[0].fed,
            .h2 = h2,
            .out = self.logits.ptr,
            .d_prev_toks = d_prev_toks,
            .d_best_out = d_best_out,
            .head_k = head_k,
            .need_best_fallback = need_best and !direct_best,
            .need_topk = need_topk,
            .split_enabled = v26_pipe.m1GraphSplitEnabled(),
        };
        try stagePlainSolo(&p, ids, seqs[0].fed);
        try e.graphs.plain_solo.runCaptureAfter(e.gpa, e.stream.*, key, solo_runner, 1);
        if (need_best) best_src = d_best_out;
    } else {
        const runner: PlainChunk(batch.Pass(Tri)) = .{ .p = &p, .ids = ids, .h2 = h2, .out = self.logits.ptr, .n = n, .head_k = head_k, .need_best = need_best, .need_topk = need_topk };
        if (window_graph.enabled() and window_graph.sharedGraphAllowed(n) and p.m.pocket == null and !has_media) {
            const attn = @import("cuda_batch_lanes.zig").useAttn(&p, n);
            // encode need_best/need_topk in head_k high bits for graph slot isolation (head_k <= 64)
            const graph_hk: u8 = head_k | (@as(u8, @intFromBool(need_best)) << 7) | (@as(u8, @intFromBool(need_topk)) << 6);
            const key = window_graph.SharedKey.init(lane_buf[0..n], s, scores, @intFromPtr(p.m.layers.ptr), self.logits.ptr, attn, graph_hk);
            try window_graph.stageWindow(&p, ids, 0);
            try e.graphs.shared.run(e.gpa, e.stream.*, key, runner);
        } else {
            if (window_graph.hasGpuPle(p.m.ngram)) try window_graph.stageWindow(&p, ids, 0);
            try runner.run();
        }
    }
    try e.complete();
    if (h2.show) h2.report(e.stream.*);
    var best_host: [round_streams * 4]f32 = undefined;
    var vals_host: [round_streams * draw.topk_max]u16 = undefined;
    var cols_host: [round_streams * draw.topk_max]i32 = undefined;
    const d = e.stream.d;
    if (need_best) try cuda.memory.download(d, best_src, std.mem.sliceAsBytes(best_host[0 .. n * 4]));
    if (need_topk) {
        const k: usize = head_k;
        try cuda.memory.download(d, h2.seeds_v.ptr, std.mem.sliceAsBytes(vals_host[0 .. n * k]));
        try cuda.memory.download(d, h2.seeds_c.ptr, std.mem.sliceAsBytes(cols_host[0 .. n * k]));
    }
    for (seqs, at_window, 0..) |q, wi, r| {
        q.fed += 1;
        const w = wins[wi];
        const sm = w.stream.sampling;
        if (!mtp.isSampled(sm)) {
            out[wi].sampled[0] = full.pickBest(best_host[r * 4 ..][0..4].*) catch blk: {
                try cuda.memory.download(d, self.logits.ptr + r * vocab * 2, std.mem.sliceAsBytes(q.logits)[0 .. vocab * 2]);
                break :blk try self.tokenAt(q, w.stream, w.positions[0], w.masks);
            };
        } else {
            const k: usize = head_k;
            out[wi].sampled[0] = try draw.drawTopk(self.gpa, vals_host[r * k ..][0..k], cols_host[r * k ..][0..k], null, w.positions[0], sm.?);
        }
    }
}

/// True iff this solo M=1 stream is eligible for V26 Lever P2 async GPU-pipelined decode.
pub fn canPipelineM1(self: anytype, s: *const lanes.Stream, seq: *const prompt.Seq) bool {
    const e = self.engine;
    const h2 = e.head2 orelse return false;
    if (self.ranks != null or h2.show or !enabled(e.driver)) return false;
    if (@import("cuda_batch_state.zig").verifyHostLogits()) return false;
    if (mtp.isSampled(s.sampling) or seq.media != null) return false;
    if (!window_graph.enabled()) return false;
    const m = if (seq.untaught) e.shipped() else e.model();
    if (m.pocket != null) return false;
    return window_graph.hasGpuPle(m.ngram) and m.ngram.hasPipeStep();
}

/// V26 Lever P2: Launch one solo M=1 greedy plain decode step asynchronously on `e.stream.*` using
/// `e.graphs.plain_solo` and record its 16-byte async D2H + non-timing event into `self.pipe`.
/// When `chained == true`, invokes 1-thread GPU `tf_thor_ple4_pipe_step` with ZERO host sync and ZERO H2D upload.
pub fn launchPipelinedM1(
    self: anytype,
    comptime Tri: type,
    s: *lanes.Stream,
    seq: *prompt.Seq,
    chained: bool,
    feed_tok: u32,
    out_handle: u64,
) !void {
    if (seq.fed + 1 > seq.cap) return error.UnexpectedTensor;
    const e = self.engine;
    const h2 = e.head2.?;
    const sc = try e.reserve(1);
    if (sc.lanes_dev == 0) return error.UnexpectedTensor;
    const scores = try e.reserveScores(seq.cap, 1);
    const m = if (seq.untaught) e.shipped() else e.model();
    const d_prev_toks = sc.lanes_dev + v26_pipe.d_prev_toks_off;
    const d_best_out = sc.lanes_dev + v26_pipe.d_best_out_off;
    const pos0 = seq.fed;
    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = self.tri(),
        .k = &e.batch_k,
        .s = sc,
        .m = m,
        .seq = seq.view(scores),
        .lanes = &.{},
        .hooks = .{ .logits = .all, .logits_out = self.logits.ptr, .head_k = 1, .head2_best = 0 },
    };
    const direct_best = canDirectBest(&p, h2, 1);
    p.hooks.head2_best = if (direct_best) d_best_out else 0;
    const key = window_graph.Key.init(seq, pos0, 1, sc, scores, @intFromPtr(m.layers.ptr), p.hooks);
    const ids_buf = [_]u32{feed_tok};
    if (chained) {
        p.pos0 = pos0;
        p.staged = true;
        try p.m.ngram.pipeStep(p.stream, d_best_out, sc.ids, sc.pos, d_prev_toks, @intCast(pos0), @intCast(vocab));
    } else {
        try stagePlainSolo(&p, &ids_buf, pos0);
    }
    const solo_runner: PlainSoloChunk(batch.Pass(Tri)) = .{
        .p = &p,
        .ids = &ids_buf,
        .pos0 = pos0,
        .h2 = h2,
        .out = self.logits.ptr,
        .d_prev_toks = d_prev_toks,
        .d_best_out = d_best_out,
        .head_k = 1,
        .need_best_fallback = !direct_best,
        .need_topk = false,
        .split_enabled = v26_pipe.m1GraphSplitEnabled(),
    };
    defer @import("cuda_batch_taps.zig").clearDevStaged();
    try e.graphs.plain_solo.runCaptureAfter(e.gpa, e.stream.*, key, solo_runner, 1);
    try self.pipe.recordAsync(out_handle, e.stream.*, d_best_out, @intFromPtr(s), seq.gen);
    seq.fed += 1;
}

/// True iff this `B = 2..8` batch of streams is eligible for V27 Track C1 async GPU-pipelined plain decode.
pub fn canPipelineB8(self: anytype, ss: []const *lanes.Stream, seqs: []const *prompt.Seq) bool {
    if (ss.len < 2 or ss.len > v27_c8_pipe.max_b or ss.len != seqs.len) return false;
    const e = self.engine;
    const h2 = e.head2 orelse return false;
    if (self.ranks != null or h2.show or !enabled(e.driver)) return false;
    if (@import("cuda_batch_state.zig").verifyHostLogits()) return false;
    if (!window_graph.enabled()) return false;
    const first_untaught = seqs[0].untaught;
    const m = if (first_untaught) e.shipped() else e.model();
    if (m.pocket != null) return false;
    if (!window_graph.hasGpuPle(m.ngram) or !m.ngram.hasPipeStepB8()) return false;
    for (ss, seqs) |s, q| {
        if (mtp.isSampled(s.sampling) or s.logprobs != null or s.grammar != null) return false;
        if (q.media != null or q.untaught != first_untaught) return false;
        if (q.fed + 1 > q.cap) return false;
    }
    return true;
}

/// V27 Track C1: Launch one `B = 2..8` greedy plain decode step asynchronously on `e.stream.*` using
/// `e.graphs.plain_batch` and record its `B * 16` byte async D2H + non-timing event into `self.pipe_b8`.
/// When `chained == true`, invokes 1-warp GPU `tf_thor_ple4_pipe_step_b8` with ZERO host sync and ZERO H2D upload.
pub fn launchPipelinedB8(
    self: anytype,
    comptime Tri: type,
    ss: []const *lanes.Stream,
    seqs: []const *prompt.Seq,
    chained: bool,
    feed_toks: []const u32,
    out_handles: []const u64,
) !void {
    const n = ss.len;
    if (n < 2 or n > v27_c8_pipe.max_b or seqs.len != n or out_handles.len != n) return error.UnexpectedTensor;
    const e = self.engine;
    const h2 = e.head2.?;
    var cap: usize = 0;
    for (seqs) |q| {
        if (q.fed + 1 > q.cap) return error.UnexpectedTensor;
        cap = @max(cap, q.cap);
    }
    const sc = try e.reserve(n);
    if (sc.lanes_dev == 0) return error.UnexpectedTensor;
    const scores = try e.reserveScores(cap, 1);
    const m = if (seqs[0].untaught) e.shipped() else e.model();
    try self.pipe_b8.initLazy(e.driver);
    const d_best_out = self.pipe_b8.devBestPtr();
    const lay = window_graph.PleLanesMetaLayout.compute(n, n) orelse return error.UnexpectedTensor;

    var lane_buf: [v27_c8_pipe.max_b]batch.Lane = undefined;
    var stream_keys: [v27_c8_pipe.max_b]usize = undefined;
    var seq_gens: [v27_c8_pipe.max_b]u64 = undefined;
    for (ss, seqs, 0..) |s, q, i| {
        lane_buf[i] = .{ .seq = q.view(scores), .pos = q.fed, .rows = 1 };
        stream_keys[i] = @intFromPtr(s);
        seq_gens[i] = q.gen;
    }

    var p: batch.Pass(Tri) = .{
        .gpa = e.gpa,
        .io = e.io,
        .stream = e.stream.*,
        .tri = self.tri(),
        .k = &e.batch_k,
        .s = sc,
        .m = m,
        .seq = lane_buf[0].seq,
        .lanes = lane_buf[0..n],
        .hooks = .{ .logits = .all, .logits_out = self.logits.ptr, .head_k = 1, .head2_best = 0 },
    };
    const direct_best = canDirectBestN(&p, h2, 1, n);
    p.hooks.head2_best = if (direct_best) d_best_out else 0;

    const batch_lanes = @import("cuda_batch_lanes.zig");
    const thor_attn64 = @import("cuda_thor_attn_lanes.zig");
    const parts_st = @import("cuda_batch_state.zig");
    const attn = batch_lanes.useAttn(&p, n);
    const attn64 = thor_attn64.useAttn64(&p, n);
    const attn_mode: u8 = if (attn64) 1 else if (attn) 2 else 0;
    const d_attn_meta: u64 = if (attn_mode == 1)
        sc.lanes_tab + thor_attn64.meta_off
    else if (attn_mode == 2)
        sc.lanes_tab + parts_st.lanes_ptrs
    else
        0;

    const ple_ok = if (comptime @hasDecl(Tri, "hasPleLanes")) self.tri().hasPleLanes() else false;
    const gdn_ok = @import("cuda_batch_gdn_lanes.zig").devTablesReady(&p);
    const dev_ok = attn64 and ple_ok and gdn_ok and n <= parts_st.dev_max_lanes;
    const key = window_graph.SharedKey.initPooledTaps(lane_buf[0..n], sc, scores, @intFromPtr(m.layers.ptr), self.logits.ptr, attn, dev_ok, 1, d_best_out, 0);

    var dummy_ids: [v27_c8_pipe.max_b]u32 = @splat(0);
    const ids_slice: []const u32 = if (chained) dummy_ids[0..n] else feed_toks[0..n];
    if (chained) {
        p.lanes_attn = attn;
        p.staged = true;
        try p.m.ngram.pipeStepB8(
            p.stream,
            d_best_out,
            sc.ids,
            sc.pos,
            sc.lanes_dev + lay.lane_prev_off,
            d_attn_meta,
            @intCast(attn_mode),
            @intCast(n),
            @intCast(vocab),
        );
    } else {
        try sc.ready();
        const was = p.prepared;
        p.prepared = true;
        defer p.prepared = was;
        try p.stage(ids_slice);
        const dev = sc.hostLanesDev();
        _ = window_graph.packPleLanesMeta(dev, p.lanes, n) orelse return error.UnexpectedTensor;
        try p.upload(sc.lanes_dev + lay.lane_of_row_off, dev[lay.lane_of_row_off..lay.end_off]);
        try sc.uploaded();
        for (seqs, 0..) |q, i| {
            @import("cuda_ple.zig").Ngram.advanceHistory(q.history[0..], ids_slice[i..][0..1]);
        }
        p.staged = true;
    }

    const batch_runner: PlainBatchChunk(batch.Pass(Tri)) = .{
        .p = &p,
        .ids = ids_slice,
        .h2 = h2,
        .out = self.logits.ptr,
        .d_lane_of_row = sc.lanes_dev + lay.lane_of_row_off,
        .d_row_in_lane = sc.lanes_dev + lay.row_in_lane_off,
        .d_lane_prev = sc.lanes_dev + lay.lane_prev_off,
        .d_best_out = d_best_out,
        .n = n,
        .need_best_fallback = !direct_best,
        .split_enabled = v26_pipe.m1GraphSplitEnabled(),
    };
    defer @import("cuda_batch_taps.zig").clearDevStaged();
    try e.graphs.plain_batch.runCaptureAfter(e.gpa, e.stream.*, key, batch_runner, 1);
    try self.pipe_b8.recordAsyncBatch(out_handles, e.stream.*, stream_keys[0..n], seq_gens[0..n], attn_mode);
    for (seqs) |q| q.fed += 1;
}

test "chooseHeadK: greedy, matching top_k, mixed and masked"  {
    const S = lanes.Stream;
    var s_g = try S.init(std.testing.allocator, .{ .id = "g", .prompt = &.{1}, .max_new = 4 });
    defer s_g.deinit(std.testing.allocator);
    var s_k20 = try S.init(std.testing.allocator, .{ .id = "k20", .prompt = &.{1}, .max_new = 4, .sampling = .{ .temperature = 0.7, .top_k = 20, .seed = 1 } });
    defer s_k20.deinit(std.testing.allocator);
    var s_k40 = try S.init(std.testing.allocator, .{ .id = "k40", .prompt = &.{1}, .max_new = 4, .sampling = .{ .temperature = 0.7, .top_k = 40, .seed = 1 } });
    defer s_k40.deinit(std.testing.allocator);
    const mask = [_]u32{1};
    const wins = [_]be.Window{
        .{ .stream = &s_g, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_k20, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_k40, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{} },
        .{ .stream = &s_g, .pending = 1, .tokens = &.{}, .positions = &.{1}, .held = 0, .parents = &.{}, .masks = &mask },
    };
    try std.testing.expectEqual(@as(u8, 1), chooseHeadK(&wins, &.{0}, false));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{1}, false));
    try std.testing.expectEqual(@as(u8, 20), chooseHeadK(&wins, &.{1}, true));
    try std.testing.expectEqual(@as(u8, 20), chooseHeadK(&wins, &.{ 0, 1 }, true));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{ 1, 2 }, true));
    try std.testing.expectEqual(@as(u8, 0), chooseHeadK(&wins, &.{ 0, 3 }, true));
}
