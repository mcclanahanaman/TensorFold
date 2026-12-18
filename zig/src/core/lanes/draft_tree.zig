//! Any backend's drafts from a hold's candidates: a chain, the planner's lanes, or a best-first tree (DFlash2, DSpine).
const std = @import("std");
const platform = @import("sys");
const Sampling = @import("sampling.zig").Sampling;
const gpu_rule = @import("gpu_rule.zig");
const shape = @import("shape.zig");

/// Children a node, the selector's weight, the softmax scale, and the nodes a tree takes by default.
pub const branch = 4;
pub const edge_weight: f64 = 0.6;
pub const scale: f64 = 1.5;
/// A sampled stream's candidates carry the draw's own Gumbel noise at this weight (the 27B engine's draft_tree).
pub const noise_weight: f64 = 0.7;
const default_nodes = 15;
/// Candidates a row at most (the arrays the walker sizes by it).
pub const lp_top = 20;
const lp_words = 3 + 2 * lp_top;

/// Where a row's words hold its candidates: `words` u32 a row, ids from `ids`, f32 logits from `logits`.
pub const Layout = struct { words: usize = lp_words, ids: usize = 2, logits: usize = 2 + lp_top };

/// A backend's rows apart (HIP's downloads): ids and f32 logits `topk` a row, f32 selector projections `rank` a row.
pub const Apart = struct { ids: []const u32, logits: []const f32, projected: []const f32 };

/// A hold's rows: each row's logprob words (ids, then logits at lp_top), its selector projection, the codebooks.
pub const Candidates = struct {
    words: []const u8 = &.{},
    projected: []const u8 = &.{}, // bf16 (rows, rank), or DSpine's table
    topk: usize,
    rank: usize,
    predecessor: []const u16, // (vocab, rank) bf16
    successor: []const u16,
    // a sampled stream's rule and its first draft's position: row r's candidates scored as the target's draw at r
    sampling: ?Sampling = null,
    position: u64 = 0,
    // DSpine: `projected` holds f32 [row][sender][candidate] logits, the sender the row before's candidate (or pending)
    table: bool = false,
    layout: Layout = .{}, // CUDA's topkRows words; another backend gives its own
    apart: ?Apart = null, // the rows apart instead of `words` and `projected`
};

/// Row `r`'s logits after `pred` from the table: its sender's row (row 0: any, all hold the pending token's).
fn tableRow(c: Candidates, r: usize, pred: u32) ?[]align(1) const f32 {
    const s = if (r == 0) 0 else for (0..c.topk) |j| {
        if (idAt(c, r - 1, j) == pred) break j;
    } else return null;
    return std.mem.bytesAsSlice(f32, c.projected[(r * c.topk + s) * c.topk * 4 ..][0 .. c.topk * 4]);
}

/// Row `r`'s candidate j's score after `pred`: its table logit, or unary logit plus `weight` x the selector edge.
fn score(c: Candidates, r: usize, pred: u32, row: ?[]align(1) const f32, j: usize, weight: f64) f64 {
    const unary: f64 = logitAt(c, r, j);
    if (c.table) return if (row) |t| t[j] else unary;
    const id = idAt(c, r, j);
    if (c.apart) |a| return selected(c, pred, id, a.projected[r * c.rank ..][0..c.rank], unary, weight);
    return selected(c, pred, id, std.mem.bytesAsSlice(u16, c.projected[r * c.rank * 2 ..][0 .. c.rank * 2]), unary, weight);
}

/// `unary` + `weight` x the selector edge pred . hp . successor(id), `hp` bf16 or f32: choice's f32 sums at weight 1.
fn selected(c: Candidates, pred: u32, id: u32, hp: anytype, unary: f64, weight: f64) f64 {
    if (weight == 1) {
        var edge: f32 = 0;
        for (0..c.rank) |k| edge += bf32(c.predecessor[pred * c.rank + k]) * wide(hp[k]) * bf32(c.successor[id * c.rank + k]);
        return @as(f32, @floatCast(unary)) + edge;
    }
    var edge: f64 = 0; // chancesAfter's f64 sums
    for (0..c.rank) |k| edge += bf16(c.predecessor[pred * c.rank + k]) * @as(f64, wide(hp[k])) * bf16(c.successor[id * c.rank + k]);
    return unary + weight * edge;
}

/// A selector projection's value: a bf16 pattern widened, or an f32 as it is.
fn wide(h: anytype) f32 {
    return if (@TypeOf(h) == u16) bf32(h) else h;
}

/// A candidate's score as the target's draw sees it: its logit at the stream's temperature plus the draw's noise.
fn drawn(c: Candidates, r: usize, token: u32, logit: f64) f64 {
    const s = c.sampling orelse return logit;
    const u = @min(gpu_rule.uniform24(s.seed, @intCast(c.position + r), token), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
    return logit / @max(s.temperature, 1e-6) + noise_weight * -@log(-@log(@as(f64, u)));
}

/// A tree's nodes at most under `most_window` rows: 0 for chains and lane trees (`no_trees`, TF_DRAFT_NODES=0).
pub fn nodes(most_window: usize, no_trees: bool) !usize {
    if (no_trees) return 0;
    const n = try platform.environment.read(usize, "TF_DRAFT_NODES", default_nodes);
    return @min(n, most_window - 1);
}

/// Offered tree nodes (parent row kept) and landed ones by own log-chance in half-nat bins, greedy then every round's.
pub const Landing = struct {
    counts: [2][16][2]f64 = @splat(@splat(.{ 0, 0 })),

    fn bin(own: f64) usize {
        return @min(15, @as(usize, @intFromFloat(@max(0, @floor(-own / 0.5)))));
    }

    pub fn observe(l: *Landing, sampled: bool, own: f64, landed: bool) void {
        for (l.counts[@intFromBool(sampled)..]) |*table| {
            const x = &table[bin(own)];
            x[0] += 1;
            if (landed) x[1] += 1;
        }
    }

    pub fn chance(l: *const Landing, sampled: bool, own: f64) f64 {
        const x = l.counts[@intFromBool(sampled)][bin(own)];
        return (x[1] + 2 * @exp(own)) / (x[0] + 2);
    }

    /// A verified window's offered nodes (the first `offered`, node i at row i + 1) against the rows it kept.
    pub fn observeTree(l: *Landing, sampled: bool, parents: []const i32, own: []const f64, offered: usize, kept: []const u32) void {
        for (parents[0..@min(offered, parents.len)], own[0..@min(offered, own.len)], 0..) |p, o, i| {
            const parent_row: u32 = if (p < 0) 0 else @intCast(p + 1);
            if (std.mem.indexOfScalar(u32, kept, parent_row) == null) continue;
            l.observe(sampled, o, std.mem.indexOfScalar(u32, kept, @intCast(i + 1)) != null);
        }
    }
};

fn bf16(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Row `r`'s `rank`th candidate after `pred`: unary logit + pred . projected . successor, ties to the earlier one.
fn choice(c: Candidates, r: usize, pred: u32, rank: usize) u32 {
    const row = if (c.table) tableRow(c, r, pred) else null;
    var scores: [lp_top]f32 = undefined;
    for (0..c.topk) |j| scores[j] = @floatCast(drawn(c, r, idAt(c, r, j), score(c, r, pred, row, j, 1)));
    var taken: [lp_top]bool = @splat(false);
    var pick: usize = 0;
    for (0..rank + 1) |_| {
        var best: f32 = -std.math.inf(f32);
        pick = 0;
        for (0..c.topk) |j| if (!taken[j] and scores[j] > best) {
            best = scores[j];
            pick = j;
        };
        taken[pick] = true;
    }
    return idAt(c, r, pick);
}

/// The path through the rows' candidates: each row's best after the one before.
pub fn chain(c: Candidates, pending: u32, out: []u32) void {
    var pred = pending;
    for (out, 0..) |*o, r| {
        o.* = choice(c, r, pred, 0);
        pred = o.*;
    }
}

/// The planner's lanes in order: lane i the rank-r candidate at its depth's row after its parent lane's token.
pub fn lanesOf(c: Candidates, pending: u32, rows: usize, l: *const shape.Shape, out: []u32) !void {
    for (l.parents, l.depths, l.ranks, 0..) |par, depth, rank, i| {
        if (depth >= rows or rank >= c.topk or par >= @as(i32, @intCast(i))) return error.BadLanes;
        out[i] = choice(c, depth, if (par < 0) pending else out[@intCast(par)], rank);
    }
}

fn ids(c: Candidates, r: usize) []align(1) const u32 {
    return std.mem.bytesAsSlice(u32, c.words[r * c.layout.words * 4 ..][0 .. c.layout.words * 4]);
}

/// Row `r`'s candidate j's id: from its words, or from the rows apart.
fn idAt(c: Candidates, r: usize, j: usize) u32 {
    if (c.apart) |a| return a.ids[r * c.topk + j];
    return ids(c, r)[c.layout.ids + j];
}

/// Row `r`'s candidate j's unary logit: from its words, or from the rows apart.
fn logitAt(c: Candidates, r: usize, j: usize) f32 {
    if (c.apart) |a| return a.logits[r * c.topk + j];
    return @bitCast(ids(c, r)[c.layout.logits + j]);
}

/// Row `r`'s candidates after `pred` as log-chances: softmax of (unary + edge x selector) / scale.
fn chancesAfter(c: Candidates, r: usize, pred: u32, out: *[lp_top]f64) void {
    const row = if (c.table) tableRow(c, r, pred) else null;
    var most: f64 = -std.math.inf(f64);
    for (0..c.topk) |j| {
        out[j] = drawn(c, r, idAt(c, r, j), score(c, r, pred, row, j, edge_weight)) / @as(f64, if (c.table) 1 else scale);
        most = @max(most, out[j]);
    }
    var total: f64 = 0;
    for (out[0..c.topk]) |v| total += @exp(v - most);
    const log_total = most + @log(total);
    for (out[0..c.topk]) |*v| v.* -= log_total;
}

/// One recorded insertion; sequence and priority bits let replay reject loss and reordering.
pub const GrowNode = struct { sequence: u32, cost: f64, parent: i32, token: u32, row: usize, own: f64 };
pub const GrowTrace = struct { nodes: []GrowNode, len: usize = 0, expected: usize = 0, overflow: bool = false };

/// Up to `most` nodes best first, with no trace branch in the ordinary specialization.
pub inline fn grow(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, tokens: []u32, parents: []i32, own: []f64) usize {
    return @call(.always_inline, growImpl, .{ most_window, false, c, pending, rows, most, tokens, parents, own, {} });
}

/// The traced compile-time specialization records every insertion after selection computes it.
pub fn growTraced(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, tokens: []u32, parents: []i32, own: []f64, trace: *GrowTrace) usize {
    return growImpl(most_window, true, c, pending, rows, most, tokens, parents, own, trace);
}

fn growImpl(
    comptime most_window: usize,
    comptime traced: bool,
    c: Candidates,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: []u32,
    parents: []i32,
    own: []f64,
    trace: if (traced) *GrowTrace else void,
) usize {
    const Open = struct { cost: f64, parent: i32, token: u32, row: usize, own: f64 };

    var open: [branch * (most_window + 1)]Open = undefined;
    var n_open: usize = 0;
    var count: usize = 0;
    var pred = pending;
    var parent: i32 = -1;
    var row: usize = 0;
    var path: f64 = 0;
    while (true) {
        // the node just taken (or the pending token) opens its best children on the next row
        if (row < rows) {
            var lc: [lp_top]f64 = undefined;
            chancesAfter(c, row, pred, &lc);
            var order: [lp_top]usize = undefined;
            for (order[0..c.topk], 0..) |*o, i| o.* = i;
            std.mem.sort(usize, order[0..c.topk], &lc, struct {
                fn more(v: *const [lp_top]f64, a: usize, b: usize) bool {
                    return v[a] > v[b] or (v[a] == v[b] and a < b);
                }
            }.more);
            for (order[0..@min(branch, c.topk)]) |j| {
                if (!std.math.isFinite(lc[j]) or n_open == open.len) break;
                open[n_open] = .{ .cost = path - lc[j], .parent = parent, .token = idAt(c, row, j), .row = row, .own = lc[j] };
                if (comptime traced) {
                    trace.expected += 1;
                    if (trace.len == trace.nodes.len) {
                        trace.overflow = true;
                    } else {
                        const inserted = open[n_open];
                        trace.nodes[trace.len] = .{
                            .sequence = @intCast(trace.len),
                            .cost = inserted.cost,
                            .parent = inserted.parent,
                            .token = inserted.token,
                            .row = inserted.row,
                            .own = inserted.own,
                        };
                        trace.len += 1;
                    }
                }
                n_open += 1;
            }
        }
        if (count == @min(most, tokens.len) or n_open == 0) break;
        var best: usize = 0;
        for (open[1..n_open], 1..) |o, i| {
            const b = open[best];
            if (o.cost < b.cost or (o.cost == b.cost and (o.parent < b.parent or (o.parent == b.parent and (o.token < b.token or (o.token == b.token and o.row < b.row)))))) best = i;
        }
        const node = open[best];
        open[best] = open[n_open - 1];
        n_open -= 1;
        tokens[count] = node.token;
        parents[count] = node.parent;
        own[count] = node.own;
        pred = node.token;
        parent = @intCast(count);
        row = node.row + 1;
        path = node.cost;
        count += 1;
    }
    return count;
}

test "landing: a node is offered when its parent's row is kept, and landed when its own is" {
    var l: Landing = .{};
    // nodes 0 and 1 under the pending row, node 2 under node 0; the window kept rows 0, 1 (node 0) and 3 (node 2)
    l.observeTree(false, &.{ -1, -1, 0 }, &.{ -0.1, -1.2, -0.3 }, 3, &.{ 0, 1, 3 });
    try std.testing.expectEqual(@as(f64, 2), l.counts[0][0][0]); // nodes 0 and 2, both landed
    try std.testing.expectEqual(@as(f64, 2), l.counts[0][0][1]);
    try std.testing.expectEqual(@as(f64, 1), l.counts[0][2][0]); // node 1 offered, not landed
    try std.testing.expectEqual(@as(f64, 0), l.counts[0][2][1]);
    try std.testing.expectEqual(l.counts[0], l.counts[1]); // greedy rounds count for sampled streams too
    l.observeTree(true, &.{-1}, &.{-0.1}, 1, &.{0});
    try std.testing.expect(l.chance(true, -0.1) < l.chance(false, -0.1));
    try std.testing.expectApproxEqAbs((2 + 2 * @exp(@as(f64, -0.1))) / 4, l.chance(false, -0.1), 1e-12);
}

test "best first: a node's children follow it, the cheapest open node first, chances that sum to one a row" {
    // two rows, four candidates each, no selector (rank 1, zero codebooks): unary logits alone order the tree
    const rank = 1;
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    const unary = [2][4]f32{ .{ 3, 1, 0, -1 }, .{ 2, 2, -5, -5 } };
    for (0..2) |r| for (0..4) |j| {
        w[r * lp_words + 2 + j] = @intCast(10 * r + j);
        w[r * lp_words + 2 + lp_top + j] = @bitCast(unary[r][j]);
    };
    const zeros: [32]u16 = @splat(0);
    const c: Candidates = .{ .words = &words, .projected = std.mem.sliceAsBytes(zeros[0..2]), .topk = 4, .rank = rank, .predecessor = &zeros, .successor = &zeros };
    var lc: [lp_top]f64 = undefined;
    chancesAfter(c, 0, 0, &lc);
    var total: f64 = 0;
    for (lc[0..4]) |v| total += @exp(v);
    try std.testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
    var tokens: [6]u32 = undefined;
    var parents: [6]i32 = undefined;
    var own: [6]f64 = undefined;
    const n = grow(64, c, 5, 2, 6, &tokens, &parents, &own);
    try std.testing.expectEqual(@as(usize, 6), n);
    try std.testing.expectEqual(@as(u32, 0), tokens[0]); // row 0's best first
    try std.testing.expectEqual(@as(i32, -1), parents[0]);
    for (parents[0..n], 0..) |p, i| try std.testing.expect(p < @as(i32, @intCast(i)));
    for (tokens[0..n], parents[0..n]) |t, p| try std.testing.expectEqual(p >= 0, t >= 10); // row 1's ids under row 0's
}

test "DSpine table: each row's pick follows its sender's row; unary logits alone (no second pass) pick otherwise" {
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    for (0..2) |r| for (0..2) |j| {
        w[r * lp_words + 2 + j] = @intCast(10 * (r + 1) + j);
        w[r * lp_words + 2 + lp_top + j] = @bitCast(@as(f32, if (j == 0) 1 else 0));
    };
    // [row][sender][candidate]: row 0 any sender; row 1 after 10 prefers 21, after 11 prefers 20
    const table = [2][2][2]f32{ .{ .{ 1, 0 }, .{ 1, 0 } }, .{ .{ 0, 2 }, .{ 3, 0 } } };
    const none: [1]u16 = .{0};
    var c: Candidates = .{ .words = &words, .projected = std.mem.asBytes(&table), .topk = 2, .rank = 1, .predecessor = &none, .successor = &none, .table = true };
    var out: [2]u32 = undefined;
    chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 21 }, &out);
    const lanes_shape: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, 0 }), .depths = @constCast(&[_]u8{ 0, 1 }), .ranks = @constCast(&[_]u8{ 1, 0 }), .expected = 0 };
    try lanesOf(c, 7, 2, &lanes_shape, &out);
    try std.testing.expectEqualSlices(u32, &.{ 11, 20 }, &out);
    var lc: [lp_top]f64 = undefined;
    chancesAfter(c, 1, 10, &lc);
    try std.testing.expectApproxEqAbs(@as(f64, -2) - @log(1 + @exp(@as(f64, -2))), lc[0], 1e-12);
    c.table = false;
    c.projected = std.mem.sliceAsBytes(none[0..1]);
    c.rank = 0;
    chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, &out);
}

fn expectGrowTrace(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, capture: *const GrowTrace) !void {
    var open: [branch * (most_window + 1)]GrowNode = undefined;
    var n_open: usize = 0;
    var count: usize = 0;
    var event: usize = 0;
    var pred = pending;
    var parent: i32 = -1;
    var row: usize = 0;
    var path: f64 = 0;
    while (true) {
        if (row < rows) {
            var lc: [lp_top]f64 = undefined;
            chancesAfter(c, row, pred, &lc);
            var order: [lp_top]usize = undefined;
            for (order[0..c.topk], 0..) |*o, i| o.* = i;
            std.mem.sort(usize, order[0..c.topk], &lc, struct {
                fn more(v: *const [lp_top]f64, a: usize, b: usize) bool {
                    return v[a] > v[b] or (v[a] == v[b] and a < b);
                }
            }.more);
            for (order[0..@min(branch, c.topk)]) |j| {
                if (!std.math.isFinite(lc[j]) or n_open == open.len) break;
                const inserted: GrowNode = .{ .sequence = @intCast(event), .cost = path - lc[j], .parent = parent, .token = idAt(c, row, j), .row = row, .own = lc[j] };
                try std.testing.expect(event < capture.len);
                const actual = capture.nodes[event];
                try std.testing.expectEqual(inserted.sequence, actual.sequence);
                try std.testing.expectEqual(inserted.parent, actual.parent);
                try std.testing.expectEqual(inserted.token, actual.token);
                try std.testing.expectEqual(inserted.row, actual.row);
                try std.testing.expectEqual(@as(u64, @bitCast(inserted.own)), @as(u64, @bitCast(actual.own)));
                try std.testing.expectEqual(@as(u64, @bitCast(inserted.cost)), @as(u64, @bitCast(actual.cost)));
                open[n_open] = inserted;
                n_open += 1;
                event += 1;
            }
        }
        if (count == most or n_open == 0) break;
        var best: usize = 0;
        for (open[1..n_open], 1..) |o, i| {
            const b = open[best];
            if (o.cost < b.cost or (o.cost == b.cost and (o.parent < b.parent or (o.parent == b.parent and (o.token < b.token or (o.token == b.token and o.row < b.row)))))) best = i;
        }
        const node = open[best];
        open[best] = open[n_open - 1];
        n_open -= 1;
        pred = node.token;
        parent = @intCast(count);
        row = node.row + 1;
        path = node.cost;
        count += 1;
    }
    try std.testing.expectEqual(capture.len, event);
    try std.testing.expectEqual(capture.expected, event);
}

test "rows apart walk as their words do: a chain, the planner's lanes and a grown tree, greedy and sampled" {
    // two rows of four candidates over a vocab of 8, rank 2, a selector that reorders them
    const rank = 2;
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    var ids_apart: [8]u32 = undefined;
    var logits_apart: [8]f32 = undefined;
    const unary = [2][4]f32{ .{ 3, 2.5, 0, -1 }, .{ 2, 1.5, -5, 1 } };
    for (0..2) |r| for (0..4) |j| {
        ids_apart[r * 4 + j] = @intCast(4 * r + j);
        logits_apart[r * 4 + j] = unary[r][j];
        w[r * lp_words + 2 + j] = ids_apart[r * 4 + j];
        w[r * lp_words + 2 + lp_top + j] = @bitCast(unary[r][j]);
    };
    const hp = [_]u16{ 0x3f80, 0xbfc0, 0x4000, 0x3f00 }; // 1, -1.5, 2, 0.5
    var hp_apart: [4]f32 = undefined;
    for (hp, &hp_apart) |h, *x| x.* = bf32(h);
    var books: [8 * rank]u16 = undefined;
    for (&books, 0..) |*b, i| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 5)) * 0.5 - 1)) >> 16);
    const lanes_shape: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, -1, 0 }), .depths = @constCast(&[_]u8{ 0, 0, 1 }), .ranks = @constCast(&[_]u8{ 0, 1, 0 }), .expected = 0 };
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.8 } }) |sampling| {
        const a: Candidates = .{ .words = &words, .projected = std.mem.sliceAsBytes(&hp), .topk = 4, .rank = rank, .predecessor = &books, .successor = &books, .sampling = sampling, .position = 9 };
        var b = a;
        b.words = &.{};
        b.projected = &.{};
        b.apart = .{ .ids = &ids_apart, .logits = &logits_apart, .projected = &hp_apart };
        var x: [3]u32 = undefined;
        var y: [3]u32 = undefined;
        chain(a, 6, x[0..2]);
        chain(b, 6, y[0..2]);
        try std.testing.expectEqualSlices(u32, x[0..2], y[0..2]);
        try lanesOf(a, 6, 2, &lanes_shape, &x);
        try lanesOf(b, 6, 2, &lanes_shape, &y);
        try std.testing.expectEqualSlices(u32, &x, &y);
        var tokens: [2][6]u32 = undefined;
        var parents: [2][6]i32 = undefined;
        var own: [2][6]f64 = undefined;
        const n = grow(64, a, 6, 2, 6, &tokens[0], &parents[0], &own[0]);
        var captured: [branch * (64 + 1)]GrowNode = undefined;
        var capture: GrowTrace = .{ .nodes = &captured };
        try std.testing.expectEqual(n, growTraced(64, b, 6, 2, 6, &tokens[1], &parents[1], &own[1], &capture));
        try std.testing.expectEqualSlices(u32, tokens[0][0..n], tokens[1][0..n]);
        try std.testing.expectEqualSlices(i32, parents[0][0..n], parents[1][0..n]);
        try std.testing.expectEqualSlices(f64, own[0][0..n], own[1][0..n]);
        try std.testing.expect(!capture.overflow);
        try std.testing.expect(capture.len > n);
        try expectGrowTrace(64, b, 6, 2, 6, &capture);
    }
}


/// V24-W3: Pure M <= 16 branching tree geometry, exact ancestor masks, 4-tap GDN / dilated PLE conv sources,
/// and Heavy-Child-Last DFS schedule (mathematically proven <= 3 SMEM checkpoints for every M <= 16 tree).
pub const TreePlan16 = struct {
    pub const max_nodes: usize = 16;
    pub const max_dfs_slots: usize = 3;

    nodes: u8 = 0,
    parents: [max_nodes]i8 = @splat(-1),
    depths: [max_nodes]u8 = @splat(0),
    ancestor_mask: [max_nodes]u16 = @splat(0),
    /// anc_paths[i][0 .. depths[i] + 1] = exact root-to-i node indices (anc_paths[i][0] == 0, last == i).
    anc_paths: [max_nodes][max_nodes]u8 = @splat(@splat(0)),
    /// Exact 4-tap GDN conv1d source per (node, tap 0..3): >= 0 => tree node in P, < 0 => conv_state[3 + src].
    gdn_conv_src: [max_nodes][4]i8 = @splat(@splat(0)),
    /// Exact 4-tap dilation-3 PLE conv source per (node, tap 0..3): >= 0 => tree node in GATED, < 0 => tail[9 + src].
    ple_conv_src: [max_nodes][4]i8 = @splat(@splat(0)),
    /// Heavy-Child-Last DFS schedule over all `nodes` nodes:
    ///   - dfs_load[s] >= 0: restore state from SMEM slot before stepping dfs_node[s] (-1 = continue from current regs)
    ///   - dfs_save[s] >= 0: save state after stepping dfs_node[s] into SMEM slot (-1 = no save)
    dfs_node: [max_nodes]u8 = @splat(0),
    dfs_load: [max_nodes]i8 = @splat(-1),
    dfs_save: [max_nodes]i8 = @splat(-1),
    dfs_max_slots: u8 = 0,

    pub fn fromWindowParents(window_parents: []const i32) !TreePlan16 {
        if (window_parents.len == 0 or window_parents.len > max_nodes) return error.InvalidTreeSize;
        if (window_parents[0] != -1 and window_parents[0] != 0) return error.InvalidTreeRoot;

        var plan: TreePlan16 = .{ .nodes = @intCast(window_parents.len) };
        plan.parents[0] = -1;
        plan.depths[0] = 0;
        plan.ancestor_mask[0] = 1;
        plan.anc_paths[0][0] = 0;

        for (1..window_parents.len) |i| {
            const p = window_parents[i];
            if (p < 0 or p >= @as(i32, @intCast(i))) return error.InvalidTreeTopology;
            const pu: usize = @intCast(p);
            const d = plan.depths[pu] + 1;
            if (d >= max_nodes) return error.InvalidTreeTopology;
            plan.parents[i] = @intCast(p);
            plan.depths[i] = d;
            plan.ancestor_mask[i] = plan.ancestor_mask[pu] | (@as(u16, 1) << @intCast(i));
            @memcpy(plan.anc_paths[i][0..d], plan.anc_paths[pu][0..d]);
            plan.anc_paths[i][d] = @intCast(i);
        }

        // Exact ancestor-indexed 4-tap GDN conv1d (dilation 1) and 4-tap PLE conv (dilation 3, nt = 9).
        for (0..window_parents.len) |i| {
            var cur: i8 = @intCast(i);
            plan.gdn_conv_src[i][3] = cur;
            for (0..3) |step_back| {
                cur = if (cur >= 0) plan.parents[@intCast(cur)] else cur - 1;
                plan.gdn_conv_src[i][2 - step_back] = cur;
            }

            var pcur: i8 = @intCast(i);
            plan.ple_conv_src[i][3] = pcur;
            for (0..3) |tap_back| {
                for (0..3) |_| {
                    pcur = if (pcur >= 0) plan.parents[@intCast(pcur)] else pcur - 1;
                }
                plan.ple_conv_src[i][2 - tap_back] = pcur;
            }
        }

        // Build adjacency + subtree sizes bottom-up (topological order guarantees children > parent).
        var sub_size: [max_nodes]u8 = @splat(1);
        var children: [max_nodes][max_nodes]u8 = @splat(@splat(0));
        var child_n: [max_nodes]u8 = @splat(0);
        {
            var i: usize = window_parents.len;
            while (i > 1) {
                i -= 1;
                const pu: usize = @intCast(plan.parents[i]);
                sub_size[pu] += sub_size[i];
                children[pu][child_n[pu]] = @intCast(i);
                child_n[pu] += 1;
            }
        }
        // Sort each node's children ascending by subtree size (largest/heaviest child LAST).
        for (0..window_parents.len) |u| {
            const cn: usize = child_n[u];
            if (cn <= 1) continue;
            var a: usize = 0;
            while (a < cn) : (a += 1) {
                var b: usize = a + 1;
                while (b < cn) : (b += 1) {
                    const ca = children[u][a];
                    const cb = children[u][b];
                    if (sub_size[cb] < sub_size[ca] or (sub_size[cb] == sub_size[ca] and cb < ca)) {
                        children[u][a] = cb;
                        children[u][b] = ca;
                    }
                }
            }
        }

        const Emitter = struct {
            plan: *TreePlan16,
            children: *const [max_nodes][max_nodes]u8,
            child_n: *const [max_nodes]u8,
            step: usize = 0,
            sp: usize = 0,

            fn emit(self: *@This(), u: u8, load_slot: i8) !void {
                const cn: usize = self.child_n[u];
                var save_slot: i8 = -1;
                if (cn > 1) {
                    if (self.sp >= max_dfs_slots) return error.TreeDfsOverflow;
                    save_slot = @intCast(self.sp);
                    self.sp += 1;
                    if (self.sp > self.plan.dfs_max_slots) self.plan.dfs_max_slots = @intCast(self.sp);
                }
                const st = self.step;
                self.plan.dfs_node[st] = u;
                self.plan.dfs_load[st] = load_slot;
                self.plan.dfs_save[st] = save_slot;
                self.step += 1;

                if (cn == 0) return;
                if (cn == 1) {
                    try self.emit(self.children[u][0], -1);
                    return;
                }
                // First (lightest) child consumes current register state directly; middle children restore save_slot;
                // last (heaviest) child pops save_slot BEFORE descending so its subtree can reuse save_slot.
                try self.emit(self.children[u][0], -1);
                var ci: usize = 1;
                while (ci + 1 < cn) : (ci += 1) {
                    try self.emit(self.children[u][ci], save_slot);
                }
                self.sp -= 1;
                try self.emit(self.children[u][cn - 1], save_slot);
            }
        };

        var em: Emitter = .{ .plan = &plan, .children = &children, .child_n = &child_n };
        try em.emit(0, -1);
        if (em.step != window_parents.len or em.sp != 0) return error.InvalidTreeTopology;
        return plan;
    }

    pub fn isChain(self: *const TreePlan16) bool {
        if (self.nodes <= 1) return true;
        for (1..self.nodes) |i| {
            if (self.parents[i] != @as(i8, @intCast(i - 1))) return false;
        }
        return true;
    }

    pub fn maxDepth(self: *const TreePlan16) u8 {
        var md: u8 = 0;
        for (self.depths[0..self.nodes]) |d| md = @max(md, d);
        return md;
    }

    pub fn validateWindowPositions(self: *const TreePlan16, base_pos: u64, positions: []const u64) bool {
        if (positions.len != self.nodes) return false;
        for (0..self.nodes) |i| {
            if (positions[i] != base_pos + 1 + @as(u64, self.depths[i])) return false;
        }
        return true;
    }

    pub fn validateAcceptedPath(self: *const TreePlan16, path: []const u32) bool {
        if (path.len == 0 or path.len > self.nodes) return false;
        if (path[0] != 0) return false;
        for (1..path.len) |i| {
            const cur = path[i];
            const prev = path[i - 1];
            if (cur >= self.nodes or cur <= prev) return false;
            if (self.parents[cur] != @as(i8, @intCast(prev))) return false;
        }
        return true;
    }
};

test "V24-W3 TreePlan16: ancestor masks, conv taps, and <=3-slot Heavy-Child-Last DFS across 32 randomized trees" {
    const t = std.testing;

    try t.expectError(error.InvalidTreeSize, TreePlan16.fromWindowParents(&.{}));
    const too_big = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    try t.expectError(error.InvalidTreeSize, TreePlan16.fromWindowParents(&too_big));
    try t.expectError(error.InvalidTreeRoot, TreePlan16.fromWindowParents(&.{ 1, 0 }));
    try t.expectError(error.InvalidTreeTopology, TreePlan16.fromWindowParents(&.{ -1, 1 }));
    try t.expectError(error.InvalidTreeTopology, TreePlan16.fromWindowParents(&.{ -1, 0, -1 }));

    const p1a = try TreePlan16.fromWindowParents(&.{-1});
    const p1b = try TreePlan16.fromWindowParents(&.{0});
    try t.expectEqual(@as(u8, 1), p1a.nodes);
    try t.expectEqual(@as(u8, 0), p1a.dfs_max_slots);
    try t.expectEqual(p1a.ancestor_mask[0], p1b.ancestor_mask[0]);
    try t.expectEqualSlices(i8, &.{ -3, -2, -1, 0 }, &p1a.gdn_conv_src[0]);
    try t.expectEqualSlices(i8, &.{ -9, -6, -3, 0 }, &p1a.ple_conv_src[0]);

    var prng = std.Random.DefaultPrng.init(0x5EED_24_16);
    const rng = prng.random();
    const fixed_cases = [_][]const i32{
        &.{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14 },
        &.{ -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        &.{ -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7 },
        &.{ -1, 0, 1, 1, 0, 4 },
    };

    var case_idx: usize = 0;
    while (case_idx < fixed_cases.len + 32) : (case_idx += 1) {
        var par_buf: [16]i32 = undefined;
        const parents: []const i32 = if (case_idx < fixed_cases.len) fixed_cases[case_idx] else blk: {
            const m = 1 + rng.uintLessThan(usize, 16);
            par_buf[0] = -1;
            const bf = 1 + rng.uintLessThan(usize, 4);
            var deg: [16]u8 = @splat(0);
            for (1..m) |i| {
                var chosen: usize = rng.uintLessThan(usize, i);
                var tries: usize = 0;
                while (deg[chosen] >= bf and tries < 16) : (tries += 1) {
                    chosen = rng.uintLessThan(usize, i);
                }
                par_buf[i] = @intCast(chosen);
                deg[chosen] += 1;
            }
            break :blk par_buf[0..m];
        };

        const plan = try TreePlan16.fromWindowParents(parents);
        try t.expectEqual(@as(u8, @intCast(parents.len)), plan.nodes);
        try t.expect(plan.dfs_max_slots <= TreePlan16.max_dfs_slots);
        if (case_idx == 0) try t.expectEqual(@as(u8, 0), plan.dfs_max_slots);

        var pos_buf: [16]u64 = undefined;
        const base_pos: u64 = 1234;
        for (0..parents.len) |i| {
            pos_buf[i] = base_pos + 1 + plan.depths[i];
            const d: usize = plan.depths[i];
            try t.expectEqual(@as(u8, 0), plan.anc_paths[i][0]);
            try t.expectEqual(@as(u8, @intCast(i)), plan.anc_paths[i][d]);
            var mask: u16 = 0;
            for (0..d + 1) |k| {
                const anc = plan.anc_paths[i][k];
                mask |= @as(u16, 1) << @intCast(anc);
                if (k > 0) try t.expectEqual(@as(i8, @intCast(plan.anc_paths[i][k - 1])), plan.parents[anc]);
            }
            try t.expectEqual(mask, plan.ancestor_mask[i]);
            var path_u32: [16]u32 = undefined;
            for (0..d + 1) |k| path_u32[k] = plan.anc_paths[i][k];
            try t.expect(plan.validateAcceptedPath(path_u32[0 .. d + 1]));
        }
        try t.expect(plan.validateWindowPositions(base_pos, pos_buf[0..parents.len]));

        const Hist = struct { len: u8 = 0, seq: [16]u8 = @splat(0) };
        var cur_state: Hist = .{};
        var slots: [TreePlan16.max_dfs_slots]Hist = @splat(.{});
        var visited: [16]bool = @splat(false);
        for (0..plan.nodes) |st| {
            const u = plan.dfs_node[st];
            try t.expect(!visited[u]);
            visited[u] = true;
            if (plan.dfs_load[st] >= 0) {
                cur_state = slots[@intCast(plan.dfs_load[st])];
            }
            cur_state.seq[cur_state.len] = u;
            cur_state.len += 1;
            const d: usize = plan.depths[u];
            try t.expectEqual(@as(u8, @intCast(d + 1)), cur_state.len);
            try t.expectEqualSlices(u8, plan.anc_paths[u][0 .. d + 1], cur_state.seq[0 .. d + 1]);
            if (plan.dfs_save[st] >= 0) {
                slots[@intCast(plan.dfs_save[st])] = cur_state;
            }
        }
        for (0..plan.nodes) |i| try t.expect(visited[i]);
    }
}
