//! A round's drafted windows grouped into shared verify passes (cuda_lanes.zig's verifyFn).
const std = @import("std");
const lanes = @import("lanes");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const be = lanes.backend;
const draw = @import("cuda_mtp_draw.zig");
const batch = @import("cuda_batch.zig");
const v28_opt = @import("cuda_v28_opt.zig");

/// Windows a shared pass takes at most (a round's streams).
const round_streams = 128;

/// V24 opt-in C128 single-wave verify + exact `rows == 512` `pre_best` fix (`TF_THOR_V24_C128_SINGLE_WAVE=1`, default OFF).
/// - SG-8A: fixes `rows < prompt_rows (512)` off-by-one to `rows <= prompt_rows` (eliminates 508.6 MB wasted logits R+W at C128 128x4=512).
/// - SG-8B: lifts single-wave greedy verify pack cap from 512 -> 768 when active batch >= 64 (paired with grouped `attn64Grouped` + 2-chunk Head2
///   in `cuda_batch.zig`), eliminating the +60.5 ms 2nd verify wave on C128 (`M_tot ~ 528.3`) with 0 trimmed drafts, 0 OOB, and 0 OOM.
pub const v24_c128_single_wave_env = batch.v24_c128_single_wave_env;
pub const v24_single_wave_max_rows = batch.v24_single_wave_max_rows;
pub const v24_single_wave_min_lanes = batch.v24_single_wave_min_lanes;
pub const v24C128SingleWaveEnabledFor = batch.v24C128SingleWaveEnabledFor;
pub const v24C128SingleWaveEnabled = batch.v24C128SingleWaveEnabled;
pub const preBestRowsEligible = batch.v24PreBestRowsEligible;
pub const SingleWaveSplit = batch.SingleWaveSplit;
pub const planSingleWaveSplit = batch.planSingleWaveSplit;

/// The drafted windows verified in shared passes of up to `cap` rows (both ranks' at TP=2), then drawn.
pub fn windows(self: anytype, wins: []const be.Window, out: []be.Verified, drafted: []const usize, row_ids: []const [mtp.max_rows]u32, cap: usize) !void {
    var seqs: [round_streams]*prompt.Seq = undefined;
    var ds: [round_streams]*mtp.Draft = undefined;
    var idss: [round_streams][]const u32 = undefined;
    var lane_rows_buf: [round_streams]usize = undefined;
    const single_wave = v24C128SingleWaveEnabled();
    const SelfT = @TypeOf(self.*);
    const has_head = @hasField(SelfT, "head");
    const has_engine = @hasField(SelfT, "engine");
    const batch_draw = @import("cuda_draw_batch.zig");
    var at: usize = 0;
    while (at < drafted.len) {
        // SG-8B: When TF_THOR_V24_C128_SINGLE_WAVE=1 and an unranked >=64-lane greedy Head2 batch exceeds `cap` (512),
        // pack up to 768 rows into ONE 40-layer pass (Chunk A <=512 via pre_best + Chunk B <=rows_a via per-lane d.logits).
        var eff_cap = cap;
        var can_super = false;
        if (comptime has_head and has_engine) {
            const h2_max = @import("cuda_head2.zig").max_rows;
            const draw_batch_on_sw = self.head.?.draw_batch.on;
            if (single_wave and self.ranks == null and cap >= h2_max and drafted.len - at >= v24_single_wave_min_lanes and
                draw_batch_on_sw and !@import("cuda_batch_state.zig").verifyHostLogits() and
                self.engine.chunk >= v24_single_wave_max_rows)
            {
                if (self.engine.head2) |eh2| if (eh2.check == null) {
                    if (self.engine.head_q.native) |hw| {
                        if (hw.mode == .bf16 and hw.scale == 1.0 and @import("cuda").qmmf.slices(hw) == 1) {
                            can_super = true;
                            eff_cap = @min(v24_single_wave_max_rows, self.engine.chunk);
                        }
                    }
                };
            }
        }
        var n: usize = 0;
        var rows: usize = 0;
        while (at + n < drafted.len and n < round_streams) : (n += 1) {
            const w = wins[drafted[at + n]];
            if (n > 0 and rows + w.rows() > eff_cap) break;
            const l = try self.lane(w.stream);
            seqs[n] = &l.seq;
            ds[n] = &l.draft.?;
            idss[n] = row_ids[drafted[at + n]][0..w.rows()];
            lane_rows_buf[n] = w.rows();
            rows += w.rows();
        }
        var super_split: ?SingleWaveSplit = null;
        if (can_super and rows > cap) {
            var all_greedy = true;
            for (drafted[at..][0..n], ds[0..n]) |wi, d| {
                const w = wins[wi];
                if (headK(w) != 1 or !batch_draw.matching(w.stream.sampling, w.masks, 0) or d.logits.ptr == 0 or w.rows() > d.layout.rows) {
                    all_greedy = false;
                    break;
                }
            }
            if (all_greedy) {
                if (comptime has_head and has_engine) {
                    super_split = planSingleWaveSplit(lane_rows_buf[0..n], cap, @import("cuda_head2.zig").max_rows);
                }
            }
            if (super_split == null) {
                // Non-greedy, masked, or invalid split: fall back cleanly to exact `cap` wave packing.
                n = 0;
                rows = 0;
                while (at + n < drafted.len and n < round_streams) : (n += 1) {
                    const w = wins[drafted[at + n]];
                    if (n > 0 and rows + w.rows() > cap) break;
                    const l = try self.lane(w.stream);
                    seqs[n] = &l.seq;
                    ds[n] = &l.draft.?;
                    idss[n] = row_ids[drafted[at + n]][0..w.rows()];
                    lane_rows_buf[n] = w.rows();
                    rows += w.rows();
                }
            }
        }
        const draw_batch_on = if (has_head) self.head.?.draw_batch.on else true;
        const use_group_draw = n > 1 and cap > 1 and self.ranks == null and draw_batch_on and !@import("cuda_batch_state.zig").verifyHostLogits();
        var group_k: usize = 0;
        if (use_group_draw) {
            for (drafted[at..][0..n]) |wi| {
                const w = wins[wi];
                if (w.masks.len != 0) continue;
                const sm = w.stream.sampling;
                if (mtp.isSampled(sm) and group_k == 0 and draw.usable(sm.?)) group_k = sm.?.top_k;
            }
        }
        for (drafted[at..][0..n], ds[0..n], 0..) |wi, d, i| {
            d.head_k = headK(wins[wi]);
            if (super_split) |sw| {
                // Chunk A [0..sw.split) skips logits copy (uses pre_best); Chunk B [sw.split..n) receives per-lane d.logits.
                d.skip_logits = i < sw.split;
            } else {
                d.skip_logits = use_group_draw and batch_draw.matching(wins[wi].stream.sampling, wins[wi].masks, group_k);
            }
        }
        var pre_best: u64 = 0;
        if (comptime has_head and has_engine) {
            if (super_split != null) {
                pre_best = self.head.?.draw_batch.device.ptr;
            } else if (use_group_draw and group_k == 0 and preBestRowsEligible(single_wave, rows, @import("cuda").qmmf.prompt_rows, @import("cuda_head2.zig").max_rows)) {
                if (self.engine.head2) |eh2| if (eh2.check == null) {
                    if (self.engine.head_q.native) |hw| {
                        if (hw.mode == .bf16 and hw.scale == 1.0 and @import("cuda").qmmf.slices(hw) == 1) {
                            var all_h2 = true;
                            for (ds[0..n]) |d| {
                                if (d.head_k != 1 or !d.skip_logits) {
                                    all_h2 = false;
                                    break;
                                }
                            }
                            if (all_h2) pre_best = self.head.?.draw_batch.device.ptr;
                        }
                    }
                };
            }
        }
        const vl1_batch_on = n >= 2 and cap > 1 and self.ranks == null and v28_opt.vl1EnabledForBatch(n) and rows <= v28_opt.vl1_max_rows;
        var vl1_alive_buf: [v28_opt.vl1_max_rows]u8 = undefined;
        if (vl1_batch_on) {
            var r_off: usize = 0;
            for (drafted[at..][0..n]) |wi| {
                const w = wins[wi];
                const wr = w.rows();
                @memset(vl1_alive_buf[r_off..][0..wr], 1);
                out[wi].vl1_cap = null;
                if (w.masks.len == 0 and w.parents == null and wr >= 2 and w.tokens.len == wr - 1) {
                    if (v28_opt.lookupVl1Cap(@intFromPtr(w.stream), w.pending, w.tokens[0], @intCast(wr - 1))) |k_eff| {
                        if (k_eff + 1 < wr) {
                            @memset(vl1_alive_buf[r_off + k_eff + 1 .. r_off + wr], 0);
                            out[wi].vl1_cap = k_eff;
                        }
                    }
                }
                r_off += wr;
            }
            v28_opt.beginActiveVl1(vl1_alive_buf[0..rows]);
        }
        {
            defer if (vl1_batch_on) v28_opt.endActiveVl1();
            if (n == 1 or cap <= 1) {
                // TF_FLASHNEXT_GRAPH_TAIL: draws' own condition for its row best, known before the pass
                for (drafted[at..][0..n], ds[0..n]) |wi, d| d.best_ahead = @import("cuda_mtp_draw.zig").bestFirst(wins[wi].stream.sampling, wins[wi].masks);
                for (seqs[0..n], ds[0..n], idss[0..n]) |q, d, ids| try self.ops().verify(q, d, ids);
            } else if (self.ranks) |r| {
                try r.verifyMany(@TypeOf(self.tri()), self.tri(), seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
            } else if (comptime @hasDecl(@TypeOf(self.ops()), "verifyManyBest")) {
                try self.ops().verifyManyBest(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr, pre_best);
            } else try self.ops().verifyMany(seqs[0..n], ds[0..n], idss[0..n], self.logits.ptr);
        }
        if (n > 1 and cap > 1 and self.ranks == null) {
            var sms: [round_streams]?mtp.Sampling = undefined;
            var masks: [round_streams][]const u32 = undefined;
            var outputs: [round_streams][]u32 = undefined;
            for (drafted[at..][0..n], 0..) |wi, i| {
                sms[i] = wins[wi].stream.sampling;
                masks[i] = wins[wi].masks;
                outputs[i] = out[wi].sampled[0..wins[wi].rows()];
            }
            if (super_split) |sw| {
                if (comptime @hasDecl(@TypeOf(self.ops()), "drawsManyEx")) {
                    try self.ops().drawsManyEx(self.logits.ptr, ds[0..sw.split], sms[0..sw.split], masks[0..sw.split], outputs[0..sw.split], pre_best != 0);
                } else try self.ops().drawsMany(self.logits.ptr, ds[0..sw.split], sms[0..sw.split], masks[0..sw.split], outputs[0..sw.split]);
                for (sw.split..n) |i| {
                    ds[i].best_queued = false;
                    try self.ops().draws(ds[i], sms[i], masks[i], outputs[i]);
                }
            } else if (comptime @hasDecl(@TypeOf(self.ops()), "drawsManyEx")) {
                try self.ops().drawsManyEx(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n], pre_best != 0);
            } else try self.ops().drawsMany(self.logits.ptr, ds[0..n], sms[0..n], masks[0..n], outputs[0..n]);
        } else for (drafted[at..][0..n], ds[0..n]) |wi, d| try self.ops().draws(d, wins[wi].stream.sampling, wins[wi].masks, out[wi].sampled[0..wins[wi].rows()]);
        at += n;
    }
}

/// The two-stage head's k for a window's draws (cuda_head2.zig): 1 greedy, top_k when TF_FLASHNEXT_HEAD2_TOPK=1, else 0.
fn headK(w: be.Window) u8 {
    if (w.masks.len != 0) return 0;
    const sm = w.stream.sampling;
    if (!mtp.isSampled(sm)) return 1;
    if (draw.usable(sm.?) and @import("cuda_head2.zig").topkOn()) return @intCast(sm.?.top_k);
    return 0;
}

test {
    _ = @import("cuda_lanes_verify_test.zig");
}

test "V24 SG-8A/B: TF_THOR_V24_C128_SINGLE_WAVE env parsing, rows==512 pre_best, and single-wave split bounds" {
    const t = std.testing;
    try t.expect(!v24C128SingleWaveEnabledFor(null));
    try t.expect(!v24C128SingleWaveEnabledFor("0"));
    try t.expect(!v24C128SingleWaveEnabledFor("false"));
    try t.expect(v24C128SingleWaveEnabledFor("1"));
    try t.expect(v24C128SingleWaveEnabledFor(" true "));

    // SG-8A: default OFF blocks rows == 512; ON enables exact rows == 512 while still rejecting 513.
    try t.expect(preBestRowsEligible(false, 511, 512, 512));
    try t.expect(!preBestRowsEligible(false, 512, 512, 512));
    try t.expect(preBestRowsEligible(true, 512, 512, 512));
    try t.expect(!preBestRowsEligible(true, 513, 512, 512));
    try t.expect(!preBestRowsEligible(true, 0, 512, 512));

    // SG-8B: C128 M_tot = 528 (124x4 + 4x8) -> Chunk A = 512 (126 lanes: 124*4 + 2*8), Chunk B = 16 (2 lanes: 2*8).
    var rows_c128: [128]usize = undefined;
    for (0..124) |i| rows_c128[i] = 4;
    for (124..128) |i| rows_c128[i] = 8;
    const sw = planSingleWaveSplit(&rows_c128, 512, 512).?;
    try t.expectEqual(@as(usize, 126), sw.split);
    try t.expectEqual(@as(usize, 512), sw.rows_a);
    try t.expectEqual(@as(usize, 16), sw.rows_b);
    try t.expect(sw.rows_b <= sw.rows_a and sw.rows_b <= 512);

    // Worst-case 768 rows (128x6) -> split = 85 (510 rows), tail = 43 (258 rows <= 510).
    var rows_768: [128]usize = @splat(6);
    const sw768 = planSingleWaveSplit(&rows_768, 512, 512).?;
    try t.expectEqual(@as(usize, 85), sw768.split);
    try t.expectEqual(@as(usize, 510), sw768.rows_a);
    try t.expectEqual(@as(usize, 258), sw768.rows_b);

    // Rejects <=512 (no tail needed) and >1024 (tail > rows_a).
    var rows_512: [128]usize = @splat(4);
    try t.expect(planSingleWaveSplit(&rows_512, 512, 512) == null);
    var rows_big: [128]usize = @splat(9);
    try t.expect(planSingleWaveSplit(&rows_big, 512, 512) == null);
}
