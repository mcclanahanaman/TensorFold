//! Host unit tests for V25 Track B Iteration 2: Structural-Only JSON-SAM (`json_sam.zig`)
//! and non-preempting `SuffixLookup` / `queryJsonStructural` integration (`proposer.zig`).
const std = @import("std");
const slot_sam = @import("slot_sam.zig");
const json_sam = @import("json_sam.zig");
const proposer = @import("proposer.zig");

fn buildTestVocab(gpa: std.mem.Allocator, pieces: []const []const u8) !slot_sam.Vocab {
    var vocab: slot_sam.Vocab = .{};
    errdefer vocab.deinit(gpa);
    var total_b: usize = 0;
    for (pieces) |s| total_b += s.len;
    vocab.arena = try gpa.alloc(u8, total_b);
    vocab.offs = try gpa.alloc(u32, pieces.len);
    vocab.lens = try gpa.alloc(u16, pieces.len);
    var off: usize = 0;
    for (pieces, 0..) |s, idx| {
        vocab.offs[idx] = @intCast(off);
        vocab.lens[idx] = @intCast(s.len);
        @memcpy(vocab.arena[off..][0..s.len], s);
        off += s.len;
    }
    try vocab.buildReverse(gpa);
    return vocab;
}

fn tokId(v: *const slot_sam.Vocab, s: []const u8) u32 {
    return @intCast(v.ids.get(s).?);
}

test "V25 P1a: JsonSam flags default OFF and parse cleanly" {
    const t = std.testing;
    try t.expect(!json_sam.enabledFor(null));
    try t.expect(!json_sam.enabledFor("0"));
    try t.expect(json_sam.enabledFor("1"));
    try t.expect(!json_sam.graftEnabledFor(null));
    try t.expect(json_sam.graftEnabledFor("true"));
}

test "V25 P1a Iter-2: queryStructuralOnly matches schema runs, NEVER emits stale values, and handles BPE-merged hex & variable strings" {
    const t = std.testing;
    const gpa = t.allocator;

    const pieces = [_][]const u8{
        "{\"",     "nodes",   "\":[{\"", "id",       "\":\"",    "node",
        "-",       "0",       "1",       "2",        "3",        "4",
        "5",       "6",       "7",       "8",        "9",        "\",\"",
        "thermal", "_c",      "\":{\"",  "gpu",      "\":",      ",\"",
        "cpu",     "soc",     "},\"",    "job",      "_id",      "f",
        "a",       "c",       "e",       "b",        "d",        "ab",
        "cd",      "},{\"",   "queue",   "real",     "time",     "-inf",
        "erence",  "healthy", "true",    "false",    "}",        "]",
        "int",     " ",       "x",       "=",        ";",        "(",
        ")",       "{",       "return",  "The",      " quick",   " brown",
        " fox",    ".",       "\n",      "\"",       "\\\"",     "say",
        "status",  "ok",      "degraded","def",      "foo",      ":",
    };
    var vocab = try buildTestVocab(gpa, &pieces);
    defer vocab.deinit(gpa);

    const hist1 = [_]u32{
        tokId(&vocab, "{\""),   tokId(&vocab, "nodes"),   tokId(&vocab, "\":[{\""),
        tokId(&vocab, "id"),    tokId(&vocab, "\":\""),   tokId(&vocab, "node"),    tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "1"),
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),      tokId(&vocab, "\":{\""),
        tokId(&vocab, "gpu"),   tokId(&vocab, "\":"),     tokId(&vocab, "6"),       tokId(&vocab, "2"),
        tokId(&vocab, ",\""),   tokId(&vocab, "cpu"),     tokId(&vocab, "\":"),     tokId(&vocab, "5"), tokId(&vocab, "4"),
        tokId(&vocab, ",\""),   tokId(&vocab, "soc"),     tokId(&vocab, "\":"),     tokId(&vocab, "6"), tokId(&vocab, "1"),
        tokId(&vocab, "},\""),  tokId(&vocab, "job"),     tokId(&vocab, "_id"),     tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),   tokId(&vocab, "-"),       tokId(&vocab, "7"),       tokId(&vocab, "f"), tokId(&vocab, "3"), tokId(&vocab, "a"),
        tokId(&vocab, "9"),     tokId(&vocab, "1"),       tokId(&vocab, "c"),       tokId(&vocab, "2"),
        tokId(&vocab, "\",\""), tokId(&vocab, "queue"),   tokId(&vocab, "\":\""),   tokId(&vocab, "real"), tokId(&vocab, "time"), tokId(&vocab, "-inf"), tokId(&vocab, "erence"),
        tokId(&vocab, "\",\""), tokId(&vocab, "healthy"), tokId(&vocab, "\":"),     tokId(&vocab, "true"),
        tokId(&vocab, "},{\""), tokId(&vocab, "id"),      tokId(&vocab, "\":\""),   tokId(&vocab, "node"), tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "2"),
    };

    var sess: json_sam.Session = .{};
    defer sess.deinit(gpa);
    var pred: [32]u32 = undefined;

    // 1. At end of `"node-02"`, emits structural-only `","thermal_c":{"gpu":` (6 tokens) and STOPS before `"gpu"`'s numeric value!
    const hit1 = try sess.queryStructuralOnly(gpa, &vocab, &hist1, &.{}, 3, &pred);
    try t.expect(sess.isJsonActive());
    try t.expect(hit1.from_val_end);
    try t.expectEqual(@as(usize, 6), hit1.run);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
    }, pred[0..hit1.run]);

    // 2. After `"gpu":71`, emits `,"cpu":` (3 tokens) and STOPS before `"cpu"` value.
    const tail_gpu = [_]u32{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
        tokId(&vocab, "7"),      tokId(&vocab, "1"),
    };
    const hit2 = try sess.queryStructuralOnly(gpa, &vocab, &hist1, &tail_gpu, 3, &pred);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":") }, pred[0..hit2.run]);

    // 3. Mid-value (only 1 digit `"gpu":7`): refuses premature closure!
    const hit_mid = try sess.queryStructuralOnly(gpa, &vocab, &hist1, tail_gpu[0 .. tail_gpu.len - 1], 3, &pred);
    try t.expectEqual(@as(usize, 0), hit_mid.run);

    // 4. BPE-merged hex string (`"job-12ab34cd"` = 8 tokens, SAME 12 chars as `"job-7f3a91c2"` = 10 tokens!):
    //    Matches via `val_chars == 12` and emits `","queue":"` WITHOUT copying `"realtime-inference"`!
    const tail_bpe_hex = [_]u32{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"), tokId(&vocab, "7"), tokId(&vocab, "1"),
        tokId(&vocab, ",\""),    tokId(&vocab, "cpu"),    tokId(&vocab, "\":"), tokId(&vocab, "5"), tokId(&vocab, "8"),
        tokId(&vocab, ",\""),    tokId(&vocab, "soc"),    tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "5"),
        tokId(&vocab, "},\""),   tokId(&vocab, "job"),    tokId(&vocab, "_id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),    tokId(&vocab, "-"),      tokId(&vocab, "1"),   tokId(&vocab, "2"),
        tokId(&vocab, "ab"),     tokId(&vocab, "3"),      tokId(&vocab, "4"),   tokId(&vocab, "cd"),
    };
    const hit_bpe = try sess.queryStructuralOnly(gpa, &vocab, &hist1, &tail_bpe_hex, 3, &pred);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\"") }, pred[0..hit_bpe.run]);

    // 5. After `"queue":"realtime-inference"` on node-02: emits `","healthy":` and NEVER emits stale boolean `"true"`!
    var hist2: std.ArrayList(u32) = .empty;
    defer hist2.deinit(gpa);
    try hist2.appendSlice(gpa, &hist1);
    try hist2.appendSlice(gpa, &tail_bpe_hex);
    try hist2.appendSlice(gpa, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\""),
        tokId(&vocab, "real"),  tokId(&vocab, "time"),  tokId(&vocab, "-inf"), tokId(&vocab, "erence"),
    });
    const hit_no_bool = try sess.queryStructuralOnly(gpa, &vocab, hist2.items, &.{}, 3, &pred);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "\",\""), tokId(&vocab, "healthy"), tokId(&vocab, "\":") }, pred[0..hit_no_bool.run]);

    // 6. On node-02 end (`"healthy":false`, 1 prior occurrence): emits structural `},{"id":"` (3 tokens, no stale value).
    try hist2.appendSlice(gpa, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "healthy"), tokId(&vocab, "\":"), tokId(&vocab, "false"),
    });
    const hit_node_2 = try sess.queryStructuralOnly(gpa, &vocab, hist2.items, &.{}, 3, &pred);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "},{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\"") }, pred[0..hit_node_2.run]);

    //    On node-03 (after 2 prior records):
    //    (a) After `"soc":68`, invariant prefix emits `},"job_id":"job-` (6 tokens, STOPS before hex!).
    //    (b) After `"job-..."`, emits `","queue":"` (3 tokens, does NOT copy full value `"realtime-inference"`!).
    //    (c) After `"healthy":true`, invariant prefix emits `},{"id":"node-` (5 tokens, strips `"0"` so `node-10` won't break!).
    try hist2.appendSlice(gpa, &.{
        tokId(&vocab, "},{\""), tokId(&vocab, "id"),      tokId(&vocab, "\":\""), tokId(&vocab, "node"), tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "3"),
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),    tokId(&vocab, "\":{\""),
        tokId(&vocab, "gpu"),   tokId(&vocab, "\":"),     tokId(&vocab, "7"),     tokId(&vocab, "9"),
        tokId(&vocab, ",\""),   tokId(&vocab, "cpu"),     tokId(&vocab, "\":"),   tokId(&vocab, "6"), tokId(&vocab, "0"),
        tokId(&vocab, ",\""),   tokId(&vocab, "soc"),     tokId(&vocab, "\":"),   tokId(&vocab, "6"), tokId(&vocab, "8"),
    });
    const hit_lcp = try sess.queryStructuralOnly(gpa, &vocab, hist2.items, &.{}, 3, &pred);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "},\""), tokId(&vocab, "job"), tokId(&vocab, "_id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),  tokId(&vocab, "-"),
    }, pred[0..hit_lcp.run]);

    const tail_job3 = [_]u32{
        tokId(&vocab, "},\""), tokId(&vocab, "job"), tokId(&vocab, "_id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),  tokId(&vocab, "-"),   tokId(&vocab, "9"),   tokId(&vocab, "a"),
        tokId(&vocab, "b"),    tokId(&vocab, "c"),   tokId(&vocab, "1"),   tokId(&vocab, "2"),
        tokId(&vocab, "3"),    tokId(&vocab, "4"),
    };
    const hit_no_full_str = try sess.queryStructuralOnly(gpa, &vocab, hist2.items, &tail_job3, 3, &pred);
    // Must stop right after `":"` (3 tokens) and NOT copy full identical string `"realtime-inference"`!
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\"") }, pred[0..hit_no_full_str.run]);

    try hist2.appendSlice(gpa, &tail_job3);
    try hist2.appendSlice(gpa, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\""),
        tokId(&vocab, "real"),  tokId(&vocab, "time"),  tokId(&vocab, "-inf"), tokId(&vocab, "erence"),
        tokId(&vocab, "\",\""), tokId(&vocab, "healthy"), tokId(&vocab, "\":"), tokId(&vocab, "true"),
    });
    const hit_node_prefix = try sess.queryStructuralOnly(gpa, &vocab, hist2.items, &.{}, 3, &pred);
    try t.expect(hit_node_prefix.count >= 2);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "},{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "node"),  tokId(&vocab, "-"),
    }, pred[0..hit_node_prefix.run]);

    // 7. Variable-length string field (`"status":"ok"` len=2 vs `"status":"degraded"` len=8):
    //    Refuses premature `from_val_end` mid-value, only fires AFTER actual closing `","` delimiter!
    const var_hist = [_]u32{
        tokId(&vocab, "{\""),   tokId(&vocab, "id"),     tokId(&vocab, "\":\""), tokId(&vocab, "1"),
        tokId(&vocab, "\",\""), tokId(&vocab, "status"), tokId(&vocab, "\":\""), tokId(&vocab, "ok"),
        tokId(&vocab, "\",\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),   tokId(&vocab, "6"), tokId(&vocab, "2"),
        tokId(&vocab, "},{\""), tokId(&vocab, "id"),     tokId(&vocab, "\":\""), tokId(&vocab, "2"),
        tokId(&vocab, "\",\""), tokId(&vocab, "status"), tokId(&vocab, "\":\""), tokId(&vocab, "degraded"),
        tokId(&vocab, "\",\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),   tokId(&vocab, "5"), tokId(&vocab, "4"),
        tokId(&vocab, "},{\""), tokId(&vocab, "id"),     tokId(&vocab, "\":\""), tokId(&vocab, "3"),
        tokId(&vocab, "\",\""), tokId(&vocab, "status"), tokId(&vocab, "\":\""), tokId(&vocab, "ok"),
    };
    var var_sess: json_sam.Session = .{};
    defer var_sess.deinit(gpa);
    const hit_var_mid = try var_sess.queryStructuralOnly(gpa, &vocab, &var_hist, &.{}, 3, &pred);
    try t.expectEqual(@as(usize, 0), hit_var_mid.run);
    const hit_var_closed = try var_sess.queryStructuralOnly(gpa, &vocab, &var_hist, &.{tokId(&vocab, "\",\"")}, 3, &pred);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "gpu"), tokId(&vocab, "\":") }, pred[0..hit_var_closed.run]);

    // 8. BUG #1 FIX: SuffixLookup.propose NEVER preempts DSpark-24 with JSON-SAM copies!
    //    AND `queryJsonStructural` handles `history` ALREADY ending with `pending` (no double-pending bug!).
    var sl = try proposer.SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer sl.deinit();
    sl.test_vocab = &vocab;
    const direct = try sl.propose(&hist1, 16);
    // `hist1` has no >=8-token Dual-SAM match at `node-02`, so propose MUST return empty (no DSpark bypass!).
    try t.expectEqual(@as(usize, 0), direct.len);
    proposer.syncJsonHistory(sl.proposer(), &hist1, true);
    try t.expect(proposer.isJsonActive(sl.proposer()));

    var gbuf: [16]u32 = undefined;
    // Simulate `drafted.zig` where `it.tokens` (`hist_with_pending`) ALREADY ends with `it.pending` (`"7"`)!
    var hist_gpu7: std.ArrayList(u32) = .empty;
    defer hist_gpu7.deinit(gpa);
    try hist_gpu7.appendSlice(gpa, &hist1);
    try hist_gpu7.appendSlice(gpa, tail_gpu[0 .. tail_gpu.len - 1]); // ends with `"7"`!
    const pending_7 = tokId(&vocab, "7");
    const pos_7: u64 = @intCast(hist_gpu7.items.len);
    for ([_][]const u8{ "1", "2", "0", "3" }) |dig| {
        const leaf_g = proposer.queryJsonStructural(sl.proposer(), hist_gpu7.items, pending_7, pos_7, &.{tokId(&vocab, dig)}, &gbuf);
        try t.expectEqualSlices(u32, &.{ tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":") }, leaf_g);
    }

    // 9. Non-JSON C++/Python code (even after an early dict literal!) & prose NEVER trigger `isJsonActive()`!
    var code_sess: json_sam.Session = .{};
    defer code_sess.deinit(gpa);
    const code_toks = [_]u32{
        tokId(&vocab, "{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\""), tokId(&vocab, "1"),
        tokId(&vocab, "\",\""), tokId(&vocab, "gpu"), tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "}"),
        tokId(&vocab, "\n"), tokId(&vocab, "{"), tokId(&vocab, " "), tokId(&vocab, "int"), tokId(&vocab, " "),
        tokId(&vocab, "x"), tokId(&vocab, "="), tokId(&vocab, "1"), tokId(&vocab, ";"),
        tokId(&vocab, "return"), tokId(&vocab, " "), tokId(&vocab, "x"), tokId(&vocab, ";"),
    };
    try code_sess.syncHistory(gpa, &vocab, &code_toks);
    try t.expect(!code_sess.isJsonActive());
    try t.expectEqual(@as(u32, 0), code_sess.committed.kv_pairs);

    var prose_sess: json_sam.Session = .{};
    defer prose_sess.deinit(gpa);
    const prose_toks = [_]u32{ tokId(&vocab, "The"), tokId(&vocab, " quick"), tokId(&vocab, " brown"), tokId(&vocab, " fox"), tokId(&vocab, ".") };
    try prose_sess.syncHistory(gpa, &vocab, &prose_toks);
    try t.expect(!prose_sess.isJsonActive());
}
