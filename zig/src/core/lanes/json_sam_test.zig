//! Host unit tests for V25 Track B P1a/P1b JSON/KV-aware Slot-SAM (`json_sam.zig`)
//! and `SuffixLookup` / `queryGraftBranchAfter` integration (`proposer.zig`).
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

test "V25 P1a: JsonSam flags default OFF and parse overrides cleanly" {
    const t = std.testing;
    try t.expect(!json_sam.enabledFor(null));
    try t.expect(!json_sam.enabledFor("0"));
    try t.expect(json_sam.enabledFor("1"));
    try t.expect(!json_sam.graftEnabledFor(null));
    try t.expect(json_sam.graftEnabledFor("true"));
    try t.expectEqual(@as(?i64, null), json_sam.copyMatchOverrideFor(null));
    try t.expectEqual(@as(?i64, null), json_sam.copyMatchOverrideFor("0"));
    try t.expectEqual(@as(?i64, 4), json_sam.copyMatchOverrideFor("4"));
    try t.expectEqual(@as(?i64, 3), json_sam.copyMatchOverrideFor("2"));
    try t.expectEqual(@as(?i64, 8), json_sam.copyMatchOverrideFor("12"));
}

test "V25 P1a: JsonSam matches minified JSON schema runs across arbitrary numbers, hex IDs, and invariant values" {
    const t = std.testing;
    const gpa = t.allocator;

    const pieces = [_][]const u8{
        "{\"",       "nodes",     "\":[{\"", "id",        "\":\"",   "node",
        "-",         "0",         "1",       "2",         "3",       "4",
        "5",         "6",         "7",       "8",         "9",       "\",\"",
        "thermal",   "_c",        "\":{\"",  "gpu",       "\":",     ",\"",
        "cpu",       "soc",       "},\"",    "job",       "_id",     "f",
        "a",         "c",         "e",       "b",         "d",       "},{\"",
        "queue",     "real",      "time",    "-inf",      "erence",  "healthy",
        "true",      "}",         "]",       "int",       " ",       "x",
        "=",         ";",         "(",       ")",         "{",       "return",
        "The",       " quick",    " brown",  " fox",      ".",       "\n",
        "  \"",      "\": ",      ",\n",     "\"",        "\\\"",    "say",
    };
    var vocab = try buildTestVocab(gpa, &pieces);
    defer vocab.deinit(gpa);

    const hist1 = [_]u32{
        tokId(&vocab, "{\""),     tokId(&vocab, "nodes"),   tokId(&vocab, "\":[{\""),
        tokId(&vocab, "id"),      tokId(&vocab, "\":\""),   tokId(&vocab, "node"),    tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "1"),
        tokId(&vocab, "\",\""),   tokId(&vocab, "thermal"), tokId(&vocab, "_c"),      tokId(&vocab, "\":{\""),
        tokId(&vocab, "gpu"),     tokId(&vocab, "\":"),     tokId(&vocab, "6"),       tokId(&vocab, "2"),
        tokId(&vocab, ",\""),     tokId(&vocab, "cpu"),     tokId(&vocab, "\":"),     tokId(&vocab, "5"), tokId(&vocab, "4"),
        tokId(&vocab, ",\""),     tokId(&vocab, "soc"),     tokId(&vocab, "\":"),     tokId(&vocab, "6"), tokId(&vocab, "1"),
        tokId(&vocab, "},\""),    tokId(&vocab, "job"),     tokId(&vocab, "_id"),     tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),     tokId(&vocab, "-"),       tokId(&vocab, "7"),       tokId(&vocab, "f"), tokId(&vocab, "3"), tokId(&vocab, "a"),
        tokId(&vocab, "9"),       tokId(&vocab, "1"),       tokId(&vocab, "c"),       tokId(&vocab, "2"),
        tokId(&vocab, "\",\""),   tokId(&vocab, "queue"),   tokId(&vocab, "\":\""),   tokId(&vocab, "real"), tokId(&vocab, "time"), tokId(&vocab, "-inf"), tokId(&vocab, "erence"),
        tokId(&vocab, "\",\""),   tokId(&vocab, "healthy"), tokId(&vocab, "\":"),     tokId(&vocab, "true"),
        tokId(&vocab, "},{\""),   tokId(&vocab, "id"),      tokId(&vocab, "\":\""),   tokId(&vocab, "node"), tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "2"),
    };

    var sess: json_sam.Session = .{};
    defer sess.deinit(gpa);
    var pred: [32]u32 = undefined;

    // 1. At end of `"node-02"`, predicts `","thermal_c":{"gpu":` (6 tokens!)
    const hit1 = try sess.query(gpa, &vocab, &hist1, &.{}, 3, &pred);
    try t.expect(sess.isJsonActive());
    try t.expect(hit1.from_val_end);
    try t.expectEqual(@as(usize, 3), hit1.length);
    try t.expectEqual(@as(usize, 6), hit1.run);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
    }, pred[0..hit1.run]);

    // 2. After `"gpu":71` (new digits), predicts `,"cpu":` (3 tokens!)
    const tail_gpu = [_]u32{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
        tokId(&vocab, "7"),      tokId(&vocab, "1"),
    };
    const hit2 = try sess.query(gpa, &vocab, &hist1, &tail_gpu, 3, &pred);
    try t.expect(hit2.length >= 10);
    try t.expectEqual(@as(usize, 3), hit2.run);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":") }, pred[0..hit2.run]);

    // 3. After `"soc":65`, predicts `},"job_id":"` (4 tokens!)
    const tail_soc = [_]u32{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"), tokId(&vocab, "7"), tokId(&vocab, "1"),
        tokId(&vocab, ",\""),    tokId(&vocab, "cpu"),    tokId(&vocab, "\":"), tokId(&vocab, "5"), tokId(&vocab, "8"),
        tokId(&vocab, ",\""),    tokId(&vocab, "soc"),    tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "5"),
    };
    const hit3 = try sess.query(gpa, &vocab, &hist1, &tail_soc, 3, &pred);
    try t.expect(hit3.length >= 16);
    try t.expectEqual(@as(usize, 4), hit3.run);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "},\""), tokId(&vocab, "job"), tokId(&vocab, "_id"), tokId(&vocab, "\":\"") }, pred[0..hit3.run]);

    // 4. After `"job_id":"job-1c8e44a7"` (brand-new 8-char random hex), predicts `","queue":"` (3 tokens!)
    const tail_job = [_]u32{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"), tokId(&vocab, "7"), tokId(&vocab, "1"),
        tokId(&vocab, ",\""),    tokId(&vocab, "cpu"),    tokId(&vocab, "\":"), tokId(&vocab, "5"), tokId(&vocab, "8"),
        tokId(&vocab, ",\""),    tokId(&vocab, "soc"),    tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "5"),
        tokId(&vocab, "},\""),   tokId(&vocab, "job"),    tokId(&vocab, "_id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),    tokId(&vocab, "-"),      tokId(&vocab, "1"),   tokId(&vocab, "c"), tokId(&vocab, "8"),
        tokId(&vocab, "e"),      tokId(&vocab, "4"),      tokId(&vocab, "4"),   tokId(&vocab, "a"), tokId(&vocab, "7"),
    };
    const hit4 = try sess.query(gpa, &vocab, &hist1, &tail_job, 3, &pred);
    try t.expect(hit4.length >= 20);
    try t.expectEqual(@as(usize, 3), hit4.run);
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\"") }, pred[0..hit4.run]);

    // 5. Mid-value (only 1 digit of `"gpu":7`): does NOT prematurely close value!
    const hit_mid = try sess.query(gpa, &vocab, &hist1, tail_gpu[0 .. tail_gpu.len - 1], 3, &pred);
    try t.expectEqual(@as(usize, 0), hit_mid.run);

    // 6. On node-03 (after 2 prior occurrences), invariant LCP extends `},"job_id":"` -> `},"job_id":"job-` (6 tokens!)
    var hist2: std.ArrayList(u32) = .empty;
    defer hist2.deinit(gpa);
    try hist2.appendSlice(gpa, &hist1);
    try hist2.appendSlice(gpa, &tail_job);
    try hist2.appendSlice(gpa, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "queue"), tokId(&vocab, "\":\""),
        tokId(&vocab, "real"),  tokId(&vocab, "time"),  tokId(&vocab, "-inf"), tokId(&vocab, "erence"),
        tokId(&vocab, "\",\""), tokId(&vocab, "healthy"), tokId(&vocab, "\":"), tokId(&vocab, "true"),
        tokId(&vocab, "},{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\""), tokId(&vocab, "node"), tokId(&vocab, "-"), tokId(&vocab, "0"), tokId(&vocab, "3"),
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"), tokId(&vocab, "\":{\""),
        tokId(&vocab, "gpu"), tokId(&vocab, "\":"), tokId(&vocab, "7"), tokId(&vocab, "9"),
        tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "0"),
        tokId(&vocab, ",\""), tokId(&vocab, "soc"), tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "8"),
    });
    const hit_lcp = try sess.query(gpa, &vocab, hist2.items, &.{}, 3, &pred);
    try t.expect(hit_lcp.count >= 2);
    try t.expectEqual(@as(usize, 6), hit_lcp.run);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "},\""), tokId(&vocab, "job"), tokId(&vocab, "_id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "job"),  tokId(&vocab, "-"),
    }, pred[0..hit_lcp.run]);

    // 7. Integration through SuffixLookup + queryGraftBranchAfter (P1b + P2 leaf grafting hook!):
    var sl = try proposer.SuffixLookup.init(gpa, .{ .ngram = 3, .min_match = 6 });
    defer sl.deinit();
    sl.test_vocab = &vocab;
    const direct = try sl.propose(&hist1, 16);
    try t.expect(proposer.isJsonActive(sl.proposer()));
    try t.expect(proposer.lastMatchIsJson(sl.proposer()));
    try t.expectEqual(@as(usize, 6), direct.len);
    try t.expectEqualSlices(u32, &.{
        tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
        tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
    }, direct);

    var gbuf: [16]u32 = undefined;
    // Query leaf graft for ANY sibling 2nd digit under `"gpu":7` (e.g. `1`, `2`, `0`, `3`):
    for ([_][]const u8{ "1", "2", "0", "3" }) |dig| {
        const path = [_]u32{
            tokId(&vocab, "\",\""), tokId(&vocab, "thermal"), tokId(&vocab, "_c"),
            tokId(&vocab, "\":{\""), tokId(&vocab, "gpu"),    tokId(&vocab, "\":"),
            tokId(&vocab, "7"),      tokId(&vocab, dig),
        };
        const leaf_g = proposer.queryGraftBranchAfter(sl.proposer(), &hist1, &path, &gbuf);
        try t.expectEqualSlices(u32, &.{ tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":") }, leaf_g);
    }

    // 8. Escaped quotes inside string values (`\"`) do NOT corrupt JSON state!
    const esc_hist = [_]u32{
        tokId(&vocab, "{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "say"), tokId(&vocab, "\\\""), tokId(&vocab, "1"),
        tokId(&vocab, "\",\""), tokId(&vocab, "gpu"), tokId(&vocab, "\":"), tokId(&vocab, "6"), tokId(&vocab, "2"),
        tokId(&vocab, ",\""), tokId(&vocab, "cpu"), tokId(&vocab, "\":"), tokId(&vocab, "5"), tokId(&vocab, "4"),
        tokId(&vocab, "},{\""), tokId(&vocab, "id"), tokId(&vocab, "\":\""),
        tokId(&vocab, "say"), tokId(&vocab, "\\\""), tokId(&vocab, "2"),
    };
    var esc_sess: json_sam.Session = .{};
    defer esc_sess.deinit(gpa);
    const esc_hit = try esc_sess.query(gpa, &vocab, &esc_hist, &.{}, 3, &pred);
    try t.expect(esc_sess.isJsonActive());
    try t.expectEqualSlices(u32, &.{ tokId(&vocab, "\",\""), tokId(&vocab, "gpu"), tokId(&vocab, "\":") }, pred[0..esc_hit.run]);

    // 9. Non-JSON C code and English prose NEVER activate JSON mode!
    var code_sess: json_sam.Session = .{};
    defer code_sess.deinit(gpa);
    const code_toks = [_]u32{
        tokId(&vocab, "{"), tokId(&vocab, " "), tokId(&vocab, "int"), tokId(&vocab, " "), tokId(&vocab, "x"),
        tokId(&vocab, " "), tokId(&vocab, "="), tokId(&vocab, " "),   tokId(&vocab, "1"), tokId(&vocab, ";"),
        tokId(&vocab, " "), tokId(&vocab, "return"), tokId(&vocab, " "), tokId(&vocab, "x"), tokId(&vocab, ";"), tokId(&vocab, "}"),
    };
    const code_hit = try code_sess.query(gpa, &vocab, &code_toks, &.{}, 3, &pred);
    try t.expect(!code_sess.isJsonActive());
    try t.expectEqual(@as(usize, 0), code_hit.run);

    var prose_sess: json_sam.Session = .{};
    defer prose_sess.deinit(gpa);
    const prose_toks = [_]u32{ tokId(&vocab, "The"), tokId(&vocab, " quick"), tokId(&vocab, " brown"), tokId(&vocab, " fox"), tokId(&vocab, ".") };
    const prose_hit = try prose_sess.query(gpa, &vocab, &prose_toks, &.{}, 3, &pred);
    try t.expect(!prose_sess.isJsonActive());
    try t.expectEqual(@as(usize, 0), prose_hit.run);
}
