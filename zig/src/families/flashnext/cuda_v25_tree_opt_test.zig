//! Host unit tests for V25 Track B Iteration 2 (`cuda_v25_tree_opt.zig`).
const std = @import("std");
const opt = @import("cuda_v25_tree_opt.zig");

const MiniTree16 = struct {
    nodes: u8 = 0,
    tokens: [16]u32 = @splat(0),
    parents: [16]i8 = @splat(-1),
    depths: [16]u8 = @splat(0),
    tree_mask: [16]u16 = @splat(0),
    probs: [16]f32 = @splat(0.0),

    fn validate(t: *const MiniTree16) bool {
        if (t.nodes == 0 or t.nodes > 16) return false;
        if (t.parents[0] != -1 or t.depths[0] != 0 or t.tree_mask[0] != 1) return false;
        for (1..t.nodes) |ni| {
            const p_i8 = t.parents[ni];
            if (p_i8 < 0) return false;
            const p: usize = @intCast(p_i8);
            if (p >= ni) return false;
            if (t.depths[ni] != t.depths[p] + 1) return false;
            if (t.tree_mask[ni] != (t.tree_mask[p] | (@as(u16, 1) << @intCast(ni)))) return false;
            for (1..ni) |prev| {
                if (t.parents[prev] == p_i8 and t.tokens[prev] == t.tokens[ni]) return false;
            }
        }
        return true;
    }
};

fn noLeafGraft(_: void, _: []const u32, _: *[16]u32) []const u32 {
    return &.{};
}

test "V25 P0: 4-specialist pool loader detects domain from config/basename and always loads all 4 domains" {
    const t = std.testing;
    try t.expect(!opt.poolFixEnabledFor(null));
    try t.expect(!opt.poolFixEnabledFor("0"));
    try t.expect(opt.poolFixEnabledFor("1"));

    try t.expectEqual(opt.PoolDomain.think, opt.detectPrimaryDomain(.think, "/models/aldrise_q4_dspark24_v20_deep_98k_q3"));
    try t.expectEqual(opt.PoolDomain.think, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_think_98k_q3"));
    try t.expectEqual(opt.PoolDomain.webpy, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_webpy_98k_q3"));
    try t.expectEqual(opt.PoolDomain.go, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_go_98k_q3"));
    try t.expectEqual(opt.PoolDomain.deep, opt.detectPrimaryDomain(null, "/models/dspark16_v3_q3"));

    const plan_think = opt.planExtraDomains(.think);
    try t.expectEqual(opt.PoolDomain.think, plan_think.primary);
    try t.expectEqualSlices(opt.PoolDomain, &.{ .deep, .webpy, .go }, &plan_think.extras);

    var sm = opt.SlotMap.initPrimary(.think);
    for (plan_think.extras, 0..) |dom, idx| sm.registerExtra(idx, dom);
    const all_loaded = [3]bool{ true, true, true };
    try t.expectEqual(@as(u8, 0), sm.slotFor(.think, all_loaded));
    try t.expectEqual(@as(u8, 1), sm.slotFor(.deep, all_loaded));
    try t.expectEqual(@as(u8, 2), sm.slotFor(.webpy, all_loaded));
    try t.expectEqual(@as(u8, 3), sm.slotFor(.go, all_loaded));

    const cpp = [_]u32{ 965, 1032 };
    const py = [_]u32{ 4265, 5568 };
    const web = [_]u32{ 2164, 2857, 4566, 5202, 7141, 7488 };
    const prose = [_]u32{ 2494, 3255 };
    try t.expectEqual(opt.PoolDomain.deep, opt.classifyPromptIdsV25(&.{ 4566, 16838, 4754, 3147 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.webpy, opt.classifyPromptIdsV25(&.{ 4265, 5568, 2164 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.think, opt.classifyPromptIdsV25(&.{ 2494, 3255 }, &cpp, &py, &web, &prose));
}

test "V25 P2a Iter-2: Lookahead & json_tau=0 strictly scoped to JSON (ZERO bleed on code_edit/prose!)" {
    const t = std.testing;
    try t.expect(!opt.optStopLookaheadEnabledFor(null));
    try t.expect(opt.optStopLookaheadEnabledFor("1"));
    try t.expectEqual(@as(f64, 0.0), opt.jsonMoeTauFor("0"));
    try t.expectEqual(@as(f64, 0.50), opt.jsonMoeTauFor(null));

    // Dip followed by high-conf recovery (typical `code_edit` or JSON value->key pattern).
    const p_dip = [_]f32{ 0.90, 0.10, 0.97, 0.99, 0.99, 0.98, 0.97, 0.20 };
    var surv_nonjson: [8]f64 = undefined;
    var surv_nonjson_z: [8]f64 = undefined;
    var surv_json_la: [8]f64 = undefined;
    var surv_json_zero: [8]f64 = undefined;

    // 1. Non-JSON (`in_json_mode = false`, e.g. `code_edit`): MUST NOT lookahead or use json_tau! Stops myopically at M=2!
    const m_nonjson = opt.selectMoeOptStopLookahead(&p_dip, 8, 13.8, 2.4, 0.0, 1, 1.0, false, 0.50, &surv_nonjson);
    const m_nonjson_z = opt.selectMoeOptStopLookahead(&p_dip, 8, 13.8, 2.4, 0.0, 1, 1.0, false, 0.0, &surv_nonjson_z);
    try t.expectEqual(@as(u32, 2), m_nonjson);
    try t.expectEqual(m_nonjson, m_nonjson_z);
    try t.expectEqualSlices(f64, &surv_nonjson, &surv_nonjson_z);
    try t.expectEqual(@as(f64, 1.0), surv_nonjson[0]);
    try t.expectEqual(@as(f64, 0.0), surv_nonjson[1]);

    // 2. Active JSON with `json_tau = 0.50`: bridges across dip into 5 deterministic schema tokens (M >= 7)!
    const m_json_la = opt.selectMoeOptStopLookahead(&p_dip, 8, 13.8, 2.4, 0.0, 1, 1.0, true, 0.50, &surv_json_la);
    try t.expect(m_json_la >= 7);

    // 3. Active JSON with `json_tau = 0.0`: smooth survival probabilities + global argmax E[TPR]/t(M) bridges value->schema!
    const p_json_val = [_]f32{ 0.45, 0.98, 0.99, 0.99, 0.99, 0.99, 0.10, 0.10 };
    const m_json_zero = opt.selectMoeOptStopLookahead(&p_json_val, 8, 13.8, 2.4, 0.0, 1, 1.0, true, 0.0, &surv_json_zero);
    try t.expect(m_json_zero >= 7);
    try t.expect(surv_json_zero[0] > 0.4 and surv_json_zero[0] < 1.0);
    try t.expect(surv_json_zero[2] > 0.0 and surv_json_zero[2] < surv_json_zero[0]);
}

test "V25 P1b Iter-2: graftLinearDraftChain receives tail_after_pending cleanly and boosts/splices structural keys without shrinking depth" {
    const t = std.testing;
    const Ctx = struct {
        fn query(_: @This(), tail_after_pending: []const u32, out: *[16]u32) []const u32 {
            if (tail_after_pending.len == 1 and tail_after_pending[0] == 16) {
                out[0] = 1288; // `,"`
                out[1] = 15992; // `cpu`
                out[2] = 763; // `":`
                return out[0..3];
            }
            return &.{};
        }
    };
    var toks = [_]u32{ 16, 1288, 9999, 7777, 8888, 0, 0, 0 };
    var conf = [_]f32{ 0.30, 0.80, 0.42, 0.90, 0.88, 0.0, 0.0, 0.0 };
    const res = opt.graftLinearDraftChain(&toks, &conf, 5, 8, Ctx{}, Ctx.query);
    // Boosted pos 1 (1288 -> 0.96), spliced pos 2 (15992 -> 0.94), did NOT override high-conf pos 3 (0.90) or shrink depth=5!
    try t.expectEqual(@as(usize, 5), res.depth);
    try t.expectEqual(@as(usize, 1), res.boosted);
    try t.expectEqual(@as(usize, 1), res.spliced);
    try t.expectEqual(@as(u32, 15992), toks[2]);
    try t.expectEqual(@as(u32, 7777), toks[3]);
    try t.expect(conf[1] >= 0.95 and conf[2] >= 0.93);
}

test "V25 P2b+P2c Iter-2: EV-gated JSON value tree stays tight at hex (L_schema=0), branches+grafts at value digits (M<=12), unlocks M<=16 only when E[TPR]>=5.5" {
    const t = std.testing;
    try t.expect(!opt.treeOptStopEnabledFor(null));
    try t.expect(!opt.jsonValueTreeEnabledFor(null));
    try t.expectEqual(@as(f64, 0.40), opt.treeMinEvFor(null));

    // 1. Deterministic JSON keys (`p1 >= 0.70`): emits pure linear chain (`!isTreeBranching`) -> routes to fast linear verify!
    var det_ids: [8][16]u32 = undefined;
    var det_probs: [8][16]f32 = undefined;
    for (0..8) |s| {
        det_ids[s] = @splat(0);
        det_probs[s] = @splat(0.0);
        det_ids[s][0] = @intCast(500 + s);
        det_probs[s][0] = 0.96;
        det_ids[s][1] = @intCast(900 + s);
        det_probs[s][1] = 0.02;
    }
    const tr_det = opt.buildAdaptiveTree(
        MiniTree16,
        42,
        &det_ids,
        &det_probs,
        8,
        &.{},
        .{ .json_value_tree = true, .in_json_mode = true },
        {},
        noLeafGraft,
    );
    try t.expect(tr_det.validate());
    try t.expect(!opt.isTreeBranching(&tr_det));

    // 2. Random hex (`job-7f3a91c2`, `L_schema == 0`, low flat probs 0.16/0.14/0.12/0.10):
    //    MUST NOT fan out 12-16 dead hex nodes! Stays at M=2 (`!isTreeBranching`) -> fast linear verify!
    var hex_ids: [8][16]u32 = undefined;
    var hex_probs: [8][16]f32 = undefined;
    for (0..8) |s| {
        hex_ids[s] = @splat(0);
        hex_probs[s] = @splat(0.0);
        hex_ids[s][0] = @intCast(100 + s * 10);
        hex_probs[s][0] = 0.16;
        hex_ids[s][1] = @intCast(101 + s * 10);
        hex_probs[s][1] = 0.14;
        hex_ids[s][2] = @intCast(102 + s * 10);
        hex_probs[s][2] = 0.12;
        hex_ids[s][3] = @intCast(103 + s * 10);
        hex_probs[s][3] = 0.10;
    }
    const tr_hex = opt.buildAdaptiveTree(
        MiniTree16,
        55,
        &hex_ids,
        &hex_probs,
        8,
        &.{},
        .{ .json_value_tree = true, .in_json_mode = true },
        {},
        noLeafGraft,
    );
    try t.expect(tr_hex.validate());
    try t.expect(tr_hex.nodes <= 3);
    try t.expect(!opt.isTreeBranching(&tr_hex));

    // 3. Multi-digit 1st digit (`L_schema == 0`, top-2 strong `0.38` + `0.29 >= 0.25`):
    //    Takes at most `top-2` (M=3), does NOT fan out ranks 3..5!
    hex_probs[0][0] = 0.38;
    hex_probs[0][1] = 0.29;
    hex_probs[0][2] = 0.18;
    hex_probs[0][3] = 0.10;
    const tr_d1 = opt.buildAdaptiveTree(
        MiniTree16,
        55,
        &hex_ids,
        &hex_probs,
        4,
        &.{},
        .{ .json_value_tree = true, .in_json_mode = true },
        {},
        noLeafGraft,
    );
    try t.expect(tr_d1.validate());
    try t.expectEqual(@as(u8, 3), tr_d1.nodes);
    try t.expect(opt.isTreeBranching(&tr_d1));

    // 4. Value-closing digit (`"gpu":7` -> {1, 2, 0, 3} with probs 0.28, 0.22, 0.18, 0.14):
    //    `L_schema = 3` (`,"cpu":`). Branches top-3 digits + grafts `,"cpu":` onto EACH, stays `M <= 12` (since E[TPR] < 5.5)!
    const DigitLeafCtx = struct {
        fn query(_: @This(), tail_after_pending: []const u32, out: *[16]u32) []const u32 {
            if (tail_after_pending.len == 1) {
                out[0] = 1288; // `,"`
                out[1] = 15992; // `cpu`
                out[2] = 763; // `":`
                return out[0..3];
            }
            return &.{};
        }
    };
    var val_ids: [4][16]u32 = undefined;
    var val_probs: [4][16]f32 = undefined;
    for (0..4) |s| {
        val_ids[s] = @splat(0);
        val_probs[s] = @splat(0.0);
    }
    val_ids[0][0] = 16;
    val_probs[0][0] = 0.28;
    val_ids[0][1] = 17;
    val_probs[0][1] = 0.22;
    val_ids[0][2] = 15;
    val_probs[0][2] = 0.18;
    val_ids[0][3] = 18;
    val_probs[0][3] = 0.14;

    const tr_val = opt.buildAdaptiveTree(
        MiniTree16,
        22,
        &val_ids,
        &val_probs,
        4,
        &.{},
        .{ .json_value_tree = true, .in_json_mode = true, .max_m = 16, .soft_max_m = 12, .min_ev = 0.40 },
        DigitLeafCtx{},
        DigitLeafCtx.query,
    );
    try t.expect(tr_val.validate());
    try t.expect(opt.isTreeBranching(&tr_val));
    try t.expect(tr_val.nodes <= 12); // tight cap when E[TPR] < 5.5!

    var digits_with_schema: usize = 0;
    var exp_tpr: f64 = 1.0;
    for (1..tr_val.nodes) |ni| {
        exp_tpr += tr_val.probs[ni];
        if (tr_val.parents[ni] == 0) {
            for (ni + 1..tr_val.nodes) |ci| {
                if (tr_val.parents[ci] == @as(i8, @intCast(ni)) and tr_val.tokens[ci] == 1288) {
                    digits_with_schema += 1;
                    break;
                }
            }
        }
    }
    try t.expect(digits_with_schema >= 3);
    try t.expect(exp_tpr > 3.2);

    // 5. High-E[TPR] case (4 deterministic prefix tokens + enum value branch with `L_schema = 3`):
    //    `E[TPR] >= 5.5` unlocks `M <= 16`!
    const PrefixLeafCtx = struct {
        fn query(_: @This(), tail_after_pending: []const u32, out: *[16]u32) []const u32 {
            if (tail_after_pending.len == 5) {
                out[0] = 2001;
                out[1] = 2002;
                out[2] = 2003;
                return out[0..3];
            }
            return &.{};
        }
    };
    var hi_ids: [8][16]u32 = undefined;
    var hi_probs: [8][16]f32 = undefined;
    for (0..8) |s| {
        hi_ids[s] = @splat(0);
        hi_probs[s] = @splat(0.0);
    }
    for (0..4) |s| {
        hi_ids[s][0] = @intCast(300 + s);
        hi_probs[s][0] = 0.98;
    }
    hi_ids[4][0] = 401;
    hi_probs[4][0] = 0.35;
    hi_ids[4][1] = 402;
    hi_probs[4][1] = 0.30;
    hi_ids[4][2] = 403;
    hi_probs[4][2] = 0.20;
    const tr_hi = opt.buildAdaptiveTree(
        MiniTree16,
        10,
        &hi_ids,
        &hi_probs,
        8,
        &.{},
        .{ .json_value_tree = true, .in_json_mode = true, .max_m = 16, .soft_max_m = 12, .expand_tpr_thresh = 5.5, .min_ev = 0.40 },
        PrefixLeafCtx{},
        PrefixLeafCtx.query,
    );
    try t.expect(tr_hi.validate());
    try t.expect(opt.isTreeBranching(&tr_hi));
    try t.expect(tr_hi.nodes > 12 and tr_hi.nodes <= 16);
}
