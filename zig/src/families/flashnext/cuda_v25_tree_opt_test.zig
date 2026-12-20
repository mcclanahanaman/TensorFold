//! Host unit tests for V25 Track B P0/P1b/P2 (`cuda_v25_tree_opt.zig`).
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

    fn isChain(t: *const MiniTree16) bool {
        for (1..t.nodes) |ni| {
            if (t.parents[ni] != @as(i8, @intCast(ni - 1))) return false;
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

    // Config `v20_domain` wins over dir basename; basename fallback works cleanly.
    try t.expectEqual(opt.PoolDomain.think, opt.detectPrimaryDomain(.think, "/models/aldrise_q4_dspark24_v20_deep_98k_q3"));
    try t.expectEqual(opt.PoolDomain.think, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_think_98k_q3"));
    try t.expectEqual(opt.PoolDomain.webpy, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_webpy_98k_q3"));
    try t.expectEqual(opt.PoolDomain.go, opt.detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_go_98k_q3"));
    try t.expectEqual(opt.PoolDomain.deep, opt.detectPrimaryDomain(null, "/models/dspark16_v3_q3"));

    // Passing `--drafter think_98k_q3` MUST plan {deep, webpy, go} as the 3 extras (fixes BUG B1!).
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
    try t.expectEqual(opt.PoolDomain.think, sm.domainOfSlot(0));
    try t.expectEqual(opt.PoolDomain.deep, sm.domainOfSlot(1));

    // JSON prompt routing: JSON tokens (`4566`=" JSON", `16838`="schema", `4754`="{\"") route to `.deep`, not `.webpy`!
    const cpp = [_]u32{ 965, 1032 };
    const py = [_]u32{ 4265, 5568 };
    const web = [_]u32{ 2164, 2857, 4566, 5202, 7141, 7488 }; // includes the 4 JSON-word overlaps
    const prose = [_]u32{ 2494, 3255 };
    try t.expectEqual(opt.PoolDomain.deep, opt.classifyPromptIdsV25(&.{ 4566, 16838, 4754, 3147 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.deep, opt.classifyPromptIdsV25(&.{ 2164, 5202 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.webpy, opt.classifyPromptIdsV25(&.{ 4265, 5568, 2164 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.webpy, opt.classifyPromptIdsV25(&.{ 7141, 7488 }, &cpp, &py, &web, &prose));
    try t.expectEqual(opt.PoolDomain.think, opt.classifyPromptIdsV25(&.{ 2494, 3255 }, &cpp, &py, &web, &prose));
}

test "V25 P2a: Lookahead MOE_OPT_STOP bridges single value token into deterministic key run while keeping prose short" {
    const t = std.testing;
    try t.expect(!opt.optStopLookaheadEnabledFor(null));
    try t.expect(opt.optStopLookaheadEnabledFor("1"));

    // Pattern: 1 uncertain digit (0.35), then 5 deterministic schema tokens (0.97..0.99), then uncertain value (0.20)
    const p_json = [_]f32{ 0.35, 0.97, 0.99, 0.99, 0.98, 0.97, 0.20, 0.18 };
    var surv: [8]f64 = undefined;
    const m_la = opt.selectMoeOptStopLookahead(&p_json, 8, 13.8, 2.4, 0.0, 1, 1.0, true, 0.50, &surv);
    // Must bridge past p_0=0.35 to capture all 5 deterministic schema tokens (M >= 7), then stop before trailing 0.20!
    try t.expect(m_la >= 7);
    try t.expect(m_la <= 8);

    // High-entropy prose (no recovery run >= 0.85): must stay short (M <= 4) under tau=1.0
    const p_prose = [_]f32{ 0.35, 0.32, 0.28, 0.25, 0.22, 0.20, 0.18, 0.15 };
    const m_prose = opt.selectMoeOptStopLookahead(&p_prose, 8, 13.8, 2.4, 0.0, 1, 1.0, false, 0.50, &surv);
    try t.expect(m_prose >= 2 and m_prose <= 4);
}

test "V25 P1b: graftLinearDraftChain boosts matching schema keys and splices missing/divergent JSON tails" {
    const t = std.testing;
    const Ctx = struct {
        fn query(_: @This(), path: []const u32, out: *[16]u32) []const u32 {
            // Right after digit `1` (token 16), deterministic JSON schema continuation is `,"cpu":` = [1288, 15992, 763]
            if (path.len >= 2 and path[path.len - 1] == 16) {
                out[0] = 1288;
                out[1] = 15992;
                out[2] = 763;
                return out[0..3];
            }
            return &.{};
        }
    };
    var toks = [_]u32{ 16, 1288, 9999, 0, 0, 0, 0, 0 };
    var conf = [_]f32{ 0.30, 0.80, 0.42, 0.0, 0.0, 0.0, 0.0, 0.0 };
    const res = opt.graftLinearDraftChain(22, &toks, &conf, 3, 8, Ctx{}, Ctx.query);
    try t.expectEqual(@as(usize, 4), res.depth);
    try t.expectEqualSlices(u32, &.{ 16, 1288, 15992, 763 }, toks[0..res.depth]);
    try t.expect(conf[1] >= 0.93 and conf[2] >= 0.93 and conf[3] >= 0.93);
}

test "V25 P2b+P2c: Adaptive tree stays lean linear on deterministic keys and branches + grafts schema onto value siblings" {
    const t = std.testing;
    try t.expect(!opt.treeOptStopEnabledFor(null));
    try t.expect(opt.treeOptStopEnabledFor("1"));
    try t.expect(!opt.jsonValueTreeEnabledFor(null));
    try t.expect(opt.jsonValueTreeEnabledFor("1"));

    // 1. Deterministic JSON key run (p_top1=0.97, p_top2=0.01): TREE_OPT_STOP emits a lean linear chain (no wasted 16-node siblings!)
    var det_ids: [8][16]u32 = undefined;
    var det_probs: [8][16]f32 = undefined;
    for (0..8) |s| {
        det_ids[s] = @splat(0);
        det_probs[s] = @splat(0.0);
        det_ids[s][0] = @intCast(500 + s);
        det_probs[s][0] = if (s < 5) 0.97 else 0.12;
        det_ids[s][1] = @intCast(900 + s);
        det_probs[s][1] = 0.01;
    }
    const tr_det = opt.buildAdaptiveTree(
        MiniTree16,
        42,
        &det_ids,
        &det_probs,
        8,
        &.{},
        .{ .opt_stop = true, .json_value_tree = true, .in_json_mode = true, .max_m = 16, .tau = 0.75 },
        {},
        noLeafGraft,
    );
    try t.expect(tr_det.validate());
    try t.expect(tr_det.isChain()); // pure linear chain -> routes to fast linear verify!
    try t.expect(tr_det.nodes >= 6 and tr_det.nodes <= 8);

    // 2. High-entropy value digit slot (`gpu":7` -> 2nd digit top-4 {1, 2, 0, 3} with probs 0.28, 0.22, 0.18, 0.14):
    //    Each digit leaf receives `,"cpu":` = [1288, 15992, 763] grafted onto it!
    const SchemaLeafCtx = struct {
        fn query(_: @This(), path: []const u32, out: *[16]u32) []const u32 {
            // Anchor is `7` (22); any 2nd digit {16, 17, 15, 18} closes the 2-digit number and unlocks `,"cpu":`
            if (path.len == 2 and path[0] == 22) {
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
    val_ids[0][0] = 16; // '1'
    val_probs[0][0] = 0.28;
    val_ids[0][1] = 17; // '2'
    val_probs[0][1] = 0.22;
    val_ids[0][2] = 15; // '0'
    val_probs[0][2] = 0.18;
    val_ids[0][3] = 18; // '3'
    val_probs[0][3] = 0.14;
    val_ids[1][0] = 1288;
    val_probs[1][0] = 0.96;
    val_ids[2][0] = 15992;
    val_probs[2][0] = 0.99;
    val_ids[3][0] = 763;
    val_probs[3][0] = 0.99;

    const tr_val = opt.buildAdaptiveTree(
        MiniTree16,
        22,
        &val_ids,
        &val_probs,
        4,
        &.{},
        .{ .opt_stop = true, .json_value_tree = true, .in_json_mode = true, .max_m = 16, .tau = 0.75 },
        SchemaLeafCtx{},
        SchemaLeafCtx.query,
    );
    try t.expect(tr_val.validate());
    try t.expect(!tr_val.isChain());

    // Count how many distinct depth-1 value digits have `,"` (1288) grafted as their child!
    var digits_with_schema_graft: usize = 0;
    var exp_tpr: f64 = 1.0;
    for (1..tr_val.nodes) |ni| {
        exp_tpr += tr_val.probs[ni];
        if (tr_val.parents[ni] == 0) {
            for (ni + 1..tr_val.nodes) |ci| {
                if (tr_val.parents[ci] == @as(i8, @intCast(ni)) and tr_val.tokens[ci] == 1288) {
                    digits_with_schema_graft += 1;
                    break;
                }
            }
        }
    }
    // Must branch >= 3 digit siblings AND graft `,"cpu":` onto each one, pushing E[TPR] well past linear (~2.1 -> >3.4)!
    try t.expect(digits_with_schema_graft >= 3);
    try t.expect(exp_tpr > 3.2);
}
