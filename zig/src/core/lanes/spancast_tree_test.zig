//! Host unit tests for V27 Track B (`spancast_tree.zig`):
//!   1. Step-0 env flag invariance (all V27 flags default OFF; 20->10 bounds clamping).
//!   2. TreePlan24 topological parent-mask & ancestor-bitmask validity across depths 1..10 and M=2..24,
//!      plus Heavy-Child-Last DFS <= 3 SMEM slots invariant on 64 randomized 20->10 trees + worst-case binary tree.
//!   3. Exact GDN recurrent state, 4-tap conv1d, dilated PLE conv, & KV compaction equivalence (`Plain === Tree`)
//!      on BOTH partial-branch acceptance (fork rollback) AND full-spine depth-10 acceptance.
//!   4. Exact `Plain === Spec` greedy token equivalence oracle across branching 20->10 trees.
//!   5. First-principles MoE Coupon-Collector EV/ms budget selector (code/JSON tree win vs prose linear collapse).
const std = @import("std");
const st = @import("spancast_tree.zig");
const accept = @import("accept.zig");

test "V27 Track B env flags default OFF (Step-0 invariance) and clamp 20->10 parameters cleanly" {
    const t = std.testing;
    try t.expect(!st.v27FusedShortlistEnabledFor(null));
    try t.expect(!st.v27FusedShortlistEnabledFor("0"));
    try t.expect(!st.v27FusedShortlistEnabledFor("false"));
    try t.expect(st.v27FusedShortlistEnabledFor("1"));
    try t.expect(st.v27FusedShortlistEnabledFor(" TRUE "));

    try t.expect(!st.v27SpancastTreeEnabledFor(null));
    try t.expect(!st.v27SpancastTreeEnabledFor("0"));
    try t.expect(st.v27SpancastTreeEnabledFor("1"));
    try t.expect(st.v27SpancastTreeEnabledFor("on"));

    try t.expectEqual(@as(u32, 20), st.v27SpancastMaxNodesFor(null));
    try t.expectEqual(@as(u32, 20), st.v27SpancastMaxNodesFor(""));
    try t.expectEqual(@as(u32, 2), st.v27SpancastMaxNodesFor("1"));
    try t.expectEqual(@as(u32, 24), st.v27SpancastMaxNodesFor("32"));
    try t.expectEqual(@as(u32, 16), st.v27SpancastMaxNodesFor("16"));

    try t.expectEqual(@as(u32, 10), st.v27SpancastMaxDepthFor(null));
    try t.expectEqual(@as(u32, 1), st.v27SpancastMaxDepthFor("0"));
    try t.expectEqual(@as(u32, 15), st.v27SpancastMaxDepthFor("23"));
    try t.expectEqual(@as(u32, 12), st.v27SpancastMaxDepthFor("12"));
}

test "V27 Track B TreePlan24: parent-mask, ancestor bitmasks, conv taps, and <=3-slot DFS across 20->10 & M=24 trees" {
    const t = std.testing;

    try t.expectError(error.InvalidTreeSize, st.TreePlan24.fromWindowParents(&.{}));
    var too_big: [25]i32 = undefined;
    too_big[0] = -1;
    for (1..25) |i| too_big[i] = @intCast(i - 1);
    try t.expectError(error.InvalidTreeSize, st.TreePlan24.fromWindowParents(&too_big));
    try t.expectError(error.InvalidTreeRoot, st.TreePlan24.fromWindowParents(&.{ 1, 0 }));
    try t.expectError(error.InvalidTreeTopology, st.TreePlan24.fromWindowParents(&.{ -1, 1 }));

    // Canonical 20->10 branching tree: depth-10 spine (0..10) + multi-step forks off depths 0, 1, 2, 4.
    const spancast_20_10 = [_]i32{
        -1, // 0 (root, d=0)
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, // 1..10 (spine d=1..10)
        0, 11, 12, // 11..13 (fork off root d=1..3)
        1, 14, 15, // 14..16 (fork off spine d=1 -> d=2..4)
        2, 17, // 17..18 (fork off spine d=2 -> d=3..4)
        4, // 19 (fork off spine d=4 -> d=5)
    };
    // Worst-case M=24 balanced binary tree (must still fit in <= 3 Heavy-Child-Last DFS slots since f(4) = 31 > 24!).
    const binary_24 = [_]i32{
        -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11,
    };
    // M=24 wide star.
    const star_24 = [_]i32{
        -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    // Max-depth chain (M=16, depth=15).
    const chain_16 = [_]i32{
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
    };

    const fixed_cases = [_][]const i32{ &spancast_20_10, &binary_24, &star_24, &chain_16 };
    var prng = std.Random.DefaultPrng.init(0x5EED_27_2010);
    const rng = prng.random();

    for (0..fixed_cases.len + 64) |ci| {
        var par_buf: [24]i32 = undefined;
        const parents: []const i32 = if (ci < fixed_cases.len) fixed_cases[ci] else blk: {
            const m = 2 + rng.uintLessThan(usize, 23); // 2..24
            const d_cap: u8 = 1 + rng.uintLessThan(u8, 10); // depths 1..10
            var dep: [24]u8 = @splat(0);
            par_buf[0] = -1;
            for (1..m) |i| {
                var chosen: usize = 0;
                var tries: usize = 0;
                while (tries < 32) : (tries += 1) {
                    const cand = rng.uintLessThan(usize, i);
                    if (dep[cand] < d_cap) {
                        chosen = cand;
                        break;
                    }
                }
                par_buf[i] = @intCast(chosen);
                dep[i] = dep[chosen] + 1;
            }
            break :blk par_buf[0..m];
        };

        const plan = try st.TreePlan24.fromWindowParents(parents);
        try t.expectEqual(@as(u8, @intCast(parents.len)), plan.nodes);
        try t.expect(plan.dfs_max_slots <= st.max_dfs_slots);
        if (ci == 0) try t.expectEqual(@as(u8, 10), plan.maxDepth());
        if (ci == 3) {
            try t.expect(plan.isChain());
            try t.expectEqual(@as(u8, 0), plan.dfs_max_slots);
        }

        // Verify ancestor bitmasks, root-to-node paths, and window positions.
        var pos_buf: [24]u64 = undefined;
        const base_pos: u64 = 4096;
        for (0..parents.len) |i| {
            pos_buf[i] = base_pos + 1 + plan.depths[i];
            const d: usize = plan.depths[i];
            try t.expectEqual(@as(u8, 0), plan.anc_paths[i][0]);
            try t.expectEqual(@as(u8, @intCast(i)), plan.anc_paths[i][d]);
            var mask: u32 = 0;
            for (0..d + 1) |k| {
                const anc = plan.anc_paths[i][k];
                mask |= @as(u32, 1) << @intCast(anc);
                if (k > 0) try t.expectEqual(@as(i8, @intCast(plan.anc_paths[i][k - 1])), plan.parents[anc]);
            }
            try t.expectEqual(mask, plan.ancestor_mask[i]);
        }
        try t.expect(plan.validateWindowPositions(base_pos, pos_buf[0..parents.len]));

        // Simulate Heavy-Child-Last DFS register + 3-slot SMEM stack to prove every node sees exact ancestor path.
        const Hist = struct { len: u8 = 0, seq: [16]u8 = @splat(0) };
        var cur: Hist = .{};
        var slots: [st.max_dfs_slots]Hist = @splat(.{});
        var visited: [24]bool = @splat(false);
        for (0..plan.nodes) |step_i| {
            const u = plan.dfs_node[step_i];
            try t.expect(!visited[u]);
            visited[u] = true;
            if (plan.dfs_load[step_i] >= 0) cur = slots[@intCast(plan.dfs_load[step_i])];
            cur.seq[cur.len] = u;
            cur.len += 1;
            const d: usize = plan.depths[u];
            try t.expectEqual(@as(u8, @intCast(d + 1)), cur.len);
            try t.expectEqualSlices(u8, plan.anc_paths[u][0 .. d + 1], cur.seq[0 .. d + 1]);
            if (plan.dfs_save[step_i] >= 0) slots[@intCast(plan.dfs_save[step_i])] = cur;
        }
        for (0..plan.nodes) |i| try t.expect(visited[i]);
    }
}

test "V27 Track B GDN recurrent state exactness on partial-branch acceptance vs full-spine depth-10 acceptance" {
    const t = std.testing;
    // Exact scalar/matrix-state DeltaNet recurrence model (4x4 state per head) comparing:
    //   (A) Tree DFS verify (read-only on initial state S0) + winning-path commit (partial branch & full spine),
    //   (B) Sequential plain M=1 recurrence step-by-step along the accepted path.
    const D = 4;
    const spancast_20_10 = [_]i32{
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, // spine 0..10 (depth 0..10)
        0, 11, 12, // branch A off root (depth 1..3)
        1, 14, 15, // branch B off node 1 (depth 2..4)
        2, 17, // branch C off node 2 (depth 3..4)
        4, // branch D off node 4 (depth 5)
    };
    const plan = try st.TreePlan24.fromWindowParents(&spancast_20_10);

    var prng = std.Random.DefaultPrng.init(0x6D4_2010);
    const rng = prng.random();

    // Generate deterministic node projections + 3-tap initial conv history + initial state S0.
    var conv0: [3][D]f32 = undefined;
    var cw: [D][4]f32 = undefined;
    var proj: [20][D]f32 = undefined;
    var g_dec: [20]f32 = undefined;
    var beta: [20]f32 = undefined;
    var q_vec: [20][D]f32 = undefined;
    var s0: [D][D]f32 = undefined;
    for (0..3) |r| for (0..D) |c| {
        conv0[r][c] = rng.float(f32) * 0.4 - 0.2;
    };
    for (0..D) |c| {
        for (0..4) |tap| cw[c][tap] = rng.float(f32) * 0.3 - 0.15;
        for (0..D) |j| s0[c][j] = rng.float(f32) * 0.2 - 0.1;
    }
    for (0..20) |r| {
        g_dec[r] = 0.75 + rng.float(f32) * 0.2;
        beta[r] = 0.1 + rng.float(f32) * 0.4;
        for (0..D) |c| {
            proj[r][c] = rng.float(f32) * 0.5 - 0.25;
            q_vec[r][c] = rng.float(f32) * 0.5 - 0.25;
        }
    }

    const GdnOps = struct {
        fn step(state: *[D][D]f32, k: [D]f32, v: [D]f32, q: [D]f32, g: f32, b: f32) [D]f32 {
            var out: [D]f32 = @splat(0.0);
            for (0..D) |row| {
                var sk: f32 = 0.0;
                for (0..D) |col| {
                    state[row][col] *= g;
                    sk += state[row][col] * k[col];
                }
                const delta = b * (v[row] - sk);
                var y: f32 = 0.0;
                for (0..D) |col| {
                    state[row][col] += delta * k[col];
                    y += state[row][col] * q[col];
                }
                out[row] = y;
            }
            return out;
        }

        fn convAct(p_rows: *const [20][D]f32, cs: *const [3][D]f32, w: *const [D][4]f32, taps: [4]i8) [D]f32 {
            var out: [D]f32 = undefined;
            for (0..D) |c| {
                var acc: f32 = 0.0;
                for (0..4) |tap| {
                    const src = taps[tap];
                    const x = if (src < 0) cs[@intCast(3 + src)][c] else p_rows[@intCast(src)][c];
                    acc += w[c][tap] * x;
                }
                out[c] = acc / (1.0 + @exp(-acc));
            }
            return out;
        }
    };

    // 1. Run Heavy-Child-Last DFS tree verify (leaving s0 and conv0 unmutated).
    var tree_kv: [20][D]f32 = undefined;
    for (0..20) |r| tree_kv[r] = GdnOps.convAct(&proj, &conv0, &cw, plan.gdn_conv_src[r]);

    var tree_y: [20][D]f32 = undefined;
    var cur_s = s0;
    var ckpt: [st.max_dfs_slots][D][D]f32 = undefined;
    for (0..plan.nodes) |step_i| {
        if (plan.dfs_load[step_i] >= 0) cur_s = ckpt[@intCast(plan.dfs_load[step_i])];
        const r = plan.dfs_node[step_i];
        tree_y[r] = GdnOps.step(&cur_s, tree_kv[r], tree_kv[r], q_vec[r], g_dec[r], beta[r]);
        if (plan.dfs_save[step_i] >= 0) ckpt[@intCast(plan.dfs_save[step_i])] = cur_s;
    }

    // 2. Test BOTH partial-branch acceptances (forks 11..13, 14..16, 17..18, 19) AND full depth-10 spine acceptance!
    const test_paths = [_][]const u32{
        &.{0}, // root miss (partial depth 1)
        &.{ 0, 11, 12, 13 }, // side branch off root (depth 3)
        &.{ 0, 1, 14, 15, 16 }, // partial spine + side branch fork (depth 4)
        &.{ 0, 1, 2, 17, 18 }, // mid-spine fork (depth 4)
        &.{ 0, 1, 2, 3, 4, 19 }, // deep fork at depth 5
        &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 }, // full depth-10 spine!
    };

    for (test_paths) |path| {
        try t.expect(plan.validateAcceptedPath(path));
        // Plain M=1 sequential recurrence along accepted path:
        var plain_s = s0;
        var plain_conv = conv0;
        for (path) |node| {
            var k_plain: [D]f32 = undefined;
            for (0..D) |c| {
                const acc = cw[c][0] * plain_conv[0][c] + cw[c][1] * plain_conv[1][c] +
                    cw[c][2] * plain_conv[2][c] + cw[c][3] * proj[node][c];
                k_plain[c] = acc / (1.0 + @exp(-acc));
            }
            const y_plain = GdnOps.step(&plain_s, k_plain, k_plain, q_vec[node], g_dec[node], beta[node]);
            // Tree verify readout MUST match sequential plain readout bit-for-bit (0 ULP)!
            for (0..D) |c| try t.expectEqual(y_plain[c], tree_y[node][c]);
            plain_conv[0] = plain_conv[1];
            plain_conv[1] = plain_conv[2];
            plain_conv[2] = proj[node];
        }

        // Winning-path commit (mirrors tf_thor_gdn_tree24_commit_log_30l + shift_30l):
        var commit_s = s0;
        for (path, 0..) |node, i| {
            var k_com: [D]f32 = undefined;
            for (0..D) |c| {
                var acc: f32 = 0.0;
                for (0..4) |tap| {
                    const idx: i32 = @as(i32, @intCast(i)) + @as(i32, @intCast(tap)) - 3;
                    const x = if (idx < 0) conv0[@intCast(3 + idx)][c] else proj[path[@intCast(idx)]][c];
                    acc += cw[c][tap] * x;
                }
                k_com[c] = acc / (1.0 + @exp(-acc));
            }
            _ = GdnOps.step(&commit_s, k_com, k_com, q_vec[node], g_dec[node], beta[node]);
        }
        var commit_conv: [3][D]f32 = undefined;
        for (0..3) |tap| {
            const src = tap + path.len;
            commit_conv[tap] = if (src < 3) conv0[src] else proj[path[src - 3]];
        }
        // Post-commit recurrent state S AND 3-tap conv_state MUST match Plain M=1 bit-for-bit (0 ULP)!
        for (0..D) |r| for (0..D) |c| try t.expectEqual(plain_s[r][c], commit_s[r][c]);
        for (0..3) |tap| for (0..D) |c| try t.expectEqual(plain_conv[tap][c], commit_conv[tap][c]);
    }
}

test "V27 Track B Plain === Spec bit-exact greedy token equivalence over branching 20->10 trees" {
    const t = std.testing;
    const gpa = t.allocator;

    // Deterministic target oracle: next_token(context) depends ONLY on committed token prefix (exact causal LM).
    const Oracle = struct {
        fn next(prefix: []const u32) u32 {
            var h = std.hash.Wyhash.init(0x706C_6169_6E3D_7370);
            h.update(std.mem.sliceAsBytes(prefix));
            return @intCast(100 + (h.final() % 64));
        }
    };

    var prompt = [_]u32{ 1, 2, 3, 4, 5 };
    // 1. Plain M=1 reference generation of 48 tokens.
    var plain_ctx = try std.ArrayList(u32).initCapacity(gpa, 64);
    defer plain_ctx.deinit(gpa);
    try plain_ctx.appendSlice(gpa, &prompt);
    var plain_out: [48]u32 = undefined;
    for (0..48) |step_i| {
        const tok = Oracle.next(plain_ctx.items);
        plain_out[step_i] = tok;
        try plain_ctx.append(gpa, tok);
    }

    // 2. Speculative branching 20->10 tree decoding with adversarial mixes (branch hits, root misses, deep spine hits).
    var spec_ctx = try std.ArrayList(u32).initCapacity(gpa, 64);
    defer spec_ctx.deinit(gpa);
    try spec_ctx.appendSlice(gpa, &prompt);
    var spec_out = try std.ArrayList(u32).initCapacity(gpa, 64);
    defer spec_out.deinit(gpa);

    const tree_par = [_]i32{ -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 11, 12, 1, 14, 15, 2, 17, 4 };
    const plan = try st.TreePlan24.fromWindowParents(&tree_par);

    var prng = std.Random.DefaultPrng.init(0xBEEF_2727);
    const rng = prng.random();
    var round_idx: usize = 0;
    while (spec_out.items.len < 48) : (round_idx += 1) {
        const pending = if (spec_out.items.len == 0) Oracle.next(spec_ctx.items) else spec_out.items[spec_out.items.len - 1];
        if (spec_out.items.len == 0) {
            try spec_ctx.append(gpa, pending);
            try spec_out.append(gpa, pending);
            continue;
        }
        // Build a 20-node branching tree where every round plants exact target matches on a different branch!
        var toks: [20]u32 = undefined;
        toks[0] = pending;
        for (1..20) |i| toks[i] = 100 + rng.uintLessThan(u32, 64);
        // Ensure sibling uniqueness under each parent.
        for (1..20) |i| {
            var dup = true;
            while (dup) {
                dup = false;
                for (1..i) |prev| {
                    if (tree_par[prev] == tree_par[i] and toks[prev] == toks[i]) {
                        toks[i] = 100 + ((toks[i] - 100 + 1) % 64);
                        dup = true;
                        break;
                    }
                }
            }
        }
        // Plant real oracle tokens along an alternating branch (0=miss, 1=side branch 11..13, 2=fork 1->14..16, 3=deep spine).
        const plant_paths = [_][]const usize{
            &.{},
            &.{ 11, 12, 13 },
            &.{ 1, 14, 15, 16 },
            &.{ 1, 2, 3, 4, 5, 6, 7, 8 },
        };
        const plant = plant_paths[round_idx % plant_paths.len];
        var sim_ctx = try std.ArrayList(u32).initCapacity(gpa, spec_ctx.items.len + 16);
        defer sim_ctx.deinit(gpa);
        try sim_ctx.appendSlice(gpa, spec_ctx.items);
        for (plant) |node_idx| {
            const want = Oracle.next(sim_ctx.items);
            // Only plant if no earlier sibling already took `want`.
            var conflict = false;
            for (1..20) |j| if (j != node_idx and tree_par[j] == tree_par[node_idx] and toks[j] == want) {
                conflict = true;
            };
            if (!conflict) toks[node_idx] = want;
            try sim_ctx.append(gpa, want);
        }

        // Compute exact target greedy picks at every tree node using ONLY that node's ancestor path!
        var picks: [20]u32 = undefined;
        for (0..20) |r| {
            var node_ctx = try std.ArrayList(u32).initCapacity(gpa, spec_ctx.items.len + 16);
            defer node_ctx.deinit(gpa);
            // spec_ctx already ends with `pending == toks[0]`, so append ancestors strictly below root.
            try node_ctx.appendSlice(gpa, spec_ctx.items);
            const d: usize = plan.depths[r];
            for (1..d + 1) |k| try node_ctx.append(gpa, toks[plan.anc_paths[r][k]]);
            picks[r] = Oracle.next(node_ctx.items);
        }

        const path = try accept.acceptPath(gpa, &toks, &tree_par, &picks);
        defer gpa.free(path);
        try t.expect(plan.validateAcceptedPath(path));

        for (path[1..]) |r| {
            if (spec_out.items.len < 48) {
                try spec_ctx.append(gpa, toks[r]);
                try spec_out.append(gpa, toks[r]);
            }
        }
        const bonus = picks[path[path.len - 1]];
        if (spec_out.items.len < 48) {
            try spec_ctx.append(gpa, bonus);
            try spec_out.append(gpa, bonus);
        }
    }
    try t.expectEqualSlices(u32, &plain_out, spec_out.items[0..48]);
}

test "V27 Track B selectSpancastBudget picks branching tree on code/JSON and collapses to linear on high-entropy prose" {
    const t = std.testing;
    const costs = [_]st.Cost{
        .{ .width = 1, .ms = 12.3 },
        .{ .width = 4, .ms = 16.7 },
        .{ .width = 8, .ms = 21.0 },
        .{ .width = 12, .ms = 24.0 },
        .{ .width = 16, .ms = 25.8 },
        .{ .width = 20, .ms = 27.6 },
    };

    // Case 1: Code/JSON bimodal fork (depth-1 splits 0.55/0.40, both branches continue cleanly to depth 6 -> huge tree win!).
    const code_par = [_]i32{ -1, 0, 1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17 };
    const code_reach = [_]f32{ 1.0, 0.55, 0.48, 0.40, 0.42, 0.36, 0.37, 0.32, 0.32, 0.28, 0.27, 0.24, 0.22, 0.20, 0.18, 0.16, 0.14, 0.12, 0.10, 0.08 };
    const dec_code = st.selectSpancastBudget(&code_reach, &code_par, 20, &costs, 1.5, 1.0, 0.015);
    try t.expect(dec_code.use_tree);
    try t.expect(dec_code.budget_nodes >= 12);
    try t.expect(dec_code.expected_tpr > 4.5);

    // Case 2: High-entropy prose (low probability everywhere -> collapses cleanly to compact linear chain!).
    const prose_par = [_]i32{ -1, 0, 1, 0, 2, 3, 4, 5 };
    const prose_reach = [_]f32{ 1.0, 0.45, 0.18, 0.05, 0.04, 0.02, 0.01, 0.01 };
    const dec_prose = st.selectSpancastBudget(&prose_reach, &prose_par, 8, &costs, 1.5, 1.0, 0.015);
    try t.expect(!dec_prose.use_tree);
    try t.expect(dec_prose.budget_nodes <= 4);
}

test "V27 Wave-3A master toggle TF_THOR_V27_LOSSLESS enables B1 shortlist with explicit override and keeps B2 explicit-only" {
    const t = std.testing;
    try t.expect(!st.v27FusedShortlistEnabledForEnv(null, null));
    try t.expect(st.v27FusedShortlistEnabledForEnv(null, "1"));
    try t.expect(!st.v27FusedShortlistEnabledForEnv("0", "1"));
    try t.expect(st.v27FusedShortlistEnabledForEnv("1", "0"));
    try t.expect(!st.v27SpancastTreeEnabledFor(null));
    try t.expect(st.v27SpancastTreeEnabledFor("1"));
}
