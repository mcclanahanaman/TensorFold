//! V25 Track B Certified Winner (`TF_THOR_V25_POOL_FIX=1`):
//! 4-Specialist DSpark-24 Pool Loader Fix & JSON-Aware Prompt Domain Routing.
//!
//! Fixes BUG B1: `extra_domains = {.think, .webpy, .go}` previously assumed `--drafter` was
//! `deep`, loading only +2 specialists and aliasing `.deep` onto `.think` when launched with
//! `--drafter think_98k_q3`. Also removes the 4 JSON-keyword overlaps from `k_web_ids` so JSON
//! schema prompts route reliably to `.deep`.
//! Strictly opt-in behind default-OFF `TF_THOR_V25_POOL_FIX` (zero behavior delta when unset).
const std = @import("std");

pub const v25_pool_fix_env = "TF_THOR_V25_POOL_FIX";

pub fn parseBool(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn poolFixEnabledFor(raw: ?[]const u8) bool {
    return parseBool(raw);
}

pub fn poolFixEnabled() bool {
    return poolFixEnabledFor(if (std.c.getenv(v25_pool_fix_env)) |v| std.mem.span(v) else null);
}

pub const PoolDomain = enum(u8) {
    deep = 0, // C++ / systems / general code / JSON default
    think = 1, // Prose / general reasoning / <think>
    webpy = 2, // Python / TS / JS / Web
    go = 3, // Go systems

    pub fn dirName(d: PoolDomain) []const u8 {
        return switch (d) {
            .deep => "aldrise_q4_dspark24_v20_deep_98k_q3",
            .think => "aldrise_q4_dspark24_v20_think_98k_q3",
            .webpy => "aldrise_q4_dspark24_v20_webpy_98k_q3",
            .go => "aldrise_q4_dspark24_v20_go_98k_q3",
        };
    }

    pub fn parseForce(raw: ?[]const u8) ?PoolDomain {
        const s = raw orelse return null;
        const t = std.mem.trim(u8, s, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(t, "deep") or std.ascii.eqlIgnoreCase(t, "cpp")) return .deep;
        if (std.ascii.eqlIgnoreCase(t, "think") or std.ascii.eqlIgnoreCase(t, "prose")) return .think;
        if (std.ascii.eqlIgnoreCase(t, "webpy") or std.ascii.eqlIgnoreCase(t, "py") or std.ascii.eqlIgnoreCase(t, "web")) return .webpy;
        if (std.ascii.eqlIgnoreCase(t, "go")) return .go;
        return null;
    }
};

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > hay.len) return false;
    for (0..hay.len - needle.len + 1) |i| {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Detect which specialist domain a checkpoint directory holds via `config.json` `v20_domain`
/// (falling back to directory basename when `v20_domain` is absent).
pub fn detectPrimaryDomain(cfg_domain: ?PoolDomain, dir: []const u8) PoolDomain {
    if (cfg_domain) |d| return d;
    const base = std.fs.path.basename(std.mem.trimEnd(u8, dir, "/\\"));
    if (containsIgnoreCase(base, "think")) return .think;
    if (containsIgnoreCase(base, "webpy")) return .webpy;
    if (containsIgnoreCase(base, "_go_") or std.ascii.endsWithIgnoreCase(base, "_go")) return .go;
    return .deep;
}

pub const PoolPlan = struct { primary: PoolDomain, extras: [3]PoolDomain };

/// Return the exact other 3 specialist domains so all 4 specialists always load regardless of `--drafter`.
pub fn planExtraDomains(primary: PoolDomain) PoolPlan {
    const all = [_]PoolDomain{ .deep, .think, .webpy, .go };
    var extras: [3]PoolDomain = undefined;
    var j: usize = 0;
    for (all) |dom| {
        if (dom == primary) continue;
        extras[j] = dom;
        j += 1;
    }
    return .{ .primary = primary, .extras = extras };
}

pub const SlotMap = struct {
    domain_to_slot: [4]u8 = .{ 0, 0, 0, 0 },
    slot_to_domain: [4]PoolDomain = .{ .deep, .think, .webpy, .go },

    pub fn initLegacy() SlotMap {
        return .{ .domain_to_slot = .{ 0, 1, 2, 3 }, .slot_to_domain = .{ .deep, .think, .webpy, .go } };
    }
    pub fn initPrimary(primary: PoolDomain) SlotMap {
        return .{ .domain_to_slot = .{ 0, 0, 0, 0 }, .slot_to_domain = .{ primary, primary, primary, primary } };
    }
    pub fn registerExtra(m: *SlotMap, extra_idx: usize, dom: PoolDomain) void {
        const slot: u8 = @intCast(extra_idx + 1);
        m.domain_to_slot[@intFromEnum(dom)] = slot;
        m.slot_to_domain[slot] = dom;
    }
    pub fn slotFor(m: *const SlotMap, dom: PoolDomain, extra_loaded: [3]bool) u8 {
        const slot = m.domain_to_slot[@intFromEnum(dom)];
        return if (slot >= 1 and slot <= 3 and extra_loaded[slot - 1]) slot else 0;
    }
    pub fn domainOfSlot(m: *const SlotMap, slot: u8) PoolDomain {
        return if (slot < 4) m.slot_to_domain[slot] else m.slot_to_domain[0];
    }
};

// Verified Qwen4 JSON keyword & structural token IDs (sorted).
const k_json_ids = [_]u32{
    763,   1288,  2129,  2164,  2857,  3147,  4566,  4754,  4853,  5202,  8050,
    8368,  10485, 12179, 13587, 16838, 21624, 24634, 35607, 49471, 64331,
};
// JSON words previously placed in `k_web_ids` (mis-routing JSON prompts to `.webpy`).
const k_json_web_overlap_ids = [_]u32{ 2164, 2857, 4566, 5202 };

fn hasSortedId(ids: []const u32, id: u32) bool {
    var lo: usize = 0;
    var hi: usize = ids.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (ids[mid] == id) return true;
        if (ids[mid] < id) lo = mid + 1 else hi = mid;
    }
    return false;
}

/// V25 P0 prompt domain classifier: routes JSON / schema prompts reliably to `.deep`
/// while preserving C++ / Python / Web / Prose specialist routing.
pub fn classifyPromptIdsV25(ids: []const u32, cpp_ids: []const u32, py_ids: []const u32, web_ids: []const u32, prose_ids: []const u32) PoolDomain {
    var sc = [_]u32{ 0, 0, 0, 0 }; // cpp, py, non-json web, prose
    var json_sc: u32 = 0;
    for (ids[0..@min(ids.len, @as(usize, 4096))]) |id| {
        if (hasSortedId(cpp_ids, id)) sc[0] += 1;
        if (hasSortedId(py_ids, id)) sc[1] += 1;
        if (hasSortedId(web_ids, id) and !hasSortedId(&k_json_web_overlap_ids, id)) sc[2] += 1;
        if (hasSortedId(prose_ids, id)) sc[3] += 1;
        if (hasSortedId(&k_json_ids, id)) json_sc += 1;
    }
    const webpy_sc = sc[1] + sc[2];
    if (json_sc >= 2 and json_sc >= webpy_sc) return .deep;
    if (json_sc >= 1 and webpy_sc == 0 and sc[3] <= json_sc) return .deep;
    if (sc[0] == 0 and webpy_sc == 0) return .think;
    if (sc[3] >= sc[0] and sc[3] >= webpy_sc) return .think;
    if (webpy_sc > sc[0]) return .webpy;
    return .deep;
}

test "V25 P0: 4-specialist pool loader detects domain, plans all 3 siblings, and routes JSON to .deep" {
    const t = std.testing;
    try t.expect(!poolFixEnabledFor(null));
    try t.expect(!poolFixEnabledFor("0"));
    try t.expect(poolFixEnabledFor("1"));
    try t.expect(poolFixEnabledFor("true"));

    // Config `v20_domain` wins over dir basename; basename fallback handles all 4 specialists.
    try t.expectEqual(PoolDomain.think, detectPrimaryDomain(.think, "/models/aldrise_q4_dspark24_v20_deep_98k_q3"));
    try t.expectEqual(PoolDomain.think, detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_think_98k_q3"));
    try t.expectEqual(PoolDomain.webpy, detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_webpy_98k_q3"));
    try t.expectEqual(PoolDomain.go, detectPrimaryDomain(null, "/models/aldrise_q4_dspark24_v20_go_98k_q3"));
    try t.expectEqual(PoolDomain.deep, detectPrimaryDomain(null, "/models/dspark16_v3_q3"));

    // Launching with `--drafter think_98k_q3` loads {deep, webpy, go} as extras and maps slots cleanly.
    const plan_think = planExtraDomains(.think);
    try t.expectEqual(PoolDomain.think, plan_think.primary);
    try t.expectEqualSlices(PoolDomain, &.{ .deep, .webpy, .go }, &plan_think.extras);

    var sm = SlotMap.initPrimary(.think);
    for (plan_think.extras, 0..) |dom, idx| sm.registerExtra(idx, dom);
    const all_loaded = [3]bool{ true, true, true };
    try t.expectEqual(@as(u8, 0), sm.slotFor(.think, all_loaded));
    try t.expectEqual(@as(u8, 1), sm.slotFor(.deep, all_loaded));
    try t.expectEqual(@as(u8, 2), sm.slotFor(.webpy, all_loaded));
    try t.expectEqual(@as(u8, 3), sm.slotFor(.go, all_loaded));
    try t.expectEqual(PoolDomain.think, sm.domainOfSlot(0));
    try t.expectEqual(PoolDomain.deep, sm.domainOfSlot(1));

    // JSON prompt routing fixes k_web_ids overlap (`2164, 2857, 4566, 5202`) -> `.deep`, preserving webpy/think.
    const cpp = [_]u32{ 965, 1032 };
    const py = [_]u32{ 4265, 5568 };
    const web = [_]u32{ 2164, 2857, 4566, 5202, 7141, 7488 };
    const prose = [_]u32{ 2494, 3255 };
    try t.expectEqual(PoolDomain.deep, classifyPromptIdsV25(&.{ 4566, 16838, 4754, 3147 }, &cpp, &py, &web, &prose));
    try t.expectEqual(PoolDomain.deep, classifyPromptIdsV25(&.{ 2164, 5202 }, &cpp, &py, &web, &prose));
    try t.expectEqual(PoolDomain.webpy, classifyPromptIdsV25(&.{ 4265, 5568, 2164 }, &cpp, &py, &web, &prose));
    try t.expectEqual(PoolDomain.webpy, classifyPromptIdsV25(&.{ 7141, 7488 }, &cpp, &py, &web, &prose));
    try t.expectEqual(PoolDomain.think, classifyPromptIdsV25(&.{ 2494, 3255 }, &cpp, &py, &web, &prose));
}
