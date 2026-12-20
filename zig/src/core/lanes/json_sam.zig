//! V25 Track B (P1a/P1b — Iteration 2): Structural-Only JSON/KV-Aware Value-Slot Suffix Automaton.
//!
//! Solves BUG B2 (Slot-SAM v3 emits `k_cut` on every `"` character) while enforcing strict
//! structural-only schema emission (`queryStructuralOnly`): NEVER emits stale copied numbers,
//! booleans, or varying string values from prior objects, tracks BPE-merge-invariant `val_chars`
//! for fixed-width fields (`node-NN`, `job-XXXXXXXX`, 2-digit numbers), and refuses premature
//! value closure on variable-length fields.
//! Strictly proposal-only and strictly opt-in (default OFF -> +0.000000 parity & zero overhead).
const std = @import("std");
const Allocator = std.mem.Allocator;
const slot_sam = @import("slot_sam.zig");

pub const v25_json_sam_env = "TF_THOR_V25_JSON_SAM";
pub const v25_json_graft_env = "TF_THOR_V25_JSON_GRAFT";

pub const k_key: usize = 3;
pub const k_window: usize = 32;
pub const k_max_run: usize = slot_sam.k_max_run;

pub const k_cut: i32 = -1;
pub const k_val_str: i32 = -10;
pub const k_val_num: i32 = -11;
pub const k_val_bool: i32 = -12;
pub const k_val_str_end: i32 = -13;

pub fn enabledFor(raw: ?[]const u8) bool { return slot_sam.enabledFor(raw); }
pub fn enabled() bool { return enabledFor(if (std.c.getenv(v25_json_sam_env)) |v| std.mem.span(v) else null); }
pub fn graftEnabledFor(raw: ?[]const u8) bool { return slot_sam.enabledFor(raw); }
pub fn graftEnabled() bool { return graftEnabledFor(if (std.c.getenv(v25_json_graft_env)) |v| std.mem.span(v) else null); }

pub const Container = enum(u2) { obj = 0, arr = 1 };
pub const Phase = enum(u4) { outside, expect_key, in_key, after_key, expect_val, in_str_val, in_num_val, in_bool_val, after_val };

pub const Event = struct {
    code: i32 = k_cut,
    val_toks: u16 = 0,
    val_chars: u16 = 0,
    raw_start: u32 = 0,
};

pub const Hit = struct {
    length: usize = 0,
    run: usize = 0,
    pos: usize = 0,
    count: usize = 0,
    unique: bool = false,
    from_val_end: bool = false,

    pub fn passesGate(h: Hit, min_match: usize, min_run: usize) bool {
        if (h.run < min_run or h.length < min_match) return false;
        return h.unique or h.count >= 2 or h.length >= 6;
    }
};

inline fn isSpace(c: u8) bool { return c == ' ' or c == '\t' or c == '\n' or c == '\r'; }
inline fn isNumChar(c: u8) bool { return (c >= '0' and c <= '9') or c == '.' or c == '-' or c == '+' or c == 'e' or c == 'E'; }
inline fn isAsciiAlpha(c: u8) bool { return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z'); }

fn isPureNumToken(s: []const u8, allow_leading_space: bool) bool {
    var i: usize = 0;
    if (allow_leading_space) while (i < s.len and isSpace(s[i])) : (i += 1) {};
    if (i >= s.len) return false;
    if (allow_leading_space and !((s[i] >= '0' and s[i] <= '9') or s[i] == '-')) return false;
    for (s[i..]) |c| if (!isNumChar(c)) return false;
    return true;
}

fn isBoolNullToken(s: []const u8) bool {
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "false") or std.mem.eql(u8, t, "null");
}

fn isWhitespaceOnly(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| if (!isSpace(c)) return false;
    return true;
}

pub inline fn hash3(a: []const i32) u64 {
    var h: u64 = 14695981039346656037;
    inline for (0..k_key) |i| {
        h ^= @as(u64, @as(u32, @bitCast(a[i])));
        h *%= 1099511628211;
    }
    return h;
}

/// Compact JSON structural lexer keeping property keys & delimiters literal while collapsing
/// arbitrary string/numeric/boolean values into canonical value-slot events with byte lengths.
pub const JsonParser = struct {
    stack: [32]Container = @splat(.obj),
    depth: u8 = 0,
    phase: Phase = .outside,
    escaped: bool = false,
    val_emitted: bool = false,
    cur_val_toks: u16 = 0,
    cur_val_chars: u16 = 0,
    kv_pairs: u32 = 0,
    tail: [k_window]i32 = @splat(0),
    used: usize = 0,
    emitted: u64 = 0,

    pub fn isJsonActive(p: *const JsonParser) bool { return p.kv_pairs >= 2 and p.depth > 0; }
    pub fn inValue(p: *const JsonParser) bool { return p.val_emitted and (p.phase == .in_num_val or p.phase == .in_str_val or p.phase == .in_bool_val); }
    fn topContainer(p: *const JsonParser) ?Container { return if (p.depth > 0) p.stack[p.depth - 1] else null; }
    fn pushContainer(p: *JsonParser, c: Container) bool {
        if (p.depth >= p.stack.len) return false;
        p.stack[p.depth] = c;
        p.depth += 1;
        return true;
    }
    fn popContainer(p: *JsonParser) void {
        if (p.depth > 0) p.depth -= 1;
        p.phase = if (p.depth == 0) .outside else .after_val;
    }
    fn clearVal(p: *JsonParser) void { p.val_emitted = false; p.cur_val_toks = 0; p.cur_val_chars = 0; }
    fn resetToOutside(p: *JsonParser, emit_ctx: anytype, comptime emit_fn: anytype, raw_idx: u32) void {
        p.depth = 0;
        p.phase = .outside;
        p.escaped = false;
        p.clearVal();
        p.kv_pairs = 0;
        if (p.used > 0) p.put(k_cut, 0, 0, raw_idx, emit_ctx, emit_fn);
    }

    fn put(p: *JsonParser, code: i32, val_toks: u16, val_chars: u16, raw_idx: u32, emit_ctx: anytype, comptime emit_fn: anytype) void {
        emit_fn(emit_ctx, Event{ .code = code, .val_toks = val_toks, .val_chars = val_chars, .raw_start = raw_idx }, false);
        p.emitted += 1;
        if (code == k_cut) {
            p.used = 0;
            return;
        }
        if (p.used == k_window) {
            std.mem.copyForwards(i32, p.tail[0 .. k_window - 1], p.tail[1..k_window]);
            p.used -= 1;
        }
        p.tail[p.used] = code;
        p.used += 1;
    }

    fn finishDelim(p: *JsonParser, c: u8) bool {
        if (isSpace(c)) { p.phase = .after_val; return true; }
        if (c == ',') { p.phase = if (p.topContainer() == .obj) .expect_key else .expect_val; p.clearVal(); return true; }
        if (c == '}' or c == ']') { p.popContainer(); return true; }
        return false;
    }

    fn advanceChars(p: *JsonParser, s: []const u8, emit_ctx: anytype, comptime emit_fn: anytype, raw_idx: u32) bool {
        for (s) |c| {
            switch (p.phase) {
                .outside => {
                    if (c == '{' and p.pushContainer(.obj)) { p.phase = .expect_key; } else if (c == '[' and p.pushContainer(.arr)) { p.phase = .expect_val; }
                },
                .expect_key => {
                    if (isSpace(c)) continue;
                    if (c == '"') { p.phase = .in_key; p.escaped = false; } else if (c == '}') { p.popContainer(); } else { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; }
                },
                .in_key, .in_str_val => {
                    if (p.escaped) { p.escaped = false; } else if (c == '\\') { p.escaped = true; } else if (c == '"') { p.phase = if (p.phase == .in_key) .after_key else .after_val; }
                },
                .after_key => {
                    if (isSpace(c)) continue;
                    if (c == ':') { p.phase = .expect_val; p.kv_pairs +|= 1; p.clearVal(); } else { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; }
                },
                .expect_val => {
                    if (isSpace(c)) continue;
                    p.clearVal();
                    if (c == '"') { p.phase = .in_str_val; p.escaped = false; } else if (c == '{' or c == '[') {
                        if (!p.pushContainer(if (c == '{') .obj else .arr)) { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; }
                        p.phase = if (c == '{') .expect_key else .expect_val;
                    } else if (c == ']' or c == '}') { p.popContainer(); } else if ((c >= '0' and c <= '9') or c == '-') { p.phase = .in_num_val; } else if (c == 't' or c == 'f' or c == 'n') { p.phase = .in_bool_val; } else { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; }
                },
                .after_val => if (!p.finishDelim(c)) { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; },
                .in_num_val => if (!isNumChar(c) and !p.finishDelim(c)) { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; },
                .in_bool_val => if (!isAsciiAlpha(c) and !p.finishDelim(c)) { p.resetToOutside(emit_ctx, emit_fn, raw_idx); return false; },
            }
        }
        return true;
    }

    fn emitValToken(p: *JsonParser, sentinel: i32, n_chars: usize, raw_idx: u32, emit_ctx: anytype, comptime emit_fn: anytype) void {
        const nc: u16 = @intCast(@min(n_chars, 65535));
        if (!p.val_emitted) {
            p.val_emitted = true;
            p.cur_val_toks = 1;
            p.cur_val_chars = nc;
            p.put(sentinel, 1, nc, raw_idx, emit_ctx, emit_fn);
        } else {
            p.cur_val_toks +|= 1;
            p.cur_val_chars +|= nc;
            emit_fn(emit_ctx, Event{ .val_toks = p.cur_val_toks, .val_chars = p.cur_val_chars }, true);
        }
    }

    pub fn feed(p: *JsonParser, v: *const slot_sam.Vocab, id: i32, raw_idx: u32, emit_ctx: anytype, comptime emit_fn: anytype) void {
        if (!v.valid(id)) {
            p.resetToOutside(emit_ctx, emit_fn, raw_idx);
            return;
        }
        const s = v.textOf(id);
        if (s.len == 0) return;

        // 1. Outside JSON: wait for `{` or `[` to begin a JSON container.
        if (p.phase == .outside) {
            const start_pos = std.mem.indexOfAny(u8, s, "{[") orelse return;
            if (std.mem.indexOf(u8, s, "```") != null) return;
            if (!p.advanceChars(s[start_pos..], emit_ctx, emit_fn, raw_idx)) return;
            if (p.depth > 0) {
                if (start_pos == 0) {
                    p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
                } else if (v.ids.get(s[start_pos..])) |sub_id| {
                    p.put(sub_id, 0, 0, raw_idx, emit_ctx, emit_fn);
                }
            }
            return;
        }

        // 2. Inside a quoted string value: fold payload into one `k_val_str` sentinel.
        if (p.phase == .in_str_val) {
            var close_idx: ?usize = null;
            var esc = p.escaped;
            for (s, 0..) |c, idx| {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    close_idx = idx;
                    break;
                }
            }
            if (close_idx == null) {
                p.escaped = esc;
                p.emitValToken(k_val_str, s.len, raw_idx, emit_ctx, emit_fn);
                return;
            }
            const qi = close_idx.?;
            if (qi == 0) {
                if (!p.val_emitted)
                    p.put(k_val_str, 0, 0, raw_idx, emit_ctx, emit_fn)
                else
                    emit_fn(emit_ctx, Event{ .val_toks = p.cur_val_toks, .val_chars = p.cur_val_chars }, true);
                p.val_emitted = false;
                p.cur_val_toks = 0;
                p.cur_val_chars = 0;
                if (!p.advanceChars(s, emit_ctx, emit_fn, raw_idx)) return;
                p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
                return;
            }
            p.emitValToken(k_val_str, qi, raw_idx, emit_ctx, emit_fn);
            p.val_emitted = false;
            p.cur_val_toks = 0;
            p.cur_val_chars = 0;
            p.escaped = false;
            if (!p.advanceChars(s[qi..], emit_ctx, emit_fn, raw_idx)) return;
            p.put(v.ids.get(s[qi..]) orelse k_val_str_end, 0, 0, raw_idx, emit_ctx, emit_fn);
            return;
        }

        // 3. Expecting a value right after `:` or `,` in array.
        if (p.phase == .expect_val) {
            if (isWhitespaceOnly(s)) {
                p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
                return;
            }
            if (isPureNumToken(s, true)) {
                const trimmed = std.mem.trimStart(u8, s, " \t\r\n");
                p.phase = .in_num_val;
                p.val_emitted = false;
                p.emitValToken(k_val_num, trimmed.len, raw_idx, emit_ctx, emit_fn);
                return;
            }
            if (isBoolNullToken(s)) {
                const trimmed = std.mem.trim(u8, s, " \t\r\n");
                p.phase = .after_val;
                p.val_emitted = false;
                p.cur_val_toks = 0;
                p.cur_val_chars = 0;
                p.put(k_val_bool, 1, @intCast(@min(trimmed.len, 65535)), raw_idx, emit_ctx, emit_fn);
                return;
            }
            if (!p.advanceChars(s, emit_ctx, emit_fn, raw_idx)) return;
            if (p.phase == .in_num_val or p.phase == .in_bool_val) {
                const trimmed = std.mem.trimStart(u8, s, " \t\r\n");
                p.val_emitted = false;
                p.emitValToken(if (p.phase == .in_num_val) k_val_num else k_val_bool, trimmed.len, raw_idx, emit_ctx, emit_fn);
            } else {
                p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
            }
            return;
        }

        // 4. Inside a numeric or multi-token bool/null value.
        if (p.phase == .in_num_val or p.phase == .in_bool_val) {
            const stays = if (p.phase == .in_num_val) isPureNumToken(s, false) else blk: {
                for (s) |c| if (!isAsciiAlpha(c)) break :blk false;
                break :blk true;
            };
            if (stays) {
                p.emitValToken(if (p.phase == .in_num_val) k_val_num else k_val_bool, s.len, raw_idx, emit_ctx, emit_fn);
                return;
            }
            if (p.val_emitted) emit_fn(emit_ctx, Event{ .val_toks = p.cur_val_toks, .val_chars = p.cur_val_chars }, true);
            p.val_emitted = false;
            p.cur_val_toks = 0;
            p.cur_val_chars = 0;
            if (!p.advanceChars(s, emit_ctx, emit_fn, raw_idx)) return;
            p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
            return;
        }

        // 5. Structural key & delimiter states: ALWAYS emit literal token ID (never `k_cut` on quotes!).
        if (!p.advanceChars(s, emit_ctx, emit_fn, raw_idx)) return;
        p.put(id, 0, 0, raw_idx, emit_ctx, emit_fn);
    }
};

pub const JsonTape = struct {
    events: std.ArrayList(Event) = .empty,
    prev: std.ArrayList(i32) = .empty,
    head: std.AutoHashMapUnmanaged(u64, i32) = .empty,

    pub fn deinit(t: *JsonTape, gpa: Allocator) void {
        t.head.deinit(gpa);
        t.prev.deinit(gpa);
        t.events.deinit(gpa);
    }

    pub fn clear(t: *JsonTape) void {
        t.events.clearRetainingCapacity();
        t.prev.clearRetainingCapacity();
        t.head.clearRetainingCapacity();
    }

    pub fn append(t: *JsonTape, gpa: Allocator, ev: Event) !void {
        try t.events.append(gpa, ev);
        try t.prev.append(gpa, -1);
        const n = t.events.items.len;
        if (n < k_key or ev.code == k_cut) return;
        const win = [k_key]i32{ t.events.items[n - 3].code, t.events.items[n - 2].code, t.events.items[n - 1].code };
        if (win[0] == k_cut or win[1] == k_cut or win[2] == k_cut) return;
        const gop = try t.head.getOrPut(gpa, hash3(&win));
        t.prev.items[n - 1] = if (gop.found_existing) gop.value_ptr.* else -1;
        gop.value_ptr.* = @intCast(n);
    }

    pub fn updateLastVal(t: *JsonTape, val_toks: u16, val_chars: u16) void {
        if (t.events.items.len > 0) {
            t.events.items[t.events.items.len - 1].val_toks = val_toks;
            t.events.items[t.events.items.len - 1].val_chars = val_chars;
        }
    }

    /// Strict structural-only replay: emits ONLY literal property keys & JSON punctuation (`ev.code >= 0`).
    /// Stops IMMEDIATELY before any value sentinel (`k_val_num`, `k_val_bool`, `k_val_str`). ZERO stale values!
    fn replayStructuralOnly(t: *const JsonTape, start_pos: usize, out: []u32) usize {
        var written: usize = 0;
        var pos = start_pos;
        const lim = @min(out.len, k_max_run);
        while (pos < t.events.items.len and written < lim) : (pos += 1) {
            const ev = t.events.items[pos];
            if (ev.code >= 0) {
                out[written] = @intCast(ev.code);
                written += 1;
            } else break;
        }
        return written;
    }

    /// Append ONLY a strictly invariant multi-occurrence ID prefix (e.g. `job-` or `node-`) proven by
    /// >= 2 prior records that ALREADY diverged on their suffix, stripping any trailing digit tokens
    /// (so `node-01`/`node-02` emits `node-`, never `node-0`) and NEVER copying full values!
    fn extendStrictInvariantPrefix(t: *const JsonTape, v: *const slot_sam.Vocab, history: []const u32, at_a: usize, at_b: usize, lit_run: usize, out: []u32) usize {
        const lim = @min(out.len, k_max_run);
        if (lit_run >= lim) return lit_run;
        const p_a = at_a + lit_run;
        const p_b = at_b + lit_run;
        if (p_a >= t.events.items.len or p_b >= t.events.items.len) return lit_run;
        const ev_a = t.events.items[p_a];
        const ev_b = t.events.items[p_b];
        if (ev_a.code != k_val_str or ev_b.code != k_val_str or ev_a.val_toks == 0 or ev_b.val_toks == 0) return lit_run;
        const ra: usize = ev_a.raw_start;
        const rb: usize = ev_b.raw_start;
        const la: usize = ev_a.val_toks;
        const lb: usize = ev_b.val_toks;
        if (ra + la > history.len or rb + lb > history.len) return lit_run;

        const min_l = @min(la, lb);
        var lcp: usize = 0;
        while (lcp < min_l and history[ra + lcp] == history[rb + lcp]) : (lcp += 1) {}
        // Require strict divergence (`lcp < la or lcp < lb`) so full string values (e.g. `"ok"`) are NEVER copied!
        if (lcp == 0 or (lcp == la and lcp == lb)) return lit_run;
        // Strip trailing ASCII digit tokens (`node-01` vs `node-02` -> keep `node-`, drop `0`).
        while (lcp > 0) {
            const tok: i32 = @intCast(history[ra + lcp - 1]);
            if (v.valid(tok)) {
                const txt = v.textOf(tok);
                var all_dig = txt.len > 0;
                for (txt) |c| if (c < '0' or c > '9') { all_dig = false; break; };
                if (all_dig) { lcp -= 1; continue; }
            }
            break;
        }
        if (lcp == 0) return lit_run;
        const take = @min(lcp, lim - lit_run);
        @memcpy(out[lit_run..][0..take], history[ra..][0..take]);
        return lit_run + take;
    }

    pub fn findStructural(t: *const JsonTape, v: *const slot_sam.Vocab, history: []const u32, p: *const JsonParser, min_ctx: usize, out: []u32, exclude_tail_pos: usize) Hit {
        var best: Hit = .{};
        if (p.used < min_ctx or p.used < k_key or out.len == 0) return best;
        const limit = @min(out.len, k_max_run);
        const start_head = t.head.get(hash3(p.tail[p.used - k_key .. p.used])) orelse return best;

        const mid_val = p.inValue();
        const req_min = @max(k_key, min_ctx);
        var scanned: usize = 0;
        var contenders: usize = 0;
        var second_pos: ?usize = null;
        var best_any_ml: usize = 0;
        var seen_vchars: u16 = 0;
        var vlen_varied = false;
        var tmp: [k_max_run]u32 = undefined;
        var at_i32 = start_head;
        while (at_i32 > 0 and scanned < 32) : (at_i32 = t.prev.items[@intCast(at_i32 - 1)]) {
            scanned += 1;
            const at: usize = @intCast(at_i32);
            if (at >= exclude_tail_pos or at >= t.events.items.len or t.events.items[at].code < 0) continue;
            var ml: usize = 0;
            while (ml < p.used and ml < at and p.tail[p.used - 1 - ml] == t.events.items[at - 1 - ml].code) : (ml += 1) {}
            if (ml < req_min) continue;
            if (mid_val) {
                const prev_vc = t.events.items[at - 1].val_chars;
                const key_ml = @min(ml, 4);
                if (key_ml > best_any_ml) {
                    best_any_ml = key_ml;
                    seen_vchars = prev_vc;
                    vlen_varied = false;
                } else if (key_ml == best_any_ml and prev_vc > 0) {
                    if (seen_vchars == 0) seen_vchars = prev_vc else if (seen_vchars != prev_vc) vlen_varied = true;
                }
                if (p.cur_val_chars == 0 or prev_vc == 0 or p.cur_val_chars != prev_vc) continue;
            }

            const run = t.replayStructuralOnly(at, tmp[0..limit]);
            if (run == 0) continue;
            if (ml > best.length) {
                const same_cont = best.run > 0 and run == best.run and std.mem.eql(u32, tmp[0..run], out[0..run]);
                const prev_best_pos = best.pos;
                const prev_cnt = if (same_cont) best.count else 0;
                best = .{ .length = ml, .run = run, .pos = at, .count = prev_cnt + 1, .unique = false, .from_val_end = mid_val };
                @memcpy(out[0..run], tmp[0..run]);
                contenders = if (same_cont) contenders + 1 else 1;
                second_pos = if (same_cont and prev_best_pos != at) prev_best_pos else null;
            } else if (ml == best.length) {
                contenders += 1;
                if (run > best.run) {
                    best = .{ .length = ml, .run = run, .pos = at, .count = 1, .unique = false, .from_val_end = mid_val };
                    @memcpy(out[0..run], tmp[0..run]);
                    second_pos = null;
                } else if (run == best.run and std.mem.eql(u32, tmp[0..run], out[0..run])) {
                    best.count += 1;
                    if (second_pos == null and at != best.pos) second_pos = at;
                }
            } else if (best.run > 0 and run == best.run and std.mem.eql(u32, tmp[0..run], out[0..run])) {
                best.count += 1;
                if (second_pos == null and at != best.pos) second_pos = at;
            }
        }
        // Refuse premature mid-value closure whenever prior occurrences of this field had varying lengths!
        if (mid_val and vlen_varied) return .{};
        best.unique = best.run > 0 and contenders == 1 and scanned <= 32;
        if (best.run > 0 and best.count >= 2) {
            if (second_pos) |sp| best.run = t.extendStrictInvariantPrefix(v, history, best.pos, sp, best.run, out[0..limit]);
        }
        return best;
    }
};

/// Per-stream incremental JSON-SAM session (0 bytes allocated when all V25 JSON flags are OFF).
pub const Session = struct {
    committed: JsonParser = .{},
    tape: JsonTape = .{},
    history: std.ArrayList(u32) = .empty,

    pub fn deinit(s: *Session, gpa: Allocator) void {
        s.tape.deinit(gpa);
        s.history.deinit(gpa);
    }
    pub fn reset(s: *Session) void {
        s.committed = .{};
        s.tape.clear();
        s.history.clearRetainingCapacity();
    }
    pub fn isJsonActive(s: *const Session) bool {
        return s.committed.isJsonActive();
    }

    const EmitCtx = struct { gpa: Allocator, tape: *JsonTape };
    fn emitTape(ctx: EmitCtx, ev: Event, update_last: bool) void {
        if (update_last) ctx.tape.updateLastVal(ev.val_toks, ev.val_chars) else ctx.tape.append(ctx.gpa, ev) catch {};
    }
    fn emitIgnore(_: void, _: Event, _: bool) void {}

    fn isPrefix(existing: []const u32, incoming: []const u32) bool {
        if (existing.len > incoming.len) return false;
        if (existing.len == 0) return true;
        if (existing.len <= 64) return std.mem.eql(u32, existing, incoming[0..existing.len]);
        const n = existing.len;
        const idxs = [_]usize{ 0, 1, n / 4, n / 2, (n * 3) / 4, n - 4, n - 3, n - 2, n - 1 };
        for (idxs) |i| if (existing[i] != incoming[i]) return false;
        return true;
    }

    pub fn syncHistory(s: *Session, gpa: Allocator, v: *const slot_sam.Vocab, history: []const u32) !void {
        if (!isPrefix(s.history.items, history)) s.reset();
        const start = s.history.items.len;
        if (history.len > start) {
            try s.history.ensureTotalCapacity(gpa, history.len);
            for (history[start..], start..) |tok, idx| {
                s.committed.feed(v, @intCast(tok), @intCast(idx), EmitCtx{ .gpa = gpa, .tape = &s.tape }, emitTape);
                s.history.appendAssumeCapacity(tok);
            }
        }
    }

    /// Strict structural-only continuation query anchored at `history ++ tail`.
    /// Emits ONLY deterministic property keys, JSON punctuation, and proven multi-occurrence non-numeric ID prefixes.
    pub fn queryStructuralOnly(s: *Session, gpa: Allocator, v: *const slot_sam.Vocab, history: []const u32, tail: []const u32, min_ctx_in: usize, out: []u32) !Hit {
        if (history.len == 0 or history.len >= 24576 or out.len == 0) return .{};
        try s.syncHistory(gpa, v, history);
        var p = s.committed;
        for (tail, 0..) |tok, ti| p.feed(v, @intCast(tok), @intCast(history.len + ti), {}, emitIgnore);
        if (!p.isJsonActive()) return .{};
        const min_ctx = @max(k_key, min_ctx_in);
        const exclude_pos = if (tail.len == 0) s.tape.events.items.len else s.tape.events.items.len + 1;
        return s.tape.findStructural(v, history, &p, min_ctx, out, exclude_pos);
    }

    pub fn query(s: *Session, gpa: Allocator, v: *const slot_sam.Vocab, history: []const u32, tail: []const u32, min_ctx_in: usize, out: []u32) !Hit {
        return s.queryStructuralOnly(gpa, v, history, tail, min_ctx_in, out);
    }
};

test {
    _ = @import("json_sam_test.zig");
}
