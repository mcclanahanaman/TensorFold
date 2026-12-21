//! V27 Track D1 (`TF_THOR_V27_QTIP_V27=1` & `TF_THOR_V27_QTIP_OSAQ295=1`, strictly default OFF):
//! - Wave-22 per-expert mixed-K (`version=2`, `osaq295`, 2.95-bpw) binary format parser & validator
//!   (Apache-2.0 attribution: ALDRISE @robertjala `per_expert_qtip.cuh`).
//! - sm_110a (20 SMs, 32 MiB L2) batched `M_TILE in {4, 8, 16, 32}` (`w4_frag` Tensor Core) geometry & symbol tables (`M=1` v1 routes directly to V07).
const std = @import("std");
const module_ = @import("module.zig");

const Module = module_.Module;
const Function = module_.Function;

pub const v27_qtip_env = "TF_THOR_V27_QTIP_V27";
pub const v27_osaq295_env = "TF_THOR_V27_QTIP_OSAQ295";
pub const osaq295_env = v27_osaq295_env;
pub const osaq295_w13_filename = "q4_qtip_w13_osaq295_tp1.bin";
pub const osaq295_w2_filename = "q4_qtip_w2_osaq295_tp1.bin";

pub const version_v2: u32 = 2;
pub const num_routed: usize = 256;
pub const index_bytes: usize = num_routed * @sizeOf(u32); // 1024 B = 64 uint4s
pub const dispatch_tag_v2: u8 = 8;

pub const isOn = parseOptIn;

pub fn parseOptIn(v: ?[]const u8) bool {
    const raw = v orelse return false;
    const t = std.mem.trim(u8, raw, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn qtipV27EnabledFor(v: ?[]const u8) bool {
    return parseOptIn(v);
}

pub fn qtipV27Enabled() bool {
    return qtipV27EnabledFor(if (std.c.getenv(v27_qtip_env)) |p| std.mem.span(p) else null);
}

pub fn osaq295EnabledFor(v: ?[]const u8) bool {
    return parseOptIn(v);
}

pub fn osaq295Enabled() bool {
    return osaq295EnabledFor(if (std.c.getenv(v27_osaq295_env)) |p| std.mem.span(p) else null);
}

/// uint4s per K per expert in Wave-22 TP=1 layout (`kind=1` W13 -> 8192, `kind=2` W2 -> 4096).
pub fn unitU4(kind: u32) usize {
    return if (kind == 1) 8192 else 4096;
}

/// Row-scale bytes per expert (`kind=1` W13 -> 2048 B, `kind=2` W2 -> 4096 B).
pub fn rsBytesPerExpert(kind: u32) usize {
    return if (kind == 1) 2048 else 4096;
}

pub const V2LayerLayout = struct {
    routed_q_bytes: usize,
    routed_rs_bytes: usize,
    total_layer_bytes: u64,
    k5_count: u16,
    k6_count: u16,
    k7_count: u16,
};

/// Validate a Wave-22 (`version=2`) routed Q descriptor table (`256 x u32` little-endian:
/// `bits[2:0] = K in {5,6,7}`, `bits[31:3] = running uint4 offset`) against `layer_byte_size`.
pub fn validateV2Index(kind: u32, desc_bytes: []const u8, layer_byte_size: u64) !V2LayerLayout {
    if ((kind != 1 and kind != 2) or desc_bytes.len < index_bytes) return error.BadQtipHeader;
    const u_per_k = unitU4(kind);
    const rs_e = rsBytesPerExpert(kind);
    var off: u64 = 0;
    var counts: [3]u16 = .{ 0, 0, 0 };
    for (0..num_routed) |e| {
        const d = std.mem.readInt(u32, desc_bytes[4 * e ..][0..4], .little);
        const k: u64 = d & 7;
        const d_off: u64 = d >> 3;
        if (k < 5 or k > 7 or d_off != off) return error.BadQtipHeader;
        counts[@intCast(k - 5)] += 1;
        off = std.math.add(u64, off, @as(u64, u_per_k) * k) catch return error.BadQtipHeader;
    }
    const routed_q_bytes = std.math.add(u64, index_bytes, off * 16) catch return error.BadQtipHeader;
    const shared_q_bytes: u64 = 7 * @as(u64, u_per_k) * 16;
    const all_rs_bytes: u64 = 257 * @as(u64, rs_e);
    const expected_total = std.math.add(u64, std.math.add(u64, routed_q_bytes, shared_q_bytes) catch return error.BadQtipHeader, all_rs_bytes) catch return error.BadQtipHeader;
    if (layer_byte_size != expected_total) return error.BadQtipHeader;
    return .{
        .routed_q_bytes = @intCast(routed_q_bytes),
        .routed_rs_bytes = num_routed * rs_e,
        .total_layer_bytes = expected_total,
        .k5_count = counts[0],
        .k6_count = counts[1],
        .k7_count = counts[2],
    };
}

/// Validate positive finite FP16 row scales (`0 < bits < 0x7c00`), matching `per_expert_qtip::validate`.
pub fn validatePositiveFiniteFp16(bytes: []const u8) !void {
    if ((bytes.len & 1) != 0) return error.BadQtipHeader;
    var i: usize = 0;
    while (i < bytes.len) : (i += 2) {
        const bits = std.mem.readInt(u16, bytes[i..][0..2], .little);
        if (bits == 0 or bits >= 0x7c00) return error.BadQtipHeader;
    }
}

/// Route uniform v1 checkpoints (`optA` / `osaq10`) at `M=1` directly to the faster V07 kernel
/// (`78.20 tok/s`), while keeping `M >= 2` on V27's winning `w4_frag` Tensor Core QTIP path.
/// Wave-22 per-expert mixed-K v2 checkpoints (`osaq295`, `indexed == true`) always require V27's
/// descriptor-indexed kernels (`M_TILE=4` `cnt==1` path at `M=1`, `w4_frag` batched at `M>=2`).
pub fn shouldUseV27(v27_enabled: bool, n: usize, w13_indexed: bool, w2_indexed: bool) bool {
    if (w13_indexed or w2_indexed) return true;
    return v27_enabled and n >= 2;
}

/// Optimal sm_110a (20 SMs) batched `M_TILE in {4, 8, 16, 32}` for V27 `w4_frag` Tensor Core kernels.
pub fn selectMTileV27(n: usize) usize {
    if (n <= 4) return 4;
    if (n <= 8) return 8;
    if (n <= 64) return 16; // C8 M=24..64: active expert cnt <= 16 -> 5-6 CTAs/SM vs 4 CTAs/SM
    return 32;
}

pub fn mTileIndexV27(m_tile: usize) usize {
    return switch (m_tile) {
        4 => 0,
        8 => 1,
        16 => 2,
        32 => 3,
        else => unreachable,
    };
}

pub fn tagIndexV27(bits_x2: u8, indexed: bool) !usize {
    if (indexed) return 4; // TAG=8
    if (bits_x2 < 4 or bits_x2 > 7) return error.BadQtipHeader;
    return @as(usize, bits_x2 - 4);
}

pub const V27Kernels = struct {
    had64_prerot: Function,
    inter_had64: Function,
    w13: [5][4]Function, // [tag: 4,5,6,7,8][mt: 4,8,16,32]
    w2: [5][4]Function,

    pub const w13_names = [5][4][:0]const u8{
        .{ "tf_thor_qtip_w13_v27_b4_m4", "tf_thor_qtip_w13_v27_b4_m8", "tf_thor_qtip_w13_v27_b4_m16", "tf_thor_qtip_w13_v27_b4_m32" },
        .{ "tf_thor_qtip_w13_v27_b5_m4", "tf_thor_qtip_w13_v27_b5_m8", "tf_thor_qtip_w13_v27_b5_m16", "tf_thor_qtip_w13_v27_b5_m32" },
        .{ "tf_thor_qtip_w13_v27_b6_m4", "tf_thor_qtip_w13_v27_b6_m8", "tf_thor_qtip_w13_v27_b6_m16", "tf_thor_qtip_w13_v27_b6_m32" },
        .{ "tf_thor_qtip_w13_v27_b7_m4", "tf_thor_qtip_w13_v27_b7_m8", "tf_thor_qtip_w13_v27_b7_m16", "tf_thor_qtip_w13_v27_b7_m32" },
        .{ "tf_thor_qtip_w13_v27_b8_m4", "tf_thor_qtip_w13_v27_b8_m8", "tf_thor_qtip_w13_v27_b8_m16", "tf_thor_qtip_w13_v27_b8_m32" },
    };
    pub const w2_names = [5][4][:0]const u8{
        .{ "tf_thor_qtip_w2_v27_b4_m4", "tf_thor_qtip_w2_v27_b4_m8", "tf_thor_qtip_w2_v27_b4_m16", "tf_thor_qtip_w2_v27_b4_m32" },
        .{ "tf_thor_qtip_w2_v27_b5_m4", "tf_thor_qtip_w2_v27_b5_m8", "tf_thor_qtip_w2_v27_b5_m16", "tf_thor_qtip_w2_v27_b5_m32" },
        .{ "tf_thor_qtip_w2_v27_b6_m4", "tf_thor_qtip_w2_v27_b6_m8", "tf_thor_qtip_w2_v27_b6_m16", "tf_thor_qtip_w2_v27_b6_m32" },
        .{ "tf_thor_qtip_w2_v27_b7_m4", "tf_thor_qtip_w2_v27_b7_m8", "tf_thor_qtip_w2_v27_b7_m16", "tf_thor_qtip_w2_v27_b7_m32" },
        .{ "tf_thor_qtip_w2_v27_b8_m4", "tf_thor_qtip_w2_v27_b8_m8", "tf_thor_qtip_w2_v27_b8_m16", "tf_thor_qtip_w2_v27_b8_m32" },
    };

    pub fn tryLoad(mod: Module) ?V27Kernels {
        const hp = mod.function("tf_thor_qtip_had64_prerot_v27") catch return null;
        const ih = mod.function("tf_thor_qtip_inter_had64_v27") catch return null;
        var w13: [5][4]Function = undefined;
        var w2: [5][4]Function = undefined;
        for (0..5) |ti| {
            for (0..4) |mi| {
                w13[ti][mi] = mod.function(w13_names[ti][mi]) catch return null;
                w2[ti][mi] = mod.function(w2_names[ti][mi]) catch return null;
                // Unlock full 228 KB SMEM/SM on sm_110a for 0-bank-conflict 32 KB sLUT32 (4-6 CTAs/SM!).
                w13[ti][mi].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                w2[ti][mi].setAttribute(.preferred_shared_memory_carveout, 100) catch {};
            }
        }
        return .{ .had64_prerot = hp, .inter_had64 = ih, .w13 = w13, .w2 = w2 };
    }
};

test "V27 D1: osaq295 v2 descriptor validation, positive finite FP16 scales, and sm_110a M_TILE ladder" {
    const t = std.testing;
    try t.expect(!qtipV27EnabledFor(null));
    try t.expect(!qtipV27EnabledFor("0"));
    try t.expect(qtipV27EnabledFor("1"));
    try t.expect(!osaq295EnabledFor(null));
    try t.expect(osaq295EnabledFor("true"));

    try t.expectEqual(@as(usize, 4), selectMTileV27(1));
    try t.expectEqual(@as(usize, 4), selectMTileV27(2));
    try t.expectEqual(@as(usize, 4), selectMTileV27(4));
    try t.expectEqual(@as(usize, 8), selectMTileV27(5));
    try t.expectEqual(@as(usize, 8), selectMTileV27(8));
    try t.expectEqual(@as(usize, 16), selectMTileV27(9));
    try t.expectEqual(@as(usize, 16), selectMTileV27(16));
    try t.expectEqual(@as(usize, 16), selectMTileV27(17));
    try t.expectEqual(@as(usize, 16), selectMTileV27(64));
    try t.expectEqual(@as(usize, 32), selectMTileV27(65));

    try t.expectEqual(@as(usize, 0), try tagIndexV27(4, false));
    try t.expectEqual(@as(usize, 3), try tagIndexV27(7, false));
    try t.expectEqual(@as(usize, 4), try tagIndexV27(7, true));

    // Synthesize a valid Wave-22 W13 mixed-K descriptor table (128 K=5, 64 K=6, 64 K=7)
    var desc: [index_bytes]u8 = undefined;
    var off: u32 = 0;
    for (0..num_routed) |e| {
        const k: u32 = if (e < 128) 5 else if (e < 192) 6 else 7;
        std.mem.writeInt(u32, desc[4 * e ..][0..4], (off << 3) | k, .little);
        off += @as(u32, @intCast(unitU4(1))) * k;
    }
    const tot: u64 = index_bytes + (@as(u64, off) + 7 * 8192) * 16 + 257 * 2048;
    const lay = try validateV2Index(1, &desc, tot);
    try t.expectEqual(@as(u16, 128), lay.k5_count);
    try t.expectEqual(@as(u16, 64), lay.k6_count);
    try t.expectEqual(@as(u16, 64), lay.k7_count);
    try t.expectEqual(@as(usize, index_bytes + @as(usize, off) * 16), lay.routed_q_bytes);
    try t.expectEqual(@as(usize, 256 * 2048), lay.routed_rs_bytes);

    // Reject bad size, bad K=4, and non-monotonic offset
    try t.expectError(error.BadQtipHeader, validateV2Index(1, &desc, tot - 1));
    var bad = desc;
    std.mem.writeInt(u32, bad[0..4], 4, .little);
    try t.expectError(error.BadQtipHeader, validateV2Index(1, &bad, tot));
    bad = desc;
    std.mem.writeInt(u32, bad[4..8], (999 << 3) | 5, .little);
    try t.expectError(error.BadQtipHeader, validateV2Index(1, &bad, tot));

    // Positive finite FP16 scale validation
    const ok_sc = [_]u8{ 0x00, 0x3c, 0x01, 0x00 }; // 1.0, min subnormal
    try validatePositiveFiniteFp16(&ok_sc);
    const zero_sc = [_]u8{ 0x00, 0x00 };
    try t.expectError(error.BadQtipHeader, validatePositiveFiniteFp16(&zero_sc));
    const inf_sc = [_]u8{ 0x00, 0x7c };
    try t.expectError(error.BadQtipHeader, validatePositiveFiniteFp16(&inf_sc));
    const neg_sc = [_]u8{ 0x00, 0xbc };
    try t.expectError(error.BadQtipHeader, validatePositiveFiniteFp16(&neg_sc));
}

test "V27 Wave-4B: M=1 uniform v1 routes to V07, M>=2 keeps w4_frag V27, v2 osaq295 stays V27, and 0 _m1 symbols" {
    const t = std.testing;
    // Flag OFF: uniform v1 always stays V07
    try t.expect(!shouldUseV27(false, 1, false, false));
    try t.expect(!shouldUseV27(false, 2, false, false));
    try t.expect(!shouldUseV27(false, 32, false, false));
    // Flag ON + uniform v1 (optA / osaq10): M=1 routes directly to V07 (78.20 tok/s); M>=2 uses V27 w4_frag!
    try t.expect(!shouldUseV27(true, 1, false, false));
    try t.expect(shouldUseV27(true, 2, false, false));
    try t.expect(shouldUseV27(true, 4, false, false));
    try t.expect(shouldUseV27(true, 8, false, false));
    try t.expect(shouldUseV27(true, 16, false, false));
    try t.expect(shouldUseV27(true, 32, false, false));
    try t.expect(shouldUseV27(true, 64, false, false));
    // Wave-22 mixed-K v2 (osaq295): always routes to V27 descriptor-indexed kernels (m4 cnt==1 at M=1)
    try t.expect(shouldUseV27(false, 1, true, true));
    try t.expect(shouldUseV27(true, 1, true, false));
    try t.expect(shouldUseV27(true, 1, false, true));
    try t.expect(shouldUseV27(true, 8, true, true));
    // Batched M_TILE index mapping {4,8,16,32} -> {0,1,2,3}
    try t.expectEqual(@as(usize, 0), mTileIndexV27(4));
    try t.expectEqual(@as(usize, 1), mTileIndexV27(8));
    try t.expectEqual(@as(usize, 2), mTileIndexV27(16));
    try t.expectEqual(@as(usize, 3), mTileIndexV27(32));
    // Verify ZERO dead _m1 kernel symbols exist in V27Kernels tables
    for (V27Kernels.w13_names) |row| {
        for (row) |sym| try t.expect(!std.mem.endsWith(u8, sym, "_m1"));
    }
    for (V27Kernels.w2_names) |row| {
        for (row) |sym| try t.expect(!std.mem.endsWith(u8, sym, "_m1"));
    }
}
