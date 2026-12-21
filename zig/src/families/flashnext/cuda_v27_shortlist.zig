//! V27 Track B1: Solo Fused Q3 LM-Head Unary Shortlist + ALDRISE `w82` O(1) Histogram Top-32 + Batched Markov.
//! Credit: ALDRISE (@robertjala, Apache-2.0, src/w9_draft.cuh, src/w82_dspark_fused.cuh).
//! Strictly default OFF; auto-enabled under `TF_THOR_V27_LOSSLESS=1` unless explicitly overridden via `TF_THOR_V27_FUSED_SHORTLIST=0`.
const std = @import("std");
const cuda = @import("cuda");
const v27_c8_pipe = @import("cuda_v27_c8_pipe.zig");

pub const v27_lossless_env = v27_c8_pipe.v27_lossless_env;
pub const v27_fused_shortlist_env = "TF_THOR_V27_FUSED_SHORTLIST";
pub const slot_k: usize = 32;

pub fn v27FusedShortlistEnabledFor(raw: ?[]const u8) bool {
    return v27_c8_pipe.c8PipeEnabledFor(raw);
}

pub fn v27FusedShortlistEnabledForEnv(specific: ?[]const u8, master: ?[]const u8) bool {
    return v27_c8_pipe.parseFlagWithMaster(specific, master);
}

pub fn v27FusedShortlistEnabled() bool {
    const raw = if (std.c.getenv(v27_fused_shortlist_env)) |v| std.mem.span(v) else null;
    const master = if (std.c.getenv(v27_lossless_env)) |v| std.mem.span(v) else null;
    return v27FusedShortlistEnabledForEnv(raw, master);
}

/// ABI-exact twin of `thor_dspark_v27::V27DraftSlot` in `thor_dspark16_v27_unary.cuh`.
pub const V27DraftSlot = extern struct {
    sub: [slot_k]i32 align(16) = @splat(0),
    score: [slot_k]f32 = @splat(0),
    mx: f32 = 0,
    tail: f32 = 0,
    _pad: [2]u32 = .{ 0, 0 },
};

comptime {
    if (@sizeOf(V27DraftSlot) != 272) @compileError("V27DraftSlot must be 272 bytes");
    if (@alignOf(V27DraftSlot) != 16) @compileError("V27DraftSlot must be 16-byte aligned");
}

pub const DsparkV27Kernels = struct {
    lm_head_unary_sl_m8: ?cuda.Function = null,
    lm_head_unary_sl_m16: ?cuda.Function = null,
    lm_head_unary_sl_m24: ?cuda.Function = null,
    lm_head_unary_sl_batch: ?cuda.Function = null,
    w82_fused_shortlist: ?cuda.Function = null,
    w82_markov_batch_k: ?cuda.Function = null,

    pub fn load(mod: *const cuda.Module) DsparkV27Kernels {
        return .{
            .lm_head_unary_sl_m8 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m8") catch null,
            .lm_head_unary_sl_m16 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m16") catch null,
            .lm_head_unary_sl_m24 = mod.function("tf_dspark16_v27_lm_head_unary_sl_m24") catch null,
            .lm_head_unary_sl_batch = mod.function("tf_dspark16_v27_lm_head_unary_sl_batch") catch null,
            .w82_fused_shortlist = mod.function("tf_dspark16_v27_w82_fused_shortlist") catch null,
            .w82_markov_batch_k = mod.function("tf_dspark16_v27_w82_markov_batch_k") catch null,
        };
    }

    pub fn hasFusedShortlist(self: DsparkV27Kernels) bool {
        return self.lm_head_unary_sl_m8 != null and
            self.lm_head_unary_sl_m16 != null and
            self.lm_head_unary_sl_m24 != null and
            self.lm_head_unary_sl_batch != null and
            self.w82_fused_shortlist != null and
            self.w82_markov_batch_k != null;
    }
};

test "V27 Track B1: fused shortlist env precedence, default-OFF invariance, and 272B slot ABI" {
    const t = std.testing;
    try t.expect(!v27FusedShortlistEnabledFor(null));
    try t.expect(!v27FusedShortlistEnabledFor("0"));
    try t.expect(v27FusedShortlistEnabledFor("1"));
    try t.expect(!v27FusedShortlistEnabledForEnv(null, null));
    try t.expect(v27FusedShortlistEnabledForEnv(null, "1"));
    try t.expect(!v27FusedShortlistEnabledForEnv("0", "1"));
    try t.expect(v27FusedShortlistEnabledForEnv("1", "0"));
    try t.expectEqual(@as(usize, 272), @sizeOf(V27DraftSlot));
    const empty_k: DsparkV27Kernels = .{};
    try t.expect(!empty_k.hasFusedShortlist());
}
