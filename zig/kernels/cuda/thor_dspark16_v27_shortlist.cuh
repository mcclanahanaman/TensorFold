// SPDX-License-Identifier: Apache-2.0
// V27 Track B1: O(1) Histogram Top-256->Top-32 Shortlist & Batched 32-Candidate Markov Decoder.
// Credit: ALDRISE (@robertjala, Apache-2.0, src/w82_dspark_fused.cuh).
#pragma once
#include "thor_dspark16_v27_unary.cuh"

extern "C" {

// Credit: ALDRISE (@robertjala, Apache-2.0, src/w82_dspark_fused.cuh::w82_fused_shortlist_ready_k).
// Grid: (k_cnt, 1, 1), Block: 256 (handles n_blks <= 512, i.e., V_sub <= 131072).
__global__ void __launch_bounds__(256)
tf_dspark16_v27_w82_fused_shortlist(
    const int32_t* __restrict__ d_sl_blk_ids,  // [k_cnt, n_blks, 4]
    const float*   __restrict__ d_sl_blk_vals, // [k_cnt, n_blks, 4]
    const float*   __restrict__ d_sl_blk_max,  // [k_cnt, n_blks]
    const float*   __restrict__ d_sl_blk_sum,  // [k_cnt, n_blks]
    thor_dspark_v27::V27DraftSlot* __restrict__ slots,
    int j_start, int n_blks
) {
    const int s    = blockIdx.x;
    const int j    = j_start + s;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_sub256[256];
    __shared__ float   s_uval256[256];
    __shared__ float   sw[8];

    const float bmax0 = (tid < n_blks) ? d_sl_blk_max[static_cast<int64_t>(s) * n_blks + tid] : -1e30f;
    const float bsum0 = (tid < n_blks) ? d_sl_blk_sum[static_cast<int64_t>(s) * n_blks + tid] : 0.0f;
    const float bmax1 = (tid + 256 < n_blks) ? d_sl_blk_max[static_cast<int64_t>(s) * n_blks + tid + 256] : -1e30f;
    const float bsum1 = (tid + 256 < n_blks) ? d_sl_blk_sum[static_cast<int64_t>(s) * n_blks + tid + 256] : 0.0f;

    float gmax = ds_warp_max(fmaxf(bmax0, bmax1));
    if (lane == 0) sw[wid] = gmax;
    __syncthreads();
    if (wid == 0) {
        float mx = (lane < 8) ? sw[lane] : -1e30f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        if (lane == 0) sw[0] = mx;
    }
    __syncthreads();
    const float u_max = sw[0];
    __syncthreads();

    float usum = ((tid < n_blks) ? bsum0 * __expf(bmax0 - u_max) : 0.0f)
               + ((tid + 256 < n_blks) ? bsum1 * __expf(bmax1 - u_max) : 0.0f);
    usum = ds_warp_sum(usum);
    if (lane == 0) sw[wid] = usum;
    __syncthreads();
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) sw[0] = sm;
    }
    __syncthreads();
    const float u_tot_sum = sw[0];

    __shared__ int s_hist[256];
    __shared__ int s_bcut, s_lt_cnt, s_eq_cnt;
    s_hist[tid] = 0;
    if (tid == 0) { s_bcut = 255; s_lt_cnt = 0; s_eq_cnt = 0; }
    __syncthreads();

    const int n_cand = n_blks * 4;
    const int64_t base_off = static_cast<int64_t>(s) * n_cand;
    for (int idx = tid; idx < n_cand; idx += 256) {
        const float v = d_sl_blk_vals[base_off + idx];
        if (v > -1e20f) {
            const float d = u_max - v;
            const int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
            atomicAdd(&s_hist[b], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, bc = 255;
        for (int b = 0; b < 256; ++b) {
            acc += s_hist[b];
            if (acc >= 256) { bc = b; break; }
        }
        s_bcut = bc;
    }
    __syncthreads();
    const int bcut = s_bcut;

    __shared__ unsigned rank_base[64], mask_lt[64], mask_eq[64];
    const int nw = (n_cand + 31) >> 5;
    for (int w = wid; w < nw; w += 8) {
        const int i = w * 32 + lane;
        const float v = (i < n_cand) ? d_sl_blk_vals[base_off + i] : -1e30f;
        const float d = u_max - v;
        const int b = (d <= 0.0f) ? 0 : ((d >= 31.875f) ? 255 : static_cast<int>(d * 8.0f));
        const unsigned lt = __ballot_sync(0xffffffffu, v > -1e20f && b < bcut);
        const unsigned eq = __ballot_sync(0xffffffffu, v > -1e20f && b == bcut);
        if (!lane) {
            mask_lt[w] = lt;
            mask_eq[w] = eq;
            rank_base[w] = __popc(lt) + (__popc(eq) << 16);
        }
    }
    __syncthreads();
    if (!wid) {
        unsigned carry = 0u;
#pragma unroll
        for (int a = 0; a < 64; a += 32) {
            const unsigned own = (a + lane < nw) ? rank_base[a + lane] : 0u;
            unsigned sum = own;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const unsigned prev = __shfl_up_sync(0xffffffffu, sum, off);
                if (lane >= off) sum += prev;
            }
            rank_base[a + lane] = carry + sum - own;
            carry += __shfl_sync(0xffffffffu, sum, 31);
        }
        if (!lane) {
            s_lt_cnt = static_cast<int>(carry & 65535u);
            s_eq_cnt = static_cast<int>(carry >> 16);
        }
    }
    __syncthreads();
    const int need_eq = max(0, 256 - min(256, s_lt_cnt));
    for (int w = wid; w < nw; w += 8) {
        const unsigned lt = mask_lt[w], eq = mask_eq[w], pre = rank_base[w];
        const unsigned bit = 1u << lane;
        if ((lt | eq) & bit) {
            const int pos = (lt & bit)
                ? static_cast<int>(pre & 65535u) + __popc(lt & (bit - 1u))
                : s_lt_cnt + static_cast<int>(pre >> 16) + __popc(eq & (bit - 1u));
            if (pos < 256) {
                const int64_t src = base_off + w * 32 + lane;
                s_sub256[pos]  = d_sl_blk_ids[src];
                s_uval256[pos] = d_sl_blk_vals[src];
            }
        }
    }
    const int n_filled = min(256, min(256, s_lt_cnt) + min(need_eq, s_eq_cnt));
    if (tid >= n_filled) { s_sub256[tid] = 0; s_uval256[tid] = -1e30f; }
    __syncthreads();

    float t_exp = (tid < n_filled) ? __expf(s_uval256[tid] - u_max) : 0.0f;
    t_exp = ds_warp_sum(t_exp);
    if (lane == 0) sw[wid] = t_exp;
    __syncthreads();
    float tail_sum0 = 0.0f;
    if (wid == 0) {
        float sm = (lane < 8) ? sw[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
        if (lane == 0) tail_sum0 = fmaxf(0.0f, u_tot_sum - sm);
    }

    __shared__ int32_t s_cand64_sub[64], s_sub32[32];
    __shared__ float s_cand64_uv[64], s_uval32[32], s_sw[8];
    __shared__ float s_slot_tail_max, s_slot_tail_sum;
    const int32_t my_sub = s_sub256[tid];
    float cur_uv = s_uval256[tid];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint64_t pk = thor_dspark_v27::v27_warp_max_u64(ds_pack_max_val_id(cur_uv, static_cast<uint32_t>(lane)));
        if (lane == static_cast<int>(pk & 0xFFFFFFFFull)) {
            s_cand64_sub[wid * 8 + k] = my_sub;
            s_cand64_uv[wid * 8 + k]  = cur_uv;
            cur_uv = -1e30f;
        }
    }
    const float rem_exp = ds_warp_sum((cur_uv > -1e20f) ? __expf(cur_uv - u_max) : 0.0f);
    if (lane == 0) s_sw[wid] = rem_exp;
    __syncthreads();

    if (wid == 0) {
        float v0 = s_cand64_uv[lane], v1 = s_cand64_uv[lane + 32];
        const int32_t id0 = s_cand64_sub[lane], id1 = s_cand64_sub[lane + 32];
        for (int k = 0; k < 32; ++k) {
            const bool pick1 = (v1 > v0);
            const uint64_t pk = thor_dspark_v27::v27_warp_max_u64(
                ds_pack_max_val_id(pick1 ? v1 : v0, static_cast<uint32_t>(pick1 ? (lane + 32) : lane)));
            const int win_idx = static_cast<int>(pk & 0xFFFFFFFFull);
            if (win_idx == lane) { s_sub32[k] = id0; s_uval32[k] = v0; v0 = -1e30f; }
            else if (win_idx == lane + 32) { s_sub32[k] = id1; s_uval32[k] = v1; v1 = -1e30f; }
        }
        const float sb_rem = ((v0 > -1e20f) ? __expf(v0 - u_max) : 0.0f)
                           + ((v1 > -1e20f) ? __expf(v1 - u_max) : 0.0f);
        const float sm = ds_warp_sum(sb_rem + ((lane < 8) ? s_sw[lane] : 0.0f));
        if (lane == 0) { s_slot_tail_max = u_max; s_slot_tail_sum = tail_sum0 + sm; }
        __syncwarp();
        slots[j].sub[lane]   = s_sub32[lane];
        slots[j].score[lane] = s_uval32[lane];
        if (!lane) { slots[j].mx = s_slot_tail_max; slots[j].tail = s_slot_tail_sum; }
    }
}

// Single-launch Batched WideEngram-56 + 32-candidate DP4A Markov decoder over V27DraftSlot (B = 1..32).
// Grid: (B, 1, 1), Block: 256. Zero CTA barriers inside Top-K/argmax; exact full-vocab tail normalization.
__global__ void __launch_bounds__(256)
tf_dspark16_v27_w82_markov_batch_k(
    const float* __restrict__ d_hp,
    const float* __restrict__ d_q34,
    const float* __restrict__ d_q56,
    const __nv_bfloat16* __restrict__ sel_pred_cb,
    const __nv_bfloat16* __restrict__ e3_0, const __nv_bfloat16* __restrict__ e3_1,
    const __nv_bfloat16* __restrict__ e4_0, const __nv_bfloat16* __restrict__ e4_1,
    const __nv_bfloat16* __restrict__ e5_0, const __nv_bfloat16* __restrict__ e5_1,
    const __nv_bfloat16* __restrict__ e6_0, const __nv_bfloat16* __restrict__ e6_1,
    const __nv_bfloat16* __restrict__ eng_k_proj,
    const __nv_bfloat16* __restrict__ eng_k_proj_56,
    float gate_scale, float gate_bias, float gate_scale_56, float gate_bias_56,
    int slots_34, int slots_56,
    const thor_dspark_v27::V27DraftSlot* __restrict__ slots,
    const int32_t* __restrict__ d_sub_ids,
    const int8_t*  __restrict__ sel_succ_i8,
    const float*   __restrict__ sel_succ_sc,
    const int32_t* __restrict__ d_hist_init,
    int32_t* __restrict__ d_hist_cur,
    uint32_t* __restrict__ d_draft_toks,
    float*    __restrict__ d_dr_conf_probs,
    const DsparkHeadLane* __restrict__ head_lanes,
    int B, int max_d, int j_start, int j_end, int V_sub, int mk_vocab,
    float solo_temp, int solo_top_k, float solo_top_p, uint64_t solo_seed, uint64_t solo_step_idx
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    const float temperature = head_lanes ? head_lanes[b].temp : solo_temp;
    const float inv_t       = (temperature > 0.0f) ? (1.0f / temperature) : 1.0f;
    const int   top_k       = head_lanes ? head_lanes[b].top_k : solo_top_k;
    const float top_p       = head_lanes ? head_lanes[b].top_p : solo_top_p;
    const uint64_t seed     = head_lanes ? head_lanes[b].seed : solo_seed;
    const uint64_t step_idx = head_lanes ? head_lanes[b].step_idx : solo_step_idx;
    const int depth_lim     = head_lanes ? min(j_end, head_lanes[b].depth) : j_end;

    __shared__ int32_t s_hist[5], s_full[32], s_top_id[16];
    __shared__ float s_e34[256], s_e56[256], s_k34[64], s_k56[64], s_sw[10], s_logits[32], s_top_lp[16], s_qf[16];
    __shared__ __align__(16) int8_t s_ei8[256];

    if (tid < 5) s_hist[tid] = (j_start == 0) ? d_hist_init[b * 5 + tid] : d_hist_cur[b * 5 + tid];
    __syncthreads();

    for (int j = j_start; j < depth_lim; ++j) {
        const int slot_idx = b * max_d + j;
        const float esc = thor_dspark_v27::v27_engram56_query_vec(
            d_hp + static_cast<int64_t>(slot_idx) * 256,
            d_q34 ? (d_q34 + static_cast<int64_t>(slot_idx) * 64) : nullptr,
            d_q56 ? (d_q56 + static_cast<int64_t>(slot_idx) * 64) : nullptr,
            sel_pred_cb, e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1,
            eng_k_proj, eng_k_proj_56, gate_scale, gate_bias, gate_scale_56, gate_bias_56,
            slots_34, slots_56, s_hist[0], s_hist[1], s_hist[2], s_hist[3], s_hist[4],
            tid, s_e34, s_e56, s_k34, s_k56, s_sw, s_ei8);

        const uint2 ev = reinterpret_cast<const uint2*>(s_ei8)[lane];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int c = wid + 8 * k;
            const int32_t sv = slots[slot_idx].sub[c];
            const float uval = slots[slot_idx].score[c];
            float sc = uval;
            if (sv >= 0 && sv < mk_vocab && uval > -1e20f) {
                const uint2 wv = reinterpret_cast<const uint2*>(sel_succ_i8 + static_cast<int64_t>(sv) * 256)[lane];
                int acc = __dp4a(static_cast<int>(wv.x), static_cast<int>(ev.x), 0);
                acc = __dp4a(static_cast<int>(wv.y), static_cast<int>(ev.y), acc);
                acc = __reduce_add_sync(0xffffffffu, acc);
                if (!lane) sc = fmaf(static_cast<float>(acc) * esc, sel_succ_sc[sv], uval);
            }
            if (!lane) {
                s_logits[c] = (uval > -1e20f) ? (sc * inv_t) : -1e30f;
                s_full[c]   = (sv >= 0 && sv < V_sub) ? d_sub_ids[sv] : 0;
            }
        }
        __syncthreads();

        if (!wid) {
            const float z = s_logits[lane];
            const int32_t tok = s_full[lane];
            const float mx0 = slots[slot_idx].mx * inv_t;
            const float mx = fmaxf(ds_warp_max(z), mx0);
            const float tail_mass = (temperature <= 0.0f) ? (slots[slot_idx].tail * __expf(mx0 - mx)) : 0.0f;
            const float mass = ds_warp_sum((z > -1e20f) ? __expf(z - mx) : 0.0f) + tail_mass;
            const float logp = z - mx - logf(fmaxf(mass, 1e-30f));

            if (temperature <= 0.0f) {
                const uint64_t pk = thor_dspark_v27::v27_warp_max_u64(ds_pack_max_val_id(z, static_cast<uint32_t>(lane)));
                const int win = static_cast<int>(pk & 0xFFFFFFFFull);
                const int32_t chosen_tok = __shfl_sync(0xffffffffu, tok, win);
                const float win_lp = __shfl_sync(0xffffffffu, logp, win);
                if (!lane) {
                    d_draft_toks[slot_idx] = static_cast<uint32_t>(chosen_tok);
                    if (d_dr_conf_probs) d_dr_conf_probs[slot_idx] = fminf(1.0f, fmaxf(1e-4f, __expf(win_lp)));
                    s_hist[0] = s_hist[1]; s_hist[1] = s_hist[2]; s_hist[2] = s_hist[3]; s_hist[3] = s_hist[4];
                    s_hist[4] = chosen_tok;
                }
            } else {
                float cur = z;
                for (int k = 0; k < 16; ++k) {
                    const uint64_t pk = thor_dspark_v27::v27_warp_max_u64(ds_pack_max_val_id(cur, static_cast<uint32_t>(lane)));
                    const int win = static_cast<int>(pk & 0xFFFFFFFFull);
                    if (lane == win) { s_top_id[k] = tok; s_top_lp[k] = logp; cur = -1e30f; }
                }
                __syncwarp();
                if (!lane) {
                    const int k_eff = (top_k > 0 && top_k < 16) ? top_k : 16;
                    float zf = 0.0f;
                    for (int k = 0; k < k_eff; ++k) { s_qf[k] = __expf(s_top_lp[k]); zf += s_qf[k]; }
                    const float inv_zf = (zf > 0.0f) ? (1.0f / zf) : (1.0f / static_cast<float>(k_eff));
                    float nuc = 0.0f; int ql = 0;
                    for (int k = 0; k < k_eff; ++k) {
                        s_qf[k] *= inv_zf; nuc += s_qf[k]; ql = k + 1;
                        if (top_p > 0.0f && top_p < 1.0f && nuc >= top_p) break;
                    }
                    const float inv_nuc = (nuc > 0.0f) ? (1.0f / nuc) : 1.0f;
                    const double u = ds_philox_u01_f64(seed, step_idx * 32ull + static_cast<uint64_t>(j), 0ull);
                    double cum = 0.0; int pick_q = ql - 1;
                    for (int k = 0; k < ql; ++k) { cum += static_cast<double>(s_qf[k] * inv_nuc); if (u <= cum) { pick_q = k; break; } }
                    const int32_t chosen_tok = s_top_id[pick_q];
                    float p_conf = fminf(1.0f, fmaxf(1e-4f, s_qf[pick_q] * inv_nuc));
                    if (temperature < 0.85f) {
                        const float alpha = temperature * (1.0f / 0.85f);
                        const float lp0 = s_top_lp[0]; float zc = 0.0f;
                        for (int k = 0; k < 16; ++k) zc += __expf((s_top_lp[k] - lp0) * alpha);
                        p_conf = __expf((s_top_lp[pick_q] - lp0) * alpha) / fmaxf(zc, 1e-12f);
                    }
                    d_draft_toks[slot_idx] = static_cast<uint32_t>(chosen_tok);
                    if (d_dr_conf_probs) d_dr_conf_probs[slot_idx] = fminf(1.0f, fmaxf(1e-4f, p_conf));
                    s_hist[0] = s_hist[1]; s_hist[1] = s_hist[2]; s_hist[2] = s_hist[3]; s_hist[3] = s_hist[4];
                    s_hist[4] = chosen_tok;
                }
            }
        }
        __syncthreads();
    }
    if (tid < 5) d_hist_cur[b * 5 + tid] = s_hist[tid];
}

} // extern "C"
