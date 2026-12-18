# Thor Forge V25: Decode Saturation & Structured-JSON Speculative Decode Roadmap

**Kickoff:** Sat 2026-12-19, 17:00 EST, right after the Gemini quota reset at **16:51:56 EST (21:51:56Z)**.
**Baseline:** `wt-v24-wave3` @ `f29da3c`, win spec `cal_100`, win env from `raw/v24_wave3_results.json:win_env`
(`HEAD1B_V2=1, DSPARK24=1, SLOT_SAM_AUTO=1, DSPARK24_ALL_GRAPH=1, MOE_OPT_STOP=1, MOE_STOP_TAU=1.00, …`).
**Evidence:** `raw/v24_wave3_gate0_ncu.csv` (20 kernels, Wave-3 decode),
`thor:~/thor-sparkbench/v24-decode-saturation/v24_wave2_results.json` (`diag_nsys_m1`, `diag_nsys_full`),
`raw/v24_wave3_results.json` (`p1_1_moe_off`, `p1_2_screen`, `p2a_canonical`), `raw/v_irred_exact.json`,
`refs/aldrise_v8_reference.json`.

> Rule carried over from V24: every lever starts **default-OFF**, gets a bit-exact screen (`P1.2` 15/15 plus M=1 plain 5/5+5/5+long4k),
> and goes into `raw/negative_results.jsonl` if it fails. The canonical-parity 3/15 warning from V24 is still open and is **Gate 0 of V25**.

---

## 0. Where the time goes (M=1 plain, nsys `diag_nsys_m1.short_decode`, 28 steps)

| Bucket | ms/round | % of wall | Notes |
|---|---:|---:|---|
| Wall | **15.34** | 100% | (wave3 harness: 13.81 ms/tok = 72.41 tok/s) |
| GPU busy | 13.84 | 90.2% | sum-of-kernels 16.11 ms, 2.28 ms stream overlap |
| **CPU_Sync_Launch_Gap** | **1.50** | **9.8%** | 1.74 ms of eager (non-graph) kernels per round |
| `tf_qmmf::qmmf_kernel<2,16,64,1,4,4,0,0,0>` | **3.38** | 22.0% (24.4% of GPU busy) | 144 calls/round, ~23.5 µs/call |
| `tf_thor_up16_nat` | 2.45 | 16.0% | 40 calls |
| `tf_qmmf_rht4_16_bf16` | 1.87 | 12.2% | 27 calls |
| `tf_thor_down16_nat` | 1.11 | 7.2% | 40 calls |
| `tf_thor_head1b_stage1_m1_v24v2_k` | 0.77 | 5.0% | 1 call |

Speculative mode (`diag_nsys_full.short_decode`, M=4..8): wall **26.93 ms/round**, CPU gap **2.29 ms**, and **9.06 ms of eager kernels per round**
(vs 1.74 ms at M=1). `up16_nat` grows to 5.64 ms and `down16_nat` to 2.96 ms. `DSpark_Draft` takes 2.99 ms (11.1%).

**First-principles ceiling (README):** V_irred(M=1) = 2,098.67 MB, so t_floor = 8.081 ms at 259.7 GB/s STREAM, i.e. **123.75 tok/s**.
Measured is 13.81 ms (η_STREAM 58.5%). Prose η is 63.4%. After the byte cut, the remaining **×1.21 is kernel efficiency**. Closing it is Track A.

---

## Track A: Close the ×1.21 kernel-efficiency gap (M=1 and M=4..8)

All numbers are Wave-3 NCU (`v24_wave3_gate0_ncu.csv`) unless noted. Thor has 20 SMs. STREAM = 259.7 GB/s.

| # | Target | Evidence | Hypothesis | Lever (default-OFF flag) | Est. save (M=1) |
|---|---|---|---|---|---|
| A1 | `qmmf_kernel<2,16,64>` | 117 GB/s (45% STREAM), grid 128×128 thr, SM 19.9%, warps-active 50.8%, 58 regs, 20.1 µs/launch | Latency-bound: launches are too small to fill 20 SMs, and the K-loop has too few bytes in flight per SM | Split-K / stream-K (`2,16,64` → 2–4 K-splits with a deterministic fixed-order reduce). 2-stage `cp.async` double buffer. Fuse adjacent same-input projections (batch the 144 calls into ~48 grouped launches). Target ≥200 GB/s | **−1.4 to −1.6 ms** |
| A2 | `tf_thor_up16_nat` | 182 GB/s, grid **20×864** (exactly 1 CTA/SM), warps-active 55.9%, SM 32.4%, 104.6 µs | One fat CTA per SM, no latency hiding across CTAs. The tail SM sets the time | 2 CTAs/SM (432 thr, ≤64 regs), or a 40-CTA persistent split with a fixed expert→CTA map (bit-exact order). Prefetch the next expert's tile during the SwiGLU epilogue. Target ≥230 GB/s | −0.5 ms (M=1), −1.2 ms (M=4..8) |
| A3 | `tf_thor_down16_nat` | **131 GB/s**, grid 20×864, 57 regs, SM 27.1%, 75.8 µs | Same 1-CTA/SM shape, plus the row-wise reduce serialises | Same reshape as A2, plus a warp-specialised producer/consumer. Target ≥230 GB/s | −0.48 ms (M=1), −1.3 ms (M=4..8) |
| A4 | `tf_thor_head1b_stage1_m1_v24v2_k` | 780 µs vs 324 µs STREAM floor (108 GB/s), **SM 85.3% (ALU-bound)**, 64 regs, grid 240 | Unpack/dequant ALU work, not bytes, is the limit | Move 1-bit/3-bit unpack to `prmt`/LOP3 LUT decode (2–3× fewer ALU ops per byte). Hoist per-group scale multiplies out of the inner loop. Optional half2 accumulate on the coarse screen only (the exact BF16 top-128 refine is unchanged, so output stays bit-exact). Target ≤450 µs | −0.3 to −0.4 ms |
| A5 | **CPU_Sync_Launch_Gap** | 1.50 ms M=1 / **2.29 ms** spec; eager kernels 1.74 ms (M=1) / **9.06 ms** (spec) | Spec rounds leave a large eager island (DSpark draft + verify glue) outside the CUDA graph, plus host sync on accept/rollback | Capture the whole spec round (draft→verify→accept) in a graph per M-bucket. Device-side accept-length writeback with a conditional graph node or `cudaGraphExecUpdate` instead of host sync. Kill remaining `cudaStreamSynchronize` on the hot path | −1.2 ms (M=1), −2.0 ms (spec) |
| A6 | Pure **NVFP4** static dense weights | 1,083.79 MB vs V23 MXFP8 1,380.48 MB (README) | Bytes: V_irred(M=1) 2,098.67 → 1,801.98 MB | `TF_THOR_DENSE_ALL_NVFP4=1` exists in wave3. Run a quality gate (Short dNLL, Hard-21, NIAH, Mia-7) before claiming it | Ceiling **123.75 → 144.1 tok/s** (×1.10 ceiling lift; ~−0.8 ms measured at current η) |

**A-track target:** M=1 13.81 → **~9.5–10.0 ms/tok (100–105 tok/s)**, and prose 101 → **~125–134 tok/s** (ALDRISE V8.2 prose: 134.7).
After A6 the ceiling is 144.1 tok/s, so the post-V25 η target is ≥70%.

**A-track order (largest, lowest-risk first):** A5 (no numerics change) → A1 → A2/A3 (shared reshape) → A4 → A6 (quality gate).
Re-run `ncu` on the same 20-kernel set and `nsys` M=1 plus full after each one, and append the results to the evidence bundle.

---

## Track B: Structured-JSON speculative decode (Thor 151.4 / 167.1 vs ALDRISE V8.1 412.7 tok/s, 2.7× gap)

### B.0 What the numbers already prove

| Run | decode tok/s | TPR | mean M | drafted / accepted / rounds | ms/round | accept rate |
|---|---:|---:|---:|---|---:|---:|
| `p1_1_moe_off` | 144.85 | **3.589** | 7.27 | 671 / 276 / 107 | 24.71 | 41.1% |
| `p2a_canonical` (opt-stop on) | **151.40** | **3.589** | **6.20** | 556 / 276 / 107 | 23.64 | 49.6% |
| `p1_2_screen.cal_100` | **167.07** (max 167.19) | 3.918 | 5.71 | 462 / 285 / 98 | 23.39 | 61.7% |
| `p1_2_screen.cal_080` | 168.41 | 4.042 | 6.18 | 492 / 288 / 95 | 23.94 | 58.5% |

1. **Acceptance is the problem, not verify cost.** `MOE_OPT_STOP` cut 115 drafted tokens (−17%) and lost **0** accepted (276 → 276).
   The rejected mass sits entirely in the draft tail. A round costs ~23.6 ms. To reach 412.7 tok/s at that cost you need **TPR ≈ 9.8**.
   At M≈16, with verify cost ~27–30 ms, you need **TPR ≈ 11–12.5**. That matches the `~12–15` regime ALDRISE implies.
2. Thor's other categories show the drafter can do it: code_edit TPR **16.7**, math 5.73, code_fresh 4.88, prose 2.05. JSON (3.59) behaves like prose.

### B.1 Ranked hypotheses (each has a diagnostic before any code)

| # | Hypothesis | Evidence in tree | Diagnostic (read-only / harness-only) | Fix (default-OFF) |
|---|---|---|---|---|
| **H1** | **DSpark-24 domain classifier routes JSON to the prose pool.** `PoolDomain` = {deep, think, webpy, go}, with no structured pool. `classifyPromptIds` returns `.think` when no cpp/py/web IDs hit or on ties (`cuda_dspark16.zig:562-579`) | JSON TPR 3.59 sits close to prose 2.05. The 168-token JSON prompt is mostly natural-language instructions | Log the chosen domain per request. A/B `TF_THOR_V19_DSPARK24_FORCE_DOMAIN={think,webpy,deep}` on the 5 JSON prompts and record TPR per domain | Add a `json` token-ID set (`{ } [ ] : , "` plus key-quote tokens) and route to `webpy` (closest JSON-heavy pool) when the JSON score dominates. Later, train or ship a structured pool |
| **H2** | **Slot-SAM has almost nothing to copy from.** `SLOT_SAM_AUTO=1` lowers `min_prompt` 512→64, so SAM is *allowed* (`slot_sam.zig:1193` test uses 168 tokens), but a 168-token prompt plus a static corpus contains few of the output's JSON keys and punctuation runs | Accepted/round 2.58 drafted tokens. JSON keys repeat *within the output*, which SAM should exploit once the suffix automaton includes generated tokens | Count SAM proposals vs DSpark proposals per round, SAM match lengths, and graft acceptance on JSON. Check whether generated tokens are appended to the SAM index each round (`proposer.zig`) | Online self-SAM over the generated output (JSON keys, `",\n  "` runs), with `SAM_GRAFT_MIN_MATCH` 2–3 for structured mode. Schema-key trie grafting: once a key appears, propose the full `"key": ` and closing punctuation as a deterministic branch |
| **H3** | **Draft-length / tree-shape cap.** M=6.20 (5.2 drafted per round) is far below block size 24. `MOE_OPT_STOP`'s coupon-collector threshold was tuned on prose/code MoE-expert cost, and JSON punctuation tokens are near-deterministic | Accept rate rises 41→62% as M falls, so the tree is wide and shallow where JSON needs narrow and deep | Sweep `TF_THOR_V19_DSPARK24_MAX_DEPTH`, `TF_THOR_V19_TREE_M`, and `TF_THOR_V24_MOE_STOP_TAU={0.8,1.0,1.25,1.5}` on JSON only. Plot TPR vs ms/round | Per-domain τ and depth. In structured mode, use a chain (depth 12–16, width 1–2) instead of a 16-node bushy tree |
| **H4** | **Structured-output tokenization.** Whitespace/indent tokens (`\n  `, `": "`) split differently in the draft vocab (98,304 shortlist) vs the target vocab, so drafts mismatch on formatting tokens | `draft_vocab_size=98304`, `TF_THOR_V19_DSPARK_SHORTLIST=256` | Histogram rejected positions by token class (punct / whitespace / key / value) | Make sure JSON punctuation and indent tokens are in the always-on shortlist. Add a deterministic formatter branch |
| **H5** | **Warm-prefix effects.** `cached_tokens=163/168`. The sink and warm-latch path (`FIX_WARM_SINK`, `cuda_dspark16.zig:1163`) mentions structured_json explicitly | — | Compare cold-vs-warm JSON TPR | Fix the latch if cold JSON TPR > warm |

**B-track target:** JSON TPR 3.6 → **≥8** (V25 exit), with ≥10 as the stretch goal. That works out to **≥320 tok/s**, or ≥400 tok/s with the Track A/A5 round-cost cuts.
The parity gate is unchanged: JSON greedy output sha16 must equal plain (`717c598b6c666a31`).

---

## V25 sprint plan (Sat 17:00 EST onward)

1. **Gate 0 (30 min):** reconcile the canonical-parity 3/15 vs screen 15/15 discrepancy, then re-baseline `cal_100` on `f29da3c` (same harness, 3 reps).
2. **B diagnostics first (≈1 h, no kernel edits):** H1 FORCE_DOMAIN A/B, H3 τ/depth sweep, and H2/H4 per-round SAM and rejection logging on the JSON set. These need only env flags and logging. Pick the winning combo.
3. **A5 graph-capture of the spec round:** removes 2.3 ms of gap and much of the 9.1 ms eager island. Bit-exact by construction.
4. **A1 qmmf split-K**, then **A2/A3 up/down reshape**, then **A4 head1b ALU**. Run NCU and nsys after each one.
5. **A6 NVFP4 dense:** quality gate (dNLL, Hard-21, NIAH 6/6, Mia-7), and only then publish the 144.1 tok/s ceiling.
6. Update `derive_v24_evidence.py` into a V25 bundle and append rejected levers to `negative_results.jsonl`.

## Upstreaming constraint (applies to all V25 code)

Every V25 lever must be written so it can go upstream to `ashhart/TensorFold` as a small PR. Ash's four #9884 gates:
≤600 lines per code file, env reads only through `platform/environment.zig` with names in `docs/environment-names/runtime-*.md`,
0 edits to `gradient-serving.tsv`-pinned files, and default-OFF bit-exact. See `V25_UPSTREAM_PR_STACK_PLAN.md` in this folder.
