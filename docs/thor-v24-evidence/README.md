# Thor Forge V24 (Wave3 + Stage 2) — reproducible evidence bundle

Commit `f29da3cef440117ca07c84d68296d1a2671d4071` · campaign `thor-forge-v24-decode-saturation` · pass `wave3` · win spec `cal_100` · status: **certified — Wave3 basic + Stage 2 (8K→1M, 1M NIAH, 512t C128, canonical parity)**.

Regenerate everything with:

```
py -3.12 -X utf8 docs\thor-v24-evidence\derive_v24_evidence.py
```

## Inputs (SHA-256)

| File | Bytes | SHA-256 | Role |
|---|---:|---|---|
| `raw/v24_wave3_results.json` | 182,645 | `c6612cb92cacb1bc…` | Thor Wave3 harness results (f29da3c) |
| `raw/v24_wave3_gate0_ncu.csv` | 59,365 | `3834a101a3853ba9…` | Nsight Compute per-kernel metrics, Wave3 decode (20 kernels) |
| `raw/power_windows_wave3.json` | 7,274 | `e73692c337c0b241…` | Benchmark power windows (t0/t1) |
| `raw/v_irred_exact.json` | 8,007 | `31e1e76895d39bdd…` | Irreducible byte-floor scenarios |
| `raw/v24_gate0_report.json` | 187,457 | `4f66d2515eee7a70…` | Gate-0 NCU/nsys forensics on V23-Final baseline (d78c045) |
| `raw/negative_results.jsonl` | 5,123 | `25785630aa6968f8…` | Rejected hypotheses log |
| `refs/aldrise_v8_reference.json` | 1,957 | `a767e690eaddccd9…` | External ALDRISE V8.1/V8.2 DGX Spark reference (transcribed, cited) |
| `refs/datacenter_energy_inputs.json` | 1,943 | `0030386520f38e1e…` | Vendor power specs for datacenter estimates (cited) |
| `raw/v24_stage2_1m_results.json` | 67,699 | `77897bce786effa9…` | Stage 2: canonical M>=128 parity, 512t C32/C128, 8K->1M sweep, 1M NIAH (f29da3c) |
| `raw/arm0_plain_ref_m128.json` | 2,493 | `ccfae9a7298e9c0c…` | Stage 2: plain-decode reference hashes after M>=128 warmup |
| `raw/power_windows_stage2.json` | 6,237 | `01d2cd1749c985f9…` | Stage 2 benchmark power windows (t0/t1, tok/s) |
| `raw/rails_stage2_1hz.csv` | 211,372 | `83429874d5453f90…` | Stage 2 1 Hz INA3221 rails (vin_mw wall, vdd_gpu_mw GPU) |
| `raw/telem_stage2_1hz.csv` | 114,938 | `176acf0fc1a143d7…` | Stage 2 1 Hz thermal/clock telemetry |

Bundle hash (sha256 of the sorted input hashes): `446d6866e54a49fe245b2f2ee363c35a9c32227b9c3f1e300f6c669f4decc291`

## Equations

- **energy**: `mJ/tok = P_wall_W * 1000 / wall_tok_s (1 Hz INA3221 wall rail averaged over each benchmark window)`
- **e_uniq**: `E_uniq(M) = 256 * (1 - (248/256)^M)`
- **v_irred**: `V_irred = static + E_uniq(M)*MB_per_expert + S*GDN_state + S*KV(ctx) + head_base + head_per_row*M`
- **t_floor**: `t_floor_ms = V_irred_MB / 259.7 GB/s (STREAM triad)`
- **eta**: `eta_STREAM = t_floor / t_measured = B_prod / 259.7`
- **alpha**: `alpha_read = DRAM read bytes / V_irred bytes over NCU-covered launches`
- **datacenter**: `E = P_share_W * PUE * 1000 / R_tok_s; P_share = system_max_W / GPUs * utilisation[0.8..1.0]`

## Headline numbers (all derived)

| Metric | Value | Source |
|---|---:|---|
| M=1 plain decode | 72.41 tok/s (13.81 ms/tok) | p1_0_m1.short_m1 |
| η_STREAM, M=1 short | 58.5% (B_prod 152.0 GB/s) | V_irred / t_measured |
| Prose / code_fresh / code_edit / math / JSON | 101.02 / 186.07 / 427.87 / 217.93 / 151.4 tok/s | p2a_canonical |
| 32K prefill | 16,303.6 tok/s (pt 31,947) | warm_32k_qsa TTFT |
| Prefill '32K' (pt 50,702) | 14,795.5 tok/s (peak 16,429.2) | p2a_canonical.cold_prefill.32k |
| Prefill '64K' (pt 101,480) | 16,211.5 tok/s (peak 16,300.8) | p2a_canonical.cold_prefill.64k |
| C8 | 317.34 wall / 350.33 decode tok/s · 276.6 mJ/tok · 8/8 | p2b_conc |
| C32 | 710.91 wall / 831.4 decode tok/s · 127.2 mJ/tok · 32/32 | p2b_conc |
| C64 | 977.39 wall / 1,197.42 decode tok/s · 90.1 mJ/tok · 64/64 | p2b_conc |
| C128 | 1,113.79 wall / 1,421.74 decode tok/s · 81.2 mJ/tok · 128/128 | p2b_conc |
| Hard-21 | 19/21 | p2a_canonical.hard21 |
| NIAH 32K two-hop | 6/6 | p2a_canonical |
| Mia-7 QC / ABBA | 7/7 / 6/7 | p2a_canonical |
| Parity: M=1 plain / P1.2 screen / canonical | 5/5+5/5+4K / 15/15 / 3/15 | see warnings |
| Peak GPU temperature | 77.9 °C | telemetry_summary |

## Stage 2 (same commit)

- **Canonical spec-decode parity: 15/15** (c1_pre 5/5, c8 5/5, c1_post 5/5), long4k True, b16 16/16, all_pass **True** vs `m128_warmup:stage2_m128_warmup_fixed_v1` (warmup pt 784; reference hashes verified: True). Plain-server self-check across cache states: 11/15.
- 1M NIAH: 1-hop 3/3 at 999,932 tokens; 2-hop 1/3.
- Peaks: 180.58 W wall, 76.94 W GPU, 92.6 °C (CSV max 92.6 °C over 1,790 rail rows).

| Run | Wall tok/s | Decode tok/s | Wall W (rails) | mJ/tok wall / GPU | OK |
|---|---:|---:|---:|---:|---|
| C32 · 512t ×3 | 977.56 | 997.78 | 91.12 | 93.21 / 43.98 | 96/96 |
| C128 · 512t ×2 | 1,694.94 | 1,739.09 | 94.48 | 55.74 / 27.56 | 256/256 |

| Depth | Prompt tokens | Prefill tok/s (TTFT) | vs ALDRISE | Decode code / prose tok/s |
|---|---:|---:|---:|---:|
| 8K | 8,191 | 15,291.8 | +1.2% vs 15,115 (V8.1) | 123.83 / 113.06 |
| 16K | 16,377 | 16,266.7 | — | 120.06 / 119.31 |
| 32K | 32,776 | 16,730.1 | +6.8% vs 15,663 (V8.1) | 115.39 / 110.94 |
| 64K | 65,542 | 16,564.8 | +4.7% vs 15,828 (V8.2) | 107.82 / 95.93 |
| 128K | 131,079 | 16,314.3 | +4.6% vs 15,594 (V8.2) | 99.63 / 81.83 |
| 256K | 262,145 | 15,595.0 | +3.6% vs 15,059 (V8.2) | 98.31 / 82.96 † |
| 512K | 524,281 | 14,531.0 | — | 85.89 / 71.47 † |
| 1M | 1,000,007 | 12,723.5 | +10.1% vs 11,555 (V8.2) | 56.55 / 51.21 † |

† at least one decode rep took a partial prefix-cache miss; its power window blends re-prefill, so no decode mJ/tok is reported.

## First-principles ceiling

- V_irred(M=1) = 2,098.67 MB → t_floor = 8.081 ms at 259.7 GB/s → **123.75 tok/s** plain ceiling (95.1% of the 273 GB/s spec).
- Component model reproduces all 14 scenarios in `v_irred_exact.json` within 0.0018% (MB/expert 70.7788, head 0.5243 MB/row).
- α (Gate-0 NCU, V23 baseline wt-v23-final (d78c045)): read 1.02, write 0.0124, mem 1.032 over 1822.2 MB covered; weighted TFU 5.11%.
- Prose gap: ALDRISE 134.7 vs Thor 101.02 tok/s (×1.333). Pure-NVFP4 static weights (1083.79 MB vs 1380.48 MB) would cut prose bytes ×1.102; the remaining ×1.21 is kernel efficiency (prose η_STREAM 63.4%).

| Workload | V_irred MB | t_floor ms | t_meas ms | η_STREAM |
|---|---:|---:|---:|---:|
| Solo decode · short (M=1) | 2,098.67 | 8.081 | 13.81 | 58.5% |
| Solo decode · 32K warm (M=1) | 2,129.96 | 8.202 | 14.76 | 55.6% |
| C8 multi-agent decode | 15,002.69 | 57.769 | 52.634 | 109.8% ⚠ uniform bound invalid |
| C32 multi-agent decode | 21,980.62 | 84.639 | 88.896 | 95.2% |
| C64 multi-agent decode | 24,340.41 | 93.725 | 121.803 | 76.9% |
| C128 multi-agent decode | 28,885.23 | 111.225 | 216.96 | 51.3% |

## Datacenter estimates (not measured)

| Row | P_share W | E mJ/tok | implied R tok/s/GPU | × Thor C128 | Citation |
|---|---|---|---|---|---|
| 1x H100 / H200 server share | 1020–1275 | 180–340 | 3,000–7,083 | 3.23–6.1× | https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html (System power usage: 10.2 kW max) |
| 1x B200 / GB200 server share | 1430–1788 | 100–225 | 6,356–17,875 | 1.79–4.04× | https://www.nvidia.com/en-us/data-center/dgx-b200/ (System power usage: ~14.3 kW max) |
| GB200 NVL72 rack batch farm | 1467–1833 | 25–60 | 24,444–73,333 | 0.45–1.08× | https://www.nvidia.com/en-us/data-center/gb200-nvl72/ (~120 kW nominal; 132 kW partner max-design figure, HPE/Supermicro) |

## ALDRISE V8.2 reference (external)

Sources: https://aldrise.com/releases/v8-2/ and https://aldrise.com/releases/v8-1/ — transcribed in `refs/aldrise_v8_reference.json`; re-verify against the release pages before publication.

## Warnings

- Plain-decode server self-check 11/15 (c1_pre 1/5): plain outputs depend on prefix-cache state (cold vs warm); bit-exactness is defined against the M>=128-warmed plain reference.
- Stage 2 C32 512t: 2 prefill splits on cold round 1 (lanes [7, 22, 32, 32])
- Stage 2 decode windows blended with partial re-prefill (energy not reported): 256K code, 256K prose, 512K code, 512K prose, 1M code, 1M prose
- cold_prefill '32k' label has prompt_tokens=50702; plotted at its true length
- cold_prefill '64k' label has prompt_tokens=101480; plotted at its true length
- Mia-7 ABBA variant 6/7 (QC variant 7/7)
- c8: eta 109.8% > 100% under uniform routing -> real expert reuse; uniform E_uniq floor overstates bytes. Excluded from ceiling chart.

Negative results logged: 15 ({'pass1': 8, 'wave2': 4, 'wave3': 3}).
