# Thor Forge V24 — Native Qwen4-35B-A3B (`sm_110a`) on Jetson AGX Thor

Native Zig + Blackwell CUDA (`sm_110a`) inference stack for **Qwen4-35B-A3B** on **NVIDIA Jetson AGX Thor (128 GB unified LPDDR5X)**, built on [ashhart/TensorFold](https://github.com/ashhart/TensorFold).

> **Upstream status:** We are upstreaming this stack cleanly one kernel PR at a time to `ashhart/TensorFold:main` (starting with [PR #10358](https://github.com/ashhart/TensorFold/pull/10358), opt-in bit-exact 262K sparse block-union pre-pass). This `feat/thor-v24` branch provides the full certified V24 Thor recipe and reproducible telemetry bundle right now while the upstream PR stack lands.

---

## Certified Benchmark Snapshot (Jetson AGX Thor, 128 GB Unified, 259.7 GB/s STREAM)

All numbers below are derived deterministically from raw 3-rep telemetry + `1 Hz` INA3221 rail logs by running `python3 docs/thor-v24-evidence/derive_v24_evidence.py` (bundle SHA-256 `446d6866e54a49fe`, base commit `f29da3c`).

### 1. Spanning Long-Context Cold Prefill & Warm Decode (`8K -> 1M`, Exact Lengths ±0.04%)

| Context Depth | Exact Tokens | Cold Prefill (TTFT tok/s) | Cold Prefill (Server tok/s) | Prefill Wall Time | Warm Decode (Code) | Warm Decode (Prose) |
|---:|---:|---:|---:|---:|---:|---:|
| **8K** | 8,191 | **15,292** | 15,427 | 0.54 s | 123.8 tok/s | 113.1 tok/s |
| **16K** | 16,377 | **16,267** | 16,393 | 1.01 s | 120.1 tok/s | 119.3 tok/s |
| **32K** | 32,776 | **16,730** | 16,842 | 1.96 s | 115.4 tok/s | 110.9 tok/s |
| **64K** | 65,542 | **16,565** | 16,662 | 3.96 s | 107.8 tok/s | 95.9 tok/s |
| **128K** | 131,079 | **16,314** | 16,400 | 8.03 s | 99.6 tok/s | 81.8 tok/s |
| **256K** | 262,145 | **15,595** | 15,693 | 16.81 s | 98.3 tok/s | 83.0 tok/s |
| **512K** | 524,281 | **14,531** | 14,623 | 36.08 s | 85.9 tok/s | 71.5 tok/s |
| **1M** | 1,000,007 | **12,723** | 12,872 | **78.6 s** | **56.6 tok/s** | **51.2 tok/s** |

### 2. Solo Decode, Multi-Agent Concurrency & Accuracy Gates

| Category | Thor Forge V24 (`W3_WIN`) | Notes |
|---|---:|---|
| **Code edit (384t warm)** | **427.9 tok/s** | `TPR 16.70`, `208.8 mJ/tok` wall |
| **Math & reasoning (384t)** | **217.9 tok/s** | `TPR 5.33`, `364.5 mJ/tok` wall |
| **Fresh code (512t)** | **186.1 tok/s** | `TPR 4.61`, `438.7 mJ/tok` wall |
| **Structured JSON (384t)** | **151.4 tok/s** | `TPR 3.59` (V25 target — see `V25_DECODE_SATURATION_ROADMAP.md`) |
| **Prose (384t warm / cold)** | **101.0 / 98.9 tok/s** | MoE Coupon-Collector optimal stopping (`M=3.07`, `738.0 mJ/tok`) |
| **`M=1` plain (no spec)** | **72.4 tok/s** (`13.81 ms/t`) | `58.5%` of `259.7 GB/s` STREAM (`123.8` physical floor) |
| **C32 (32 agents, 512t)** | **977.6 wall / 997.8 dec tok/s** | `93.2 mJ/tok` wall (`91.1 W`), `96/96` OK |
| **C128 (128 agents, 512t)** | **1,694.9 wall / 1,739.1 dec tok/s** | **`55.7 mJ/tok` wall (`94.5 W`) / `27.6 mJ/tok` GPU rail**, `256/256` OK, `0 OOM` |
| **Quality & Stability Gates** | **PASS** | `15/15 + 4K + b16` bit-exact (`M>=128` ref), `19/21` Hard-21, `6/6` 32K 2-hop NIAH, `3/3` 1M 1-hop NIAH (`1/3` 1M 2-hop), `7/7` Mia QC (`6/7` ABBA), **`0` `compute-sanitizer --tool memcheck` errors** (`M=1` & `C128`), `0/0` local/stack spills across all 20 NCU kernels |

---

## Quickstart on Jetson AGX Thor (`sm_110a`)

### Prerequisites
- Jetson AGX Thor (128 GB, JetPack / CUDA 13.x with `nvcc` supporting `-arch=sm_110a`)
- Zig `0.17.0` (`aarch64-linux`)
- Local Qwen4-35B-A3B NVFP4 checkpoint + DSpark/Head1b/PLE4 sidecar assets (`q4_ple_4bit_tp1.bin`, `vocab_q4_32768_hot.bin`)

### 1. Clone & Build Native Binary + `sm_110a` Fatbins
```bash
git clone -b feat/thor-v24 https://github.com/mcclanahanaman/TensorFold.git
cd TensorFold

# Build ReleaseFast native binary for Jetson AGX Thor (sm_110a)
zig build native -Doptimize=ReleaseFast -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=110 --prefix ./out-thor-v24
```
*(If you pre-compiled `sm_110a` fatbins into a directory, pass `-Dfatbins=/path/to/fatbins` instead of `-Dnvcc`.)*

### 2. Lock Clocks & Launch Server (Certified V24 Recipe)
```bash
# Optional: lock MAXN clocks for repeatable benchmark throughput
sudo jetson_clocks
sudo nvidia-smi -lgc 1575,1575

MODEL_DIR=/path/to/qwen4-35b-a3b-nvfp4 WEIGHTS_DIR=/path/to/thor-sidecar-assets FATBIN_DIR=./out-thor-v24/fatbin ./scripts/run_thor_v24.sh
```
For **1M-token context** (`--context 1048576 --parallel 1`):
```bash
MODEL_DIR=/path/to/qwen4-35b-a3b-nvfp4 WEIGHTS_DIR=/path/to/thor-sidecar-assets FATBIN_DIR=./out-thor-v24/fatbin CONTEXT=1048576 PARALLEL=1 PROMPT_CACHE_GIB=20 ATTN_BF16_KV=1048576 ./scripts/run_thor_v24.sh
```

### 3. Reproduce the Evidence Manifest Locally
```bash
python3 docs/thor-v24-evidence/derive_v24_evidence.py
```
See [`docs/thor-v24-evidence/README.md`](docs/thor-v24-evidence/README.md) for every formula, Gate-0 NCU table, `1 Hz` wall-power derivation, and [`docs/thor-v24-evidence/V25_DECODE_SATURATION_ROADMAP.md`](docs/thor-v24-evidence/V25_DECODE_SATURATION_ROADMAP.md) for the next ~20% decode + Structured JSON speculative decode sprint.
