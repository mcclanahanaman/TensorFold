"""Deterministic evidence derivation for Thor Forge V24-Wave3 (basic certification, commit f29da3c).

Reads ONLY the files below, checksums them, applies the documented equations, and writes
`v24_evidence_manifest.json` plus `README.md` next to this script. Graphics generators must read
numbers from the manifest — never type them by hand.

Inputs
  raw/v24_wave3_results.json     Thor Wave3 harness output (3-rep medians, quality gates, conc, telemetry windows)
  raw/v24_wave3_gate0_ncu.csv    Nsight Compute, 20 decode kernels on the Wave3 build (per-kernel DRAM bytes, time)
  raw/power_windows_wave3.json   Benchmark windows (t0/t1) used for the 1 Hz INA3221 wall-power averages
  raw/v_irred_exact.json         Irreducible byte floor per scenario (component model)
  raw/v24_gate0_report.json      Gate-0 forensics on the V23-Final baseline (d78c045): NCU alpha/TFU, nsys kernels/step
  raw/negative_results.jsonl     Rejected hypotheses (kept for honesty; counted in the manifest)
  refs/aldrise_v8_reference.json External ALDRISE V8.1/V8.2 (DGX Spark) reference numbers + source URLs
  refs/datacenter_energy_inputs.json  Vendor power specs + envelope for datacenter ESTIMATES

Equations (all units explicit)
  mJ/tok          = P_wall_W * 1000 / wall_tok_s                       (1 Hz INA3221 wall rail, per window)
  E_uniq(M)       = 256 * (1 - (248/256)^M)                            (uniform top-8-of-256 coupon collector)
  V_irred(M,S,c)  = static + E_uniq(M)*MB_per_expert + S*GDN_state + S*KV(c) + head_base + head_per_row*M   [MB]
  t_floor         = V_irred_MB / 259.7 GB/s                            [ms]  (STREAM triad, same board)
  ceiling tok/s   = 1000 / t_floor   (M=1: one token per full weight pass)
  B_prod          = V_irred_MB / t_measured_ms                         [GB/s]
  eta_STREAM      = B_prod / 259.7 = t_floor / t_measured
  alpha_read      = DRAM bytes read / V_irred bytes (NCU-covered launches); alpha_write likewise
  DC estimate     = P_share_W * PUE * 1000 / R_tok_s    -> implied R = P_share_W * 1000 / E_mJ

Usage:  py -3.12 -X utf8 derive_v24_evidence.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "raw"
REFS = HERE / "refs"
MANIFEST = HERE / "v24_evidence_manifest.json"
README = HERE / "README.md"

INPUTS = {
    "raw/v24_wave3_results.json": "Thor Wave3 harness results (f29da3c)",
    "raw/v24_wave3_gate0_ncu.csv": "Nsight Compute per-kernel metrics, Wave3 decode (20 kernels)",
    "raw/power_windows_wave3.json": "Benchmark power windows (t0/t1)",
    "raw/v_irred_exact.json": "Irreducible byte-floor scenarios",
    "raw/v24_gate0_report.json": "Gate-0 NCU/nsys forensics on V23-Final baseline (d78c045)",
    "raw/negative_results.jsonl": "Rejected hypotheses log",
    "refs/aldrise_v8_reference.json": "External ALDRISE V8.1/V8.2 DGX Spark reference (transcribed, cited)",
    "refs/datacenter_energy_inputs.json": "Vendor power specs for datacenter estimates (cited)",
    "raw/v24_stage2_1m_results.json": "Stage 2: canonical M>=128 parity, 512t C32/C128, 8K->1M sweep, 1M NIAH (f29da3c)",
    "raw/arm0_plain_ref_m128.json": "Stage 2: plain-decode reference hashes after M>=128 warmup",
    "raw/power_windows_stage2.json": "Stage 2 benchmark power windows (t0/t1, tok/s)",
    "raw/rails_stage2_1hz.csv": "Stage 2 1 Hz INA3221 rails (vin_mw wall, vdd_gpu_mw GPU)",
    "raw/telem_stage2_1hz.csv": "Stage 2 1 Hz thermal/clock telemetry",
}
N_EXPERTS, TOP_K = 256, 8
SECTOR_BYTES = 32


def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def e_uniq(m: float) -> float:
    return N_EXPERTS * (1.0 - ((N_EXPERTS - TOP_K) / N_EXPERTS) ** m)


def r(x: float, n: int = 2) -> float:
    return round(float(x), n)


def derive_stage2(res: dict, ald: dict, warnings: list[str]) -> dict:
    """Stage 2 (same commit): canonical parity vs an M>=128-warmed plain reference, apples-to-apples 512-token
    C32/C128, exact-length 8K->1M cold prefill + warm decode, 1M NIAH. Wall/GPU power is recomputed from the raw
    1 Hz rails CSV over each power window and cross-checked against the harness averages."""
    s2 = json.loads((RAW / "v24_stage2_1m_results.json").read_text(encoding="utf-8"))
    pw2 = json.loads((RAW / "power_windows_stage2.json").read_text(encoding="utf-8"))
    ref = json.loads((RAW / "arm0_plain_ref_m128.json").read_text(encoding="utf-8"))
    rails = list(csv.DictReader((RAW / "rails_stage2_1hz.csv").open(encoding="utf-8")))
    telem = list(csv.DictReader((RAW / "telem_stage2_1hz.csv").open(encoding="utf-8")))
    tw2 = s2["telemetry_summary"]["windows"]
    if s2["commit_sha"] != res["commit_sha"]:
        warnings.append(f"Stage 2 commit {s2['commit_sha'][:7]} != Wave3 commit {res['commit_sha'][:7]}")

    def rails_energy(key: str, tok_s: float) -> dict:
        t0, t1 = pw2[key]["t0"], pw2[key]["t1"]
        sel = [row for row in rails if t0 <= float(row["timestamp_epoch"]) <= t1]
        wall = sum(float(x["vin_mw"]) for x in sel) / len(sel) / 1000.0
        gpu = sum(float(x["vdd_gpu_mw"]) for x in sel) / len(sel) / 1000.0
        h = tw2.get(key, {})
        if h and (abs(wall - h["wall_w_avg"]) > 0.02 * h["wall_w_avg"] or abs(gpu - h["gpu_w_avg"]) > 0.02 * h["gpu_w_avg"]):
            warnings.append(f"{key}: rails recompute {wall:.2f}/{gpu:.2f} W vs harness {h['wall_w_avg']}/{h['gpu_w_avg']} W")
        return {"window": key, "samples_1hz": len(sel), "window_s": pw2[key]["dur_s"], "wall_w_avg": r(wall, 2), "gpu_w_avg": r(gpu, 2),
                "mj_per_tok": r(wall * 1000.0 / tok_s, 2), "gpu_mj_per_tok": r(gpu * 1000.0 / tok_s, 2),
                "max_gpu_c": h.get("max_gpu_c"), "recomputed_from": "raw/rails_stage2_1hz.csv"}

    # canonical parity vs M>=128 reference (hashes cross-checked against the reference file itself)
    par = s2["phase_a_w3"]["parity"]
    ref_ok = all(par["c1_pre"]["details"][k]["ref"] == ref["cold"][k]["sha16"] for k in par["c1_pre"]["details"])
    if not ref_ok:
        warnings.append("Stage 2 parity refs do not match arm0_plain_ref_m128.json hashes")
    selfp = s2["phase_a_plain"]["plain_self_parity"]
    parity = {"total": par["total"], "c1_pre": par["c1_pre"]["matches"], "c8": par["c8"], "c1_post": par["c1_post"]["matches"],
              "long4k_equal": par["long4k_3156"]["equal"], "b16_warm_ok": par["b16_warm_ok"], "all_pass": par["all_pass"],
              "reference": ref.get("provenance"), "reference_warmup_pt": ref.get("warmup_pt"), "reference_hashes_verified": ref_ok,
              "plain_server_self_check": selfp["total"], "source": "v24_stage2_1m_results.phase_a_w3.parity"}
    if selfp.get("all_pass") is False:
        warnings.append(f"Plain-decode server self-check {selfp['total']} (c1_pre {selfp['c1_pre']['matches']}): plain outputs depend on "
                        "prefix-cache state (cold vs warm); bit-exactness is defined against the M>=128-warmed plain reference.")

    conc512 = {}
    for k, key in (("C32", "stage2_c32_512t"), ("C128", "stage2_c128_512t")):
        cb = s2["phase_b_p64" if k == "C32" else "phase_b_p128"][k]
        wt = cb["agg_wall_tok_s"]["median"]
        conc512[k] = {"streams": pw2[key]["level"], "output_tokens": pw2[key]["output_tokens"], "rounds": pw2[key]["rounds"],
                      "ok": cb["ok_streams"], "wall_tok_s": wt, "wall_tok_s_samples": cb["agg_wall_tok_s"]["samples"],
                      "decode_tok_s": cb["agg_decode_tok_s"]["median"], "per_stream_tok_s": cb["per_stream_tok_s"]["median"],
                      "ttft_p50_ms": cb["ttft_p50_ms"], "ttft_p95_ms": cb["ttft_p95_ms"],
                      "oom_hits": cb.get("oom_hits"), "trimmed_max": cb.get("trimmed_max"),
                      "splits_detected": cb.get("split_check", {}).get("splits_detected"),
                      "energy": rails_energy(key, wt), "source": f"v24_stage2_1m_results.phase_b.{k}"}
        if cb.get("split_check", {}).get("zero_splits_pass") is False:
            warnings.append(f"Stage 2 {k} 512t: {cb['split_check']['splits_detected']} prefill splits on cold round 1 "
                            f"(lanes {cb['split_check']['lane_counts']})")

    ald_pf = {p["ctx_label"]: p for p in ald["prefill_tok_s"]}
    sweep = []
    for lab, dv in s2["phase_c_sweep"]["depths"].items():
        cp, wd = dv["cold_prefill"], dv["warm_decode"]
        L = lab.upper()
        e = {"label": L, "target_tokens": dv["target_tokens"], "prompt_tokens": cp["pt_median"],
             "token_err_pct": r((cp["pt_median"] / dv["target_tokens"] - 1) * 100, 3), "cached_max": cp["ca_max"],
             "prefill_ttft_ms": cp["ttft_ms_median"], "prefill_tok_s": cp["ttft_tok_s_median"], "prefill_srv_tok_s": cp["srv_pf_tok_s_median"],
             "prefill_runs": len(cp["runs"]), "prefill_energy": rails_energy(f"stage2_pf_{lab}", cp["ttft_tok_s_median"]), "decode": {}}
        for kind, dk in wd.items():
            clean = all(run["ca"] >= 0.9 * run["pt"] for run in dk["runs"])
            e["decode"][kind] = {"tok_s": dk["decode_tok_s_median"], "ms_per_round": dk["ms_per_round_median"],
                                 "tokens_per_round": dk["mean_tpr_median"], "rows_per_round_M": dk["mean_m_median"],
                                 "runs": len(dk["runs"]), "prefix_hit_clean": clean,
                                 "energy": rails_energy(f"stage2_dec_{kind}_{lab}", dk["decode_tok_s_median"]) if clean else None}
        if L in ald_pf:
            a = ald_pf[L]
            e["aldrise"] = {"tok_s": a["tok_s"], "release": a["release"], "ctx_tokens": a["ctx_tokens"],
                            "delta_pct": r((cp["ttft_tok_s_median"] / a["tok_s"] - 1) * 100, 1)}
            if a.get("wall_s"):
                e["aldrise"]["wall_s"] = a["wall_s"]
                e["aldrise"]["thor_wall_s"] = r(cp["ttft_ms_median"] / 1000.0, 1)
        sweep.append(e)
    blended = [f"{e['label']} {k}" for e in sweep for k, d in e["decode"].items() if not d["prefix_hit_clean"]]
    if blended:
        warnings.append("Stage 2 decode windows blended with partial re-prefill (energy not reported): " + ", ".join(blended))
    below = [e["label"] for e in sweep if "aldrise" in e and e["aldrise"]["delta_pct"] <= 0]
    if below:
        warnings.append("Thor prefill at or below ALDRISE at: " + ", ".join(below))

    nd = s2["phase_d_niah"]
    niah = {"one_hop_1m": {"passed": nd["niah_1m_1hop"]["passed"], "total": nd["niah_1m_1hop"]["total"],
                           "prompt_tokens": nd["niah_1m_1hop"]["prompt_tokens_median"],
                           "depths": [c["label"] for c in nd["niah_1m_1hop"]["cases"]]},
            "two_hop_1m": {"passed": nd["niah_1m_2hop"]["passed"], "total": nd["niah_1m_2hop"]["total"],
                           "prompt_tokens": max(c["prompt_tokens"] for c in nd["niah_1m_2hop"]["cases"])}}
    ts = s2["telemetry_summary"]
    peak_c_csv = max(float(x["gpu_temp_c"]) for x in telem)
    if abs(peak_c_csv - ts["peak_gpu_c"]) > 0.15:
        warnings.append(f"Stage 2 telem CSV peak {peak_c_csv} C vs summary {ts['peak_gpu_c']} C")
    return {"generated_utc": s2["generated_utc"], "pass": s2["pass"], "parity": parity, "concurrency_512t": conc512, "sweep": sweep,
            "niah": niah, "telemetry": {"peak_wall_w": ts["peak_wall_w"], "peak_gpu_w": ts["peak_gpu_w"], "peak_gpu_c": ts["peak_gpu_c"],
                                        "peak_gpu_c_csv": peak_c_csv, "rails_rows": len(rails), "windows": len(tw2)}}


def main() -> int:
    warnings: list[str] = []
    inputs = {}
    for rel, role in INPUTS.items():
        p = HERE / rel
        if not p.is_file():
            print(f"[FATAL] missing input {rel}")
            return 2
        inputs[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size, "role": role}

    res = json.loads((RAW / "v24_wave3_results.json").read_text(encoding="utf-8"))
    vir = json.loads((RAW / "v_irred_exact.json").read_text(encoding="utf-8"))
    pw = json.loads((RAW / "power_windows_wave3.json").read_text(encoding="utf-8"))
    g0 = json.loads((RAW / "v24_gate0_report.json").read_text(encoding="utf-8"))
    neg = [json.loads(l) for l in (RAW / "negative_results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ald = json.loads((REFS / "aldrise_v8_reference.json").read_text(encoding="utf-8"))
    dci = json.loads((REFS / "datacenter_energy_inputs.json").read_text(encoding="utf-8"))
    st2 = derive_stage2(res, ald, warnings)

    stream = float(vir["stream_bw_gb_s"])
    spec = float(vir["spec_bw_gb_s"])
    tw = res["telemetry_summary"]["windows"]
    canon = res["p2a_canonical"]
    win = res["win_spec"]
    screen = res["p1_2_screen"][win]

    # ------------------------------------------------------------------ energy helper
    def window_energy(key: str, wall_tok_s: float) -> dict:
        w = tw[key]
        mj = w["wall_w_avg"] * 1000.0 / wall_tok_s
        if "mj_per_tok" in w and abs(mj - w["mj_per_tok"]) > 0.05 * max(1.0, w["mj_per_tok"]) / 10:
            warnings.append(f"{key}: recomputed mJ/tok {mj:.2f} vs harness {w['mj_per_tok']}")
        dur = pw.get(key, {}).get("dur_s")
        return {"window": key, "wall_w_avg": w["wall_w_avg"], "gpu_w_avg": w["gpu_w_avg"], "samples_1hz": w["samples"],
                "window_s": dur, "max_gpu_c": w["max_gpu_c"], "mj_per_tok": r(mj, 1),
                "gpu_mj_per_tok": r(w["gpu_w_avg"] * 1000.0 / wall_tok_s, 1)}

    # ------------------------------------------------------------------ solo decode
    solo = {}
    for cat, cv in canon["categories"].items():
        e = window_energy(f"w3_win_canon_{cat}", cv["wall_tok_s"]["median"])
        sc = screen["categories"].get(cat, {})
        solo[cat] = {
            "max_tokens": cv["max_tokens"],
            "decode_tok_s": cv["decode_tok_s"]["median"],
            "decode_tok_s_iqr": cv["decode_tok_s"]["iqr"],
            "wall_tok_s": cv["wall_tok_s"]["median"],
            "ttft_ms": cv["ttft_ms"]["median"],
            "tokens_per_round": cv["mean_tpr"]["median"],
            "rows_per_round_M": cv["mean_m"]["median"],
            "ms_per_round": cv["ms_per_round"]["median"],
            "reps": len(cv.get("reps", [])),
            "screen_decode_tok_s": sc.get("decode_tok_s", {}).get("median"),
            "screen_label": f"P1.2 {win} screen",
            "energy": e,
            "source": f"p2a_canonical.categories.{cat} (median of reps)",
        }
    ptc = canon["prose_true_cold"]
    solo["prose_true_cold"] = {"decode_tok_s": ptc["decode_tok_s"]["median"], "decode_tok_s_peak": ptc["decode_tok_s"]["max"],
                               "source": "p2a_canonical.prose_true_cold"}
    wq = canon["warm_32k_qsa"]
    solo["warm32k_mixed"] = {"decode_tok_s": wq["mixed_decode_tok_s"]["median"], "decode_tok_s_peak": wq["mixed_decode_tok_s"]["max"],
                             "ctx_tokens": wq["prefill_pt"], "source": "p2a_canonical.warm_32k_qsa.mixed"}
    solo["warm32k_code"] = {"decode_tok_s": wq["code_decode_tok_s"]["median"], "decode_tok_s_peak": wq["code_decode_tok_s"]["max"],
                            "ctx_tokens": wq["prefill_pt"], "source": "p2a_canonical.warm_32k_qsa.code"}

    # ------------------------------------------------------------------ prefill
    prefill = [{
        "label": "32K", "prompt_tokens": wq["prefill_pt"], "ttft_ms": wq["prefill_ttft_ms"],
        "tok_s": r(wq["prefill_pt"] / (wq["prefill_ttft_ms"] / 1000.0), 1),
        "method": "prompt_tokens / TTFT of the first (uncached) 32K request in warm_32k_qsa",
        "source": "p2a_canonical.warm_32k_qsa.prefill_pt / prefill_ttft_ms",
    }]
    for lab, cp in canon["cold_prefill"].items():
        prefill.append({
            "label": lab.upper(), "prompt_tokens": cp["pt_median"], "tok_s": cp["srv_pf_median"],
            "tok_s_peak": max(x["srv_pf_tok_s"] for x in cp["runs"]), "runs": len(cp["runs"]),
            "method": "server-reported prefill tok/s, median of runs (harness label; see prompt_tokens)",
            "source": f"p2a_canonical.cold_prefill.{lab}",
        })
        if lab == "32k" and cp["pt_median"] > 40000:
            warnings.append(f"cold_prefill '32k' label has prompt_tokens={cp['pt_median']}; plotted at its true length")
        if lab == "64k" and cp["pt_median"] > 80000:
            warnings.append(f"cold_prefill '64k' label has prompt_tokens={cp['pt_median']}; plotted at its true length")

    # ------------------------------------------------------------------ concurrency
    conc = {}
    for k, cr in res["p2b_conc"].items():
        e = window_energy(f"w3_win_conc_{k.lower()}", cr["wall_tok_s"])
        conc[k] = {"streams": cr["conc"], "ok": cr["ok"], "wall_tok_s": cr["wall_tok_s"], "decode_tok_s": cr["dec_approx_tok_s"],
                   "ttft_p50_ms": cr["ttft_p50_ms"], "ms_per_round": cr["ms_per_round"], "rows_per_stream_M": cr["mean_m"],
                   "tokens_per_round": cr["mean_tpr"], "energy": e, "source": f"p2b_conc.{k}"}

    # ------------------------------------------------------------------ quality
    par_canon = canon["parity"]
    par_screen = screen["parity"]
    m1 = res["p1_0_m1"]
    quality = {
        "m1_plain_parity": {"cold": m1["parity_cold"], "warm": m1["parity_warm"], "long4k": m1["parity_long4k"], "all_ok": m1["parity_all_ok"],
                            "source": "p1_0_m1"},
        "screen_parity": {"total": par_screen["total"], "all_pass": par_screen.get("all_pass"), "spec": win,
                          "source": f"p1_2_screen.{win}.parity"},
        "canonical_parity": {"total": par_canon["total"], "all_pass": par_canon.get("all_pass"),
                             "long4k_equal": par_canon.get("long4k_3156", {}).get("equal"), "b16_warm_ok": par_canon.get("b16_warm_ok"),
                             "source": "p2a_canonical.parity"},
        "hard21": {"passed": canon["hard21"]["passed"], "total": canon["hard21"]["total"], "cats": canon["hard21"]["cats"]},
        "niah_32k_2hop": {"passed": canon["niah_32k_2hop"]["passed"], "total": canon["niah_32k_2hop"]["total"],
                          "prompt_tokens": canon["niah_32k_2hop"]["depths"]["32768"]["prompt_tokens_median"]},
        "mia7_qc": {"passed": canon["mia7_qc"]["passed"], "total": canon["mia7_qc"]["total"]},
        "mia7_abba": {"passed": canon["mia7_abba"]["passed"], "total": canon["mia7_abba"]["total"],
                      "failures": {k: v.get("note") for k, v in canon["mia7_abba"]["items"].items() if not v.get("ok")}},
        "memcheck": res["memcheck"],
        "conc_all_ok": all(c["ok"].split("/")[0] == c["ok"].split("/")[1] for c in conc.values()),
    }
    if par_canon.get("all_pass") is False and not st2["parity"]["all_pass"]:
        warnings.append(f"CANONICAL PARITY {par_canon['total']} (all_pass=false) in p2a_canonical and Stage 2 did not resolve it.")
    quality["canonical_parity_final"] = st2["parity"]
    quality["canonical_parity"]["superseded_by"] = "stage2 phase_a_w3 (M>=128-warmed plain reference)" if st2["parity"]["all_pass"] else None
    quality["niah_1m"] = st2["niah"]
    if canon["mia7_abba"]["passed"] < canon["mia7_abba"]["total"]:
        warnings.append(f"Mia-7 ABBA variant {canon['mia7_abba']['passed']}/{canon['mia7_abba']['total']} (QC variant "
                        f"{canon['mia7_qc']['passed']}/{canon['mia7_qc']['total']})")

    tele = res["telemetry_summary"]
    cert_keys = [k for k in tw if k.startswith("w3_win_") or k.startswith("arm1_w3_")]
    telemetry = {"peak_gpu_c": tele["peak_gpu_c"], "peak_tj_c": tele["peak_tj_c"], "peak_wall_w": tele["peak_wall_w"],
                 "certified_windows": len(cert_keys), "certified_samples_1hz": sum(tw[k]["samples"] for k in cert_keys),
                 "all_windows": len(tw), "all_samples_1hz": sum(w["samples"] for w in tw.values())}

    # ------------------------------------------------------------------ first principles
    comp = vir["components_static_mb"]
    s0 = vir["scenarios"][0]
    mb_per_expert = s0["moe_mb"] / s0["e_uniq_uniform"]
    gdn_per_stream = s0["gdn_state_rw_mb"] / s0["streams"]
    head_base = vir["lm_head_mb"]
    head_per_row = statistics.median((s["head_mb"] - head_base[s["head_mode"]]) / s["M"] for s in vir["scenarios"])
    kv_per_stream = {}
    for s in vir["scenarios"]:
        kv_per_stream.setdefault(str(s["ctx"]), []).append(s["kv_mb"] / s["streams"])
    kv_per_stream = {k: statistics.median(v) for k, v in kv_per_stream.items()}

    def v_irred(M: float, S: int, ctx: str, head_mode: str, static: float | None = None) -> float:
        st = comp["total_static_v23"] if static is None else static
        return st + e_uniq(M) * mb_per_expert + S * gdn_per_stream + S * kv_per_stream[ctx] + head_base[head_mode] + head_per_row * M

    max_err = 0.0
    for s in vir["scenarios"]:
        mv = v_irred(s["M"], s["streams"], str(s["ctx"]), s["head_mode"])
        max_err = max(max_err, abs(mv - s["v_irred_mb"]) / s["v_irred_mb"] * 100)
        if abs(e_uniq(s["M"]) - s["e_uniq_uniform"]) > 0.01:
            warnings.append(f"E_uniq mismatch at M={s['M']}")
    if max_err > 0.05:
        warnings.append(f"V_irred component model max error {max_err:.3f}% > 0.05%")

    v1 = s0["v_irred_mb"]
    t_floor = v1 / stream
    sm = m1["short_m1"]
    wm = m1["warm_32k_m1"]
    v32 = next(s for s in vir["scenarios"] if s["M"] == 1 and s["ctx"] == 32768)["v_irred_mb"]
    pure_static = comp["total_static_pure_nv4"]
    v1_pure = v1 - comp["total_static_v23"] + pure_static

    workloads = []

    def add_wl(key, label, v_mb, t_ms, note, kind="decode", exact=True, m_rows=1.0):
        tf = v_mb / stream
        workloads.append({"key": key, "label": label, "v_irred_mb": r(v_mb, 2), "t_floor_ms": r(tf, 3), "t_measured_ms": r(t_ms, 3),
                          "b_prod_gbs": r(v_mb / t_ms, 1), "eta_stream_pct": r(tf / t_ms * 100, 1), "note": note, "kind": kind,
                          "exact_floor": exact, "m_rows": r(m_rows, 1), "e_uniq": r(e_uniq(m_rows), 2)})

    add_wl("m1_short", "Solo decode · short (M=1)", v1, sm["ms_per_tok"]["median"],
           f"{sm['decode_tok_s']['median']} tok/s vs {1000 / t_floor:.2f} tok/s ceiling")
    add_wl("m1_32k", "Solo decode · 32K warm (M=1)", v32, wm["ms_per_tok"]["median"],
           f"{wm['decode_tok_s']['median']} tok/s vs {1000 / (v32 / stream):.2f} tok/s ceiling")
    for k in ("C8", "C32", "C64", "C128"):
        c = conc[k]
        M = c["rows_per_stream_M"] * c["streams"]
        mode = "head1b" if M < 64 else "pca32"   # matches win_env TF_THOR_V24_HEAD1B_V2=1 / TF_THOR_V24_PCA32_M64=1
        vm = v_irred(M, c["streams"], "512", mode)
        add_wl(k.lower(), f"{k} multi-agent decode", vm, c["ms_per_round"],
               f"M={M:.0f} rows/round (E_uniq={e_uniq(M):.1f}), {c['ms_per_round']} ms/round vs {vm / stream:.1f} ms floor",
               exact=False, m_rows=M)
    for w in workloads:
        if w["eta_stream_pct"] > 100:
            w["invalid_uniform_bound"] = True
            warnings.append(f"{w['key']}: eta {w['eta_stream_pct']}% > 100% under uniform routing -> real expert reuse; "
                            "uniform E_uniq floor overstates bytes. Excluded from ceiling chart.")

    # prose counterfactual (V23 MXFP8 static vs pure NVFP4 static) at the measured prose M
    pm = solo["prose"]["rows_per_round_M"]
    v_prose = v_irred(pm, 1, "256", "head1b")
    v_prose_pure = v_irred(pm, 1, "256", "head1b", static=pure_static)
    prose_eta = (v_prose / stream) / solo["prose"]["ms_per_round"] * 100
    ald_prose = ald["decode_tok_s"]["prose"]["tok_s"]
    prose_gap = ald_prose / solo["prose"]["decode_tok_s"]
    prose_pure_gain = v_prose / v_prose_pure

    # NCU (Wave3 build) per-kernel
    rows = list(csv.reader((RAW / "v24_wave3_gate0_ncu.csv").open(encoding="utf-8")))
    h = rows[0]
    ix = {n: h.index(n) for n in ("Kernel Name", "gpu__time_duration.sum", "lts__d_sectors_fill_sysmem.sum",
                                  "lts__t_sectors_aperture_sysmem_op_write.sum", "lts__t_sector_hit_rate.pct",
                                  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", "launch__registers_per_thread",
                                  "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum")}
    fnum = lambda s: float(s.replace(",", "")) if s not in ("", None) else 0.0
    kernels = []
    for row in rows[2:]:
        if len(row) != len(h):
            continue
        dur = fnum(row[ix["gpu__time_duration.sum"]])
        rd = fnum(row[ix["lts__d_sectors_fill_sysmem.sum"]]) * SECTOR_BYTES / 1e6
        wr = fnum(row[ix["lts__t_sectors_aperture_sysmem_op_write.sum"]]) * SECTOR_BYTES / 1e6
        bw = (rd + wr) / dur * 1e6 / 1e3 if dur else 0.0  # MB/us -> GB/s
        kernels.append({"kernel": row[ix["Kernel Name"]], "dur_us": r(dur, 2), "rd_mb": r(rd, 3), "wr_mb": r(wr, 3),
                        "bw_gb_s": r(bw, 1), "eta_stream_pct": r(bw / stream * 100, 1),
                        "l2_hit_pct": r(fnum(row[ix["lts__t_sector_hit_rate.pct"]]), 1),
                        "tensor_pct": r(fnum(row[ix["sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"]]), 2),
                        "regs": int(fnum(row[ix["launch__registers_per_thread"]])),
                        "lmem_spill_sectors": int(fnum(row[ix["l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"]]) +
                                                  fnum(row[ix["l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"]]))})
    parsed = {k["kernel"]: k for k in res.get("diag_ncu_parsed", [])}
    for k in kernels:
        pk = parsed.get(k["kernel"])
        if pk and abs(pk["bw_gb_s"] - k["bw_gb_s"]) > 0.6:
            warnings.append(f"NCU recompute mismatch {k['kernel']}: {k['bw_gb_s']} vs harness {pk['bw_gb_s']}")
    kernels.sort(key=lambda k: -k["dur_us"])

    cov = g0["ncu_gate0_forensics"]["certification"]["ncu_direct_coverage"]
    alpha = {"read": r(cov["covered_sysmem_rd_mb"] / cov["covered_v_irred_mb"], 3),
             "write": r(cov["covered_sysmem_wr_mb"] / cov["covered_v_irred_mb"], 4),
             "mem": r((cov["covered_sysmem_rd_mb"] + cov["covered_sysmem_wr_mb"]) / cov["covered_v_irred_mb"], 3),
             "covered_v_irred_mb": cov["covered_v_irred_mb"], "covered_launches": cov["captured_launches"],
             "covered_pct_of_kernel_ms": cov["covered_pct_of_sum_kernel_ms"], "weighted_tfu_pct": cov["weighted_tfu_pct"],
             "lmem_spill_sectors": cov["total_lmem_spill_sectors"], "baseline": g0.get("baseline_commit"),
             "source": "v24_gate0_report.json ncu_gate0_forensics.certification.ncu_direct_coverage (V23-Final baseline)"}
    nsys = g0["nsys_exploded_timelines"]
    kernels_per_step = {k: v["kernels_per_step"] for k, v in nsys.items() if "kernels_per_step" in v}

    e_table = [{"M": M, "e_uniq": r(e_uniq(M), 2)} for M in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512)]
    first_principles = {
        "stream_gb_s": stream, "spec_gb_s": spec, "stream_pct_of_spec": r(stream / spec * 100, 1),
        "v_irred_m1": {"total_mb": v1, "static_v23_mb": comp["total_static_v23"], "moe_mb": s0["moe_mb"],
                       "gdn_state_mb": s0["gdn_state_rw_mb"], "kv_mb": s0["kv_mb"], "head_mb": s0["head_mb"],
                       "experts_touched": s0["e_uniq_uniform"], "static_breakdown_mb": {k: v for k, v in comp.items() if k.endswith("_v23")}},
        "t_floor_ms": r(t_floor, 3), "ceiling_tok_s": r(1000 / t_floor, 2),
        "t_floor_spec_ms": r(v1 / spec, 3),
        "pure_nvfp4": {"static_mb": pure_static, "v_irred_m1_mb": r(v1_pure, 2), "ceiling_tok_s": r(1000 / (v1_pure / stream), 1)},
        "model": {"mb_per_expert": r(mb_per_expert, 4), "gdn_state_mb_per_stream": gdn_per_stream, "head_mb_per_row": r(head_per_row, 4),
                  "kv_mb_per_stream_by_ctx": {k: r(v, 4) for k, v in kv_per_stream.items()}, "head_base_mb": head_base,
                  "validation_max_err_pct": r(max_err, 4), "scenarios_checked": len(vir["scenarios"])},
        "e_uniq_formula": "E_uniq(M) = 256 * (1 - (248/256)^M)", "e_uniq_table": e_table,
        "workloads": workloads,
        "prose_gap": {"thor_prose_tok_s": solo["prose"]["decode_tok_s"], "aldrise_prose_tok_s": ald_prose,
                      "aldrise_over_thor": r(prose_gap, 3), "prose_M": pm, "v_irred_prose_v23_mb": r(v_prose, 1),
                      "v_irred_prose_pure_nvfp4_mb": r(v_prose_pure, 1), "pure_nvfp4_byte_gain": r(prose_pure_gain, 3),
                      "prose_eta_stream_pct": r(prose_eta, 1),
                      "residual_kernel_gap": r(prose_gap / prose_pure_gain, 3)},
        "alpha_gate0": alpha, "kernels_per_step_gate0": kernels_per_step,
        "ncu_wave3_kernels": kernels,
        "ncu_wave3_kernel_time_us": r(sum(k["dur_us"] for k in kernels), 1),
    }

    # ------------------------------------------------------------------ datacenter estimates
    c128e = st2["concurrency_512t"]["C128"]["energy"]["mj_per_tok"]
    lo_u, hi_u = dci["utilisation_factor_range"]
    dc = []
    for row in dci["rows"]:
        share_max = row["system_max_kw"] * 1000 / row["gpus_per_system"]
        p_lo, p_hi = share_max * lo_u, share_max * hi_u
        e_lo, e_hi = row["e_mj_per_tok_envelope"]
        dc.append({"key": row["key"], "label": row["label"], "concurrency_note": row["concurrency_note"], "system": row["system"],
                   "p_share_w": [r(p_lo, 0), r(p_hi, 0)], "pue": dci["pue"], "e_mj_per_tok": [e_lo, e_hi],
                   "implied_r_tok_s_per_gpu": [r(p_lo * dci["pue"] * 1000 / e_hi, 0), r(p_hi * dci["pue"] * 1000 / e_lo, 0)],
                   "vs_thor_c128": [r(e_lo / c128e, 2), r(e_hi / c128e, 2)], "citation": row["citation"], "estimate": True})

    # ------------------------------------------------------------------ comparisons (derived)
    ald_pf = {p["ctx_label"]: p for p in ald["prefill_tok_s"]}
    pf32 = prefill[0]
    comps = {
        "prefill_32k_vs_aldrise": {"thor": pf32["tok_s"], "aldrise": ald_pf["32K"]["tok_s"], "aldrise_release": ald_pf["32K"]["release"],
                                   "delta_pct": r((pf32["tok_s"] / ald_pf["32K"]["tok_s"] - 1) * 100, 1)},
        "c8_vs_aldrise": {"thor": conc["C8"]["wall_tok_s"], "aldrise": ald["decode_tok_s"]["c8_total"]["tok_s"],
                          "delta_pct": r((conc["C8"]["wall_tok_s"] / ald["decode_tok_s"]["c8_total"]["tok_s"] - 1) * 100, 1)},
        "prose_vs_aldrise": {"thor": solo["prose"]["decode_tok_s"], "aldrise": ald_prose,
                             "delta_pct": r((solo["prose"]["decode_tok_s"] / ald_prose - 1) * 100, 1)},
        "code_vs_aldrise_own_suites": {"thor_code_edit": solo["code_edit"]["decode_tok_s"], "thor_code_fresh": solo["code_fresh"]["decode_tok_s"],
                                       "aldrise_ue58": ald["decode_tok_s"]["code_ue58"]["tok_s"],
                                       "note": "different benchmark suites; not like-for-like"},
        "structured_vs_aldrise": {"thor": solo["structured_json"]["decode_tok_s"], "aldrise": ald["decode_tok_s"]["structured"]["tok_s"],
                                  "aldrise_release": "V8.1"},
        "price": {"thor_usd": 5499, "aldrise_spark_usd": ald["hardware"]["price_usd"], "save_usd": ald["hardware"]["price_usd"] - 5499,
                  "delta_pct": r((5499 / ald["hardware"]["price_usd"] - 1) * 100, 1)},
        "prefill_sweep_vs_aldrise": [{"label": e["label"], "thor": e["prefill_tok_s"], "aldrise": e["aldrise"]["tok_s"],
                                      "aldrise_release": e["aldrise"]["release"], "delta_pct": e["aldrise"]["delta_pct"]}
                                     for e in st2["sweep"] if "aldrise" in e],
        "decode_32k_vs_aldrise_sparse": {"thor_code": next(e for e in st2["sweep"] if e["label"] == "32K")["decode"]["code"]["tok_s"],
                                         "aldrise_lo": ald["decode_tok_s"]["sparse_12k_47k"]["tok_s_lo"],
                                         "aldrise_hi": ald["decode_tok_s"]["sparse_12k_47k"]["tok_s_hi"]},
    }
    one_m = next(e for e in st2["sweep"] if e["label"] == "1M")
    comps["prefill_1m_vs_aldrise"] = {"thor": one_m["prefill_tok_s"], "aldrise": one_m["aldrise"]["tok_s"],
                                      "delta_pct": one_m["aldrise"]["delta_pct"], "thor_wall_s": one_m["aldrise"].get("thor_wall_s"),
                                      "aldrise_wall_s": one_m["aldrise"].get("wall_s"), "thor_prompt_tokens": one_m["prompt_tokens"]}
    pf32s2 = next(e for e in st2["sweep"] if e["label"] == "32K")
    comps["prefill_32k_stage2_vs_aldrise"] = {"thor": pf32s2["prefill_tok_s"], "aldrise": pf32s2["aldrise"]["tok_s"],
                                              "aldrise_release": pf32s2["aldrise"]["release"], "delta_pct": pf32s2["aldrise"]["delta_pct"]}

    manifest = {
        "schema": "thor-v24-evidence/1",
        "generated_by": "docs/thor-v24-evidence/derive_v24_evidence.py",
        "release": {"name": "Thor Forge V24", "status": "certified — Wave3 basic + Stage 2 (8K→1M, 1M NIAH, 512t C128, canonical parity)",
                    "commit": res["commit_sha"], "commit_short": res["commit_sha"][:7], "campaign": res["campaign"], "pass": res["pass"],
                    "win_spec": win, "win_env": res["win_env"], "results_generated_utc": res["generated_utc"]},
        "hardware": {"thor": {"name": "Jetson AGX Thor", "price_usd": 5499, **{k: v for k, v in g0["ncu_gate0_forensics"]["certification"]["hardware"].items()}},
                     "spark": {"name": "DGX Spark", **ald["hardware"]}},
        "inputs": inputs,
        "raw_bundle_sha256": hashlib.sha256("".join(inputs[k]["sha256"] for k in sorted(inputs)).encode()).hexdigest(),
        "equations": {
            "energy": "mJ/tok = P_wall_W * 1000 / wall_tok_s (1 Hz INA3221 wall rail averaged over each benchmark window)",
            "e_uniq": "E_uniq(M) = 256 * (1 - (248/256)^M)",
            "v_irred": "V_irred = static + E_uniq(M)*MB_per_expert + S*GDN_state + S*KV(ctx) + head_base + head_per_row*M",
            "t_floor": "t_floor_ms = V_irred_MB / 259.7 GB/s (STREAM triad)",
            "eta": "eta_STREAM = t_floor / t_measured = B_prod / 259.7",
            "alpha": "alpha_read = DRAM read bytes / V_irred bytes over NCU-covered launches",
            "datacenter": "E = P_share_W * PUE * 1000 / R_tok_s; P_share = system_max_W / GPUs * utilisation[0.8..1.0]",
        },
        "thor": {"solo": solo, "m1_plain": {"short": {"decode_tok_s": sm["decode_tok_s"]["median"], "ms_per_tok": sm["ms_per_tok"]["median"],
                                                     "energy": window_energy("arm1_w3_m1_short", sm["decode_tok_s"]["median"])},
                                           "warm32k": {"decode_tok_s": wm["decode_tok_s"]["median"], "ms_per_tok": wm["ms_per_tok"]["median"],
                                                       "ctx_tokens": wm["prefill_pt"]}},
                 "prefill": prefill, "concurrency": conc, "quality": quality, "telemetry": telemetry},
        "first_principles": first_principles,
        "aldrise_v8": ald,
        "datacenter_estimates": {"rows": dc, "thor_reference": {"workload": "C128 512-token (Stage 2)", "mj_per_tok": c128e,
                                                                "wall_w": st2["concurrency_512t"]["C128"]["energy"]["wall_w_avg"],
                                                                "wall_tok_s": st2["concurrency_512t"]["C128"]["wall_tok_s"]}},
        "comparisons": comps,
        "stage2": st2,
        "negative_results": {"count": len(neg), "by_pass": {p: sum(1 for n in neg if n["pass"] == p) for p in sorted({n["pass"] for n in neg})}},
        "long_suite": {"status": "complete (Stage 2)", "ctx_range": "8K -> 1M", "thor_points": [e["label"] for e in st2["sweep"]]},
        "warnings": warnings,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(manifest)
    print(f"[OK] wrote {MANIFEST.name} ({MANIFEST.stat().st_size:,} bytes) and {README.name}")
    print(f"     commit {manifest['release']['commit_short']} · raw bundle sha256 {manifest['raw_bundle_sha256'][:16]}")
    for rel, meta in inputs.items():
        print(f"     {meta['sha256'][:16]}  {meta['bytes']:>8,}  {rel}")
    print(f"     V_irred model max error {max_err:.4f}% over {len(vir['scenarios'])} scenarios")
    for w in workloads:
        print(f"     eta {w['key']:9s} {w['eta_stream_pct']:6.1f}%  ({w['note']})")
    print(f"     Stage 2 parity {st2['parity']['total']} all_pass={st2['parity']['all_pass']} refs_verified={st2['parity']['reference_hashes_verified']}")
    for k, c in st2["concurrency_512t"].items():
        print(f"     {k} 512t {c['wall_tok_s']} wall / {c['decode_tok_s']} dec · {c['energy']['mj_per_tok']} mJ/tok "
              f"(rails recompute {c['energy']['wall_w_avg']} W over {c['energy']['samples_1hz']} samples)")
    for e in st2["sweep"]:
        a = e.get("aldrise")
        print(f"     {e['label']:>5} pt {e['prompt_tokens']:>9,} PF {e['prefill_tok_s']:>9,.1f}" + (f" ({a['delta_pct']:+.1f}% vs Spark)" if a else "")
              + f" · dec code {e['decode']['code']['tok_s']} / prose {e['decode']['prose']['tok_s']}")
    for wmsg in warnings:
        print(f"[WARN] {wmsg}")
    return 0


def write_readme(m: dict) -> None:
    fp = m["first_principles"]
    t = m["thor"]
    s = t["solo"]
    c = t["concurrency"]
    lines = [
        "# Thor Forge V24 (Wave3 + Stage 2) — reproducible evidence bundle",
        "",
        f"Commit `{m['release']['commit']}` · campaign `{m['release']['campaign']}` · pass `{m['release']['pass']}` · "
        f"win spec `{m['release']['win_spec']}` · status: **{m['release']['status']}**.",
        "",
        "Regenerate everything with:",
        "",
        "```",
        "py -3.12 -X utf8 docs\\thor-v24-evidence\\derive_v24_evidence.py",
        "```",
        "",
        "## Inputs (SHA-256)",
        "",
        "| File | Bytes | SHA-256 | Role |",
        "|---|---:|---|---|",
    ]
    for rel, meta in m["inputs"].items():
        lines.append(f"| `{rel}` | {meta['bytes']:,} | `{meta['sha256'][:16]}…` | {meta['role']} |")
    lines += ["", f"Bundle hash (sha256 of the sorted input hashes): `{m['raw_bundle_sha256']}`", "", "## Equations", ""]
    for k, v in m["equations"].items():
        lines.append(f"- **{k}**: `{v}`")
    lines += [
        "", "## Headline numbers (all derived)", "",
        "| Metric | Value | Source |", "|---|---:|---|",
        f"| M=1 plain decode | {t['m1_plain']['short']['decode_tok_s']} tok/s ({t['m1_plain']['short']['ms_per_tok']} ms/tok) | p1_0_m1.short_m1 |",
        f"| η_STREAM, M=1 short | {fp['workloads'][0]['eta_stream_pct']}% (B_prod {fp['workloads'][0]['b_prod_gbs']} GB/s) | V_irred / t_measured |",
        f"| Prose / code_fresh / code_edit / math / JSON | {s['prose']['decode_tok_s']} / {s['code_fresh']['decode_tok_s']} / "
        f"{s['code_edit']['decode_tok_s']} / {s['math']['decode_tok_s']} / {s['structured_json']['decode_tok_s']} tok/s | p2a_canonical |",
        f"| 32K prefill | {t['prefill'][0]['tok_s']:,} tok/s (pt {t['prefill'][0]['prompt_tokens']:,}) | warm_32k_qsa TTFT |",
    ]
    for p in t["prefill"][1:]:
        lines.append(f"| Prefill '{p['label']}' (pt {p['prompt_tokens']:,}) | {p['tok_s']:,} tok/s (peak {p['tok_s_peak']:,}) | {p['source']} |")
    for k, v in c.items():
        lines.append(f"| {k} | {v['wall_tok_s']:,} wall / {v['decode_tok_s']:,} decode tok/s · {v['energy']['mj_per_tok']} mJ/tok · {v['ok']} | p2b_conc |")
    q = t["quality"]
    lines += [
        f"| Hard-21 | {q['hard21']['passed']}/{q['hard21']['total']} | p2a_canonical.hard21 |",
        f"| NIAH 32K two-hop | {q['niah_32k_2hop']['passed']}/{q['niah_32k_2hop']['total']} | p2a_canonical |",
        f"| Mia-7 QC / ABBA | {q['mia7_qc']['passed']}/{q['mia7_qc']['total']} / {q['mia7_abba']['passed']}/{q['mia7_abba']['total']} | p2a_canonical |",
        f"| Parity: M=1 plain / P1.2 screen / canonical | {q['m1_plain_parity']['cold']}+{q['m1_plain_parity']['warm']}+4K / "
        f"{q['screen_parity']['total']} / {q['canonical_parity']['total']} | see warnings |",
        f"| Peak GPU temperature | {t['telemetry']['peak_gpu_c']} °C | telemetry_summary |",
    ]
    s2 = m["stage2"]
    p2 = s2["parity"]
    lines += [
        "", "## Stage 2 (same commit)", "",
        f"- **Canonical spec-decode parity: {p2['total']}** (c1_pre {p2['c1_pre']}, c8 {p2['c8']}, c1_post {p2['c1_post']}), long4k "
        f"{p2['long4k_equal']}, b16 {p2['b16_warm_ok']}, all_pass **{p2['all_pass']}** vs `{p2['reference']}` (warmup pt {p2['reference_warmup_pt']}; "
        f"reference hashes verified: {p2['reference_hashes_verified']}). Plain-server self-check across cache states: {p2['plain_server_self_check']}.",
        f"- 1M NIAH: 1-hop {s2['niah']['one_hop_1m']['passed']}/{s2['niah']['one_hop_1m']['total']} at {s2['niah']['one_hop_1m']['prompt_tokens']:,} tokens; "
        f"2-hop {s2['niah']['two_hop_1m']['passed']}/{s2['niah']['two_hop_1m']['total']}.",
        f"- Peaks: {s2['telemetry']['peak_wall_w']} W wall, {s2['telemetry']['peak_gpu_w']} W GPU, {s2['telemetry']['peak_gpu_c']} °C "
        f"(CSV max {s2['telemetry']['peak_gpu_c_csv']} °C over {s2['telemetry']['rails_rows']:,} rail rows).",
        "", "| Run | Wall tok/s | Decode tok/s | Wall W (rails) | mJ/tok wall / GPU | OK |", "|---|---:|---:|---:|---:|---|",
    ]
    for k, c in s2["concurrency_512t"].items():
        lines.append(f"| {k} · 512t ×{c['rounds']} | {c['wall_tok_s']:,} | {c['decode_tok_s']:,} | {c['energy']['wall_w_avg']} | "
                     f"{c['energy']['mj_per_tok']} / {c['energy']['gpu_mj_per_tok']} | {c['ok']} |")
    lines += ["", "| Depth | Prompt tokens | Prefill tok/s (TTFT) | vs ALDRISE | Decode code / prose tok/s |", "|---|---:|---:|---:|---:|"]
    for e in s2["sweep"]:
        a = e.get("aldrise")
        vs = f"{a['delta_pct']:+.1f}% vs {a['tok_s']:,} ({a['release']})" if a else "—"
        dc_, dp_ = e["decode"]["code"], e["decode"]["prose"]
        flag = "" if dc_["prefix_hit_clean"] and dp_["prefix_hit_clean"] else " †"
        lines.append(f"| {e['label']} | {e['prompt_tokens']:,} | {e['prefill_tok_s']:,.1f} | {vs} | {dc_['tok_s']} / {dp_['tok_s']}{flag} |")
    lines += ["", "† at least one decode rep took a partial prefix-cache miss; its power window blends re-prefill, so no decode mJ/tok is reported."]
    lines += [
        "", "## First-principles ceiling", "",
        f"- V_irred(M=1) = {fp['v_irred_m1']['total_mb']:,} MB → t_floor = {fp['t_floor_ms']} ms at {fp['stream_gb_s']} GB/s → "
        f"**{fp['ceiling_tok_s']} tok/s** plain ceiling ({fp['stream_pct_of_spec']}% of the {fp['spec_gb_s']:.0f} GB/s spec).",
        f"- Component model reproduces all {fp['model']['scenarios_checked']} scenarios in `v_irred_exact.json` within "
        f"{fp['model']['validation_max_err_pct']}% (MB/expert {fp['model']['mb_per_expert']}, head {fp['model']['head_mb_per_row']} MB/row).",
        f"- α (Gate-0 NCU, V23 baseline {fp['alpha_gate0']['baseline']}): read {fp['alpha_gate0']['read']}, write "
        f"{fp['alpha_gate0']['write']}, mem {fp['alpha_gate0']['mem']} over {fp['alpha_gate0']['covered_v_irred_mb']} MB covered; "
        f"weighted TFU {fp['alpha_gate0']['weighted_tfu_pct']}%.",
        f"- Prose gap: ALDRISE {fp['prose_gap']['aldrise_prose_tok_s']} vs Thor {fp['prose_gap']['thor_prose_tok_s']} tok/s "
        f"(×{fp['prose_gap']['aldrise_over_thor']}). Pure-NVFP4 static weights ({fp['pure_nvfp4']['static_mb']} MB vs "
        f"{fp['v_irred_m1']['static_v23_mb']} MB) would cut prose bytes ×{fp['prose_gap']['pure_nvfp4_byte_gain']}; the remaining "
        f"×{fp['prose_gap']['residual_kernel_gap']} is kernel efficiency (prose η_STREAM {fp['prose_gap']['prose_eta_stream_pct']}%).",
        "", "| Workload | V_irred MB | t_floor ms | t_meas ms | η_STREAM |", "|---|---:|---:|---:|---:|",
    ]
    for w in fp["workloads"]:
        flag = " ⚠ uniform bound invalid" if w.get("invalid_uniform_bound") else ""
        lines.append(f"| {w['label']} | {w['v_irred_mb']:,} | {w['t_floor_ms']} | {w['t_measured_ms']} | {w['eta_stream_pct']}%{flag} |")
    lines += ["", "## Datacenter estimates (not measured)", "",
              "| Row | P_share W | E mJ/tok | implied R tok/s/GPU | × Thor C128 | Citation |", "|---|---|---|---|---|---|"]
    for d in m["datacenter_estimates"]["rows"]:
        lines.append(f"| {d['label']} | {d['p_share_w'][0]:.0f}–{d['p_share_w'][1]:.0f} | {d['e_mj_per_tok'][0]}–{d['e_mj_per_tok'][1]} | "
                     f"{d['implied_r_tok_s_per_gpu'][0]:,.0f}–{d['implied_r_tok_s_per_gpu'][1]:,.0f} | "
                     f"{d['vs_thor_c128'][0]}–{d['vs_thor_c128'][1]}× | {d['citation']} |")
    lines += ["", "## ALDRISE V8.2 reference (external)", "",
              f"Sources: {m['aldrise_v8']['sources']['V8.2']} and {m['aldrise_v8']['sources']['V8.1']} — transcribed in "
              "`refs/aldrise_v8_reference.json`; re-verify against the release pages before publication.", "",
              "## Warnings", ""]
    lines += [f"- {w}" for w in m["warnings"]] or ["- none"]
    lines += ["", f"Negative results logged: {m['negative_results']['count']} ({m['negative_results']['by_pass']}).", ""]
    README.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
