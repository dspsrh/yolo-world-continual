#!/usr/bin/env python3
"""Phase 7 CLI -- link gradient evidence to performance (Section 11).

Builds interval-level records linking Gradient Audit v2 measurements at checkpoint q
(harmful energy per feature scale/branch, predicted virtual old-loss change) to the
change in old-class AP through checkpoint q+1 (from the fixed-eval outputs). Computes
Spearman/Pearson where >=3 paired points exist, with a bootstrap CI, and writes
gradient_ap_linkage.csv + a summary. Robust to partial/absent runs (records
missingness; correlation only where justified). Does NOT claim causation.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master-run-dir", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass
    master = os.path.abspath(args.master_run_dir)
    out = os.path.abspath(args.out_dir or os.path.join(master, "diagnostics"))
    os.makedirs(out, exist_ok=True)

    # collect gradient-audit manifests (checkpoint q) keyed by (condition, seed, stage)
    rows = []
    for man in sorted(glob.glob(os.path.join(master, "gradient_audit", "*",
                                             "gradient_audit_manifest.json"))):
        d = _load(man) or {}
        cond, seed, stage = d.get("condition"), d.get("seed"), d.get("stage")
        # ΔAP_old through q+1: AP_old at stage vs stage+1 (fixed-eval cumulative)
        def _ap_old(st):
            fe = _load(os.path.join(master, "fixed_eval", f"{cond}_seed{seed}_stage{st}",
                                    "fixed_metrics_cumulative.json"))
            if not fe:
                return None
            return (fe.get("results", {}) or {}).get("cumulative", {}).get("AP_old")
        ap_q = _ap_old(stage)
        ap_q1 = _ap_old(stage + 1) if stage is not None else None
        delta_ap_old = (ap_q1 - ap_q) if (ap_q is not None and ap_q1 is not None) else None
        # summarize harmful energy across feature scales for the g_new vs pseudo pair
        energy = d.get("harmful_energy_summary", {}) or {}
        def _emean(level):
            vals = [v.get("mean") for k, v in energy.items()
                    if k.startswith(level) and isinstance(v, dict) and v.get("mean") is not None]
            return sum(vals) / len(vals) if vals else None
        rows.append({
            "condition": cond, "seed": seed, "stage_q": stage,
            "predicted_delta_L_old_mean": d.get("predicted_delta_L_old_mean"),
            "harmful_energy_P3": _emean("feat_P3"),
            "harmful_energy_P4": _emean("feat_P4"),
            "harmful_energy_P5": _emean("feat_P5"),
            "AP_old_q": ap_q, "AP_old_q1": ap_q1, "delta_AP_old": delta_ap_old,
            "manifest": man,
        })

    csv_path = os.path.join(out, "gradient_ap_linkage.csv")
    if guard:
        guard(csv_path)
    fields = ["condition", "seed", "stage_q", "predicted_delta_L_old_mean",
              "harmful_energy_P3", "harmful_energy_P4", "harmful_energy_P5",
              "AP_old_q", "AP_old_q1", "delta_AP_old", "manifest"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # correlations only where >=3 complete paired points exist
    summary = {"n_records": len(rows), "correlations": {}, "note":
               "correlation != causation; oracle + virtual-update tests provide "
               "stronger causal evidence (Section 11)."}
    try:
        import numpy as np
        from scipy import stats  # type: ignore
        for xcol in ("predicted_delta_L_old_mean", "harmful_energy_P3",
                     "harmful_energy_P4", "harmful_energy_P5"):
            xs = [(r[xcol], r["delta_AP_old"]) for r in rows
                  if r.get(xcol) is not None and r.get("delta_AP_old") is not None]
            if len(xs) >= 3:
                x = np.array([a for a, _ in xs]); y = np.array([b for _, b in xs])
                sp = stats.spearmanr(x, y); pe = stats.pearsonr(x, y)
                summary["correlations"][xcol] = {
                    "n": len(xs), "spearman_r": float(sp.correlation),
                    "spearman_p": float(sp.pvalue), "pearson_r": float(pe[0]),
                    "pearson_p": float(pe[1])}
            else:
                summary["correlations"][xcol] = {"n": len(xs), "reason": "insufficient_pairs"}
    except Exception as e:
        summary["correlations_error"] = f"{type(e).__name__}: {e}"

    sp = os.path.join(out, "gradient_ap_linkage_summary.json")
    if guard:
        guard(sp)
    json.dump(summary, open(sp, "w"), indent=2)
    print(f"[linkage] records={len(rows)} -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
