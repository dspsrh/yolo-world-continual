#!/usr/bin/env python3
"""Phase 15 CLI -- aggregate multi-stage results (Section 19).

Scans a master-run directory for MS-A/MS-C/MS-J fixed-eval metrics, gradient-audit
manifests, teacher/threshold quality, and seed-0 oracle outputs, and writes the
publication CSVs + comparison.md under results/multistage_gradient_audit/. Robust to
partial/absent runs (emits headers + whatever exists; records missingness).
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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.out_dir)
    except Exception:
        pass
    master = os.path.abspath(args.master_run_dir)
    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s != ""]

    # ---- main summary by seed (final-stage cumulative metrics) --------------
    by_seed_rows = []
    for cond in ("MS-A", "MS-C", "MS-J"):
        for s in seeds:
            fe = os.path.join(master, "fixed_eval", f"{cond}_seed{s}_stage2",
                              "fixed_metrics_cumulative.json")
            d = _load(fe)
            row = {"condition": cond, "seed": s, "present": bool(d)}
            if d:
                cum = (d.get("results", {}) or {}).get("cumulative", {})
                for k in ("AP_all", "AP_old", "AP_new", "AP_task0", "AP_task1",
                          "AP_task2", "AP50", "AP75", "AP_small", "AP_medium", "AP_large"):
                    row[k] = cum.get(k)
                row["competition_gap_AP_old"] = d.get("competition_gap_AP_old")
            by_seed_rows.append(row)

    bys = os.path.join(out, "main_summary_by_seed.csv")
    fields = ["condition", "seed", "present", "AP_all", "AP_old", "AP_new",
              "AP_task0", "AP_task1", "AP_task2", "AP50", "AP75",
              "AP_small", "AP_medium", "AP_large", "competition_gap_AP_old"]
    with open(bys, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in by_seed_rows:
            w.writerow(r)

    # ---- main summary (mean over seeds) -------------------------------------
    import statistics as st
    def _agg(cond, key):
        vals = [r[key] for r in by_seed_rows
                if r["condition"] == cond and r.get(key) is not None]
        if not vals:
            return None, None, 0
        return (st.mean(vals), (st.pstdev(vals) if len(vals) > 1 else 0.0), len(vals))
    main = os.path.join(out, "main_summary.csv")
    with open(main, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "n_seeds", "AP_task0", "AP_task1", "AP_task2",
                    "AP_all", "AP_old", "AP_new"])
        for cond in ("MS-A", "MS-C", "MS-J"):
            cells = [cond]
            n = max((_agg(cond, k)[2] for k in ("AP_all",)), default=0)
            cells.append(n)
            for k in ("AP_task0", "AP_task1", "AP_task2", "AP_all", "AP_old", "AP_new"):
                m, sd, nn = _agg(cond, k)
                cells.append(f"{m:.4f}±{sd:.4f}" if m is not None else "")
            w.writerow(cells)

    # ---- gradient audit v2 summary -----------------------------------------
    gv = os.path.join(out, "gradient_audit_v2_summary.csv")
    with open(gv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed", "stage", "reconstruction_ok",
                    "optimizer_state_source", "predicted_delta_L_old_mean", "manifest"])
        for man in sorted(glob.glob(os.path.join(master, "gradient_audit", "*", "gradient_audit_manifest.json"))):
            d = _load(man) or {}
            w.writerow([d.get("condition"), d.get("seed"), d.get("stage"),
                        d.get("reconstruction_ok"), d.get("optimizer_state_source"),
                        d.get("predicted_delta_L_old_mean"), man])

    # ---- seed-0 oracle attribution -----------------------------------------
    oa = os.path.join(out, "oracle_residual_attribution.csv")
    with open(oa, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["diagnostic", "valid_iod_method", "AP_all", "AP_old", "AP_old_S",
                    "note", "watermark"])
        msc = _load(os.path.join(master, "fixed_eval", "MS-C_seed0_stage2",
                                 "fixed_metrics_cumulative.json"))
        if msc:
            cum = (msc.get("results", {}) or {}).get("cumulative", {})
            w.writerow(["MS-C seed0", "Yes", cum.get("AP_all"), cum.get("AP_old"),
                        cum.get("AP_task0_S", cum.get("AP_small")), "valid baseline", ""])
        for mode in ("ignore", "positive"):
            om = _load(os.path.join(master, "fixed_eval", f"O-{mode}_seed0_stage2",
                                    "fixed_metrics_cumulative.json"))
            cum = (om or {}).get("results", {}).get("cumulative", {}) if om else {}
            w.writerow([f"O-{mode.upper()}", "No - oracle", cum.get("AP_all"),
                        cum.get("AP_old"), cum.get("AP_small"),
                        "ORACLE DIAGNOSTIC", "ORACLE DIAGNOSTIC - NOT A VALID IOD METHOD"])

    # ---- comparison.md -----------------------------------------------------
    n_present = sum(1 for r in by_seed_rows if r["present"])
    with open(os.path.join(out, "comparison.md"), "w") as f:
        f.write("# Multi-stage rolling-teacher + oracle + Gradient Audit v2 -- results\n\n")
        f.write(f"Aggregated from `{master}`.\n\n")
        f.write(f"- valid-method runs present: {n_present}/{len(by_seed_rows)}\n")
        f.write("- Oracle rows are watermarked ORACLE DIAGNOSTIC - NOT A VALID IOD METHOD "
                "and excluded from valid-method means.\n\n")
        f.write("See main_summary.csv, main_summary_by_seed.csv, "
                "gradient_audit_v2_summary.csv, oracle_residual_attribution.csv.\n")

    print(f"[aggregate_ms] wrote main_summary.csv, main_summary_by_seed.csv, "
          f"gradient_audit_v2_summary.csv, oracle_residual_attribution.csv, comparison.md "
          f"-> {out} ({n_present}/{len(by_seed_rows)} valid runs present)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
