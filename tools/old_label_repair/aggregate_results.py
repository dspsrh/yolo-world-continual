#!/usr/bin/env python3
"""Section 20 -- publication-quality three-seed aggregation.

Reads fixed-evaluation metrics for conditions A/B/C/D/J (+ stage0) across seeds
from a master-run directory and writes summary CSVs, the factorial-interaction
table, the headline comparison, and plots. Reports mean +/- std over seeds and
paired seed-wise differences; the factorial interaction is
    I = (D - B) - (C - A) = D - B - C + A
for AP_old / AP_new / AP_all / AP_old_{S,M,L} / F_fixed.

Fixed-eval layout expected (produced by the pipeline via evaluate_fixed.py):
    <master>/fixed_eval/<COND>_seed<S>/fixed_metrics_{old_only,cumulative}.json
with COND in {A,B,C,D,J,stage0}. Missing runs are reported as incomplete rather
than fabricated. Absolute numbers are labelled with the COCO-pretrained
continual-adaptation exposure caveat.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

CONDITIONS = ["A", "B", "C", "D", "J"]
COND_LABEL = {"A": "no_replay", "B": "replay", "C": "label_repair",
              "D": "replay+label_repair", "J": "joint_upper_bound"}


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def collect(master_dir):
    """Return records[cond][seed] = dict(AP_old_cum, AP_new_cum, AP_all_cum,
    AP_old_oldonly, AP_old_S/M/L, competition_gap)."""
    fe = os.path.join(master_dir, "fixed_eval")
    rec = {c: {} for c in CONDITIONS + ["stage0"]}
    for d in sorted(glob.glob(os.path.join(fe, "*_seed*"))):
        base = os.path.basename(d)
        cond = base.split("_seed")[0]
        try:
            seed = int(base.split("_seed")[1].split("_")[0])
        except Exception:
            continue
        if cond not in rec:
            continue
        cum = _load(os.path.join(d, "fixed_metrics_cumulative.json"))
        oo = _load(os.path.join(d, "fixed_metrics_old_only.json"))
        r = rec[cond].setdefault(seed, {})
        if cum and "sets" in cum:
            s = cum["sets"]
            if "all" in s:
                r["AP_all_cum"] = s["all"].get("AP_all")
            if "old" in s:
                r["AP_old_cum"] = s["old"].get("AP_old")
                r["AP_old_S"] = s["old"].get("AP_old_small")
                r["AP_old_M"] = s["old"].get("AP_old_medium")
                r["AP_old_L"] = s["old"].get("AP_old_large")
            if "new" in s:
                r["AP_new_cum"] = s["new"].get("AP_new")
        if oo and "sets" in oo and "old" in oo["sets"]:
            r["AP_old_oldonly"] = oo["sets"]["old"].get("AP_old")
        if r.get("AP_old_oldonly") is not None and r.get("AP_old_cum") is not None:
            r["competition_gap"] = r["AP_old_oldonly"] - r["AP_old_cum"]
    return rec


def _mean_std(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return (None, None, 0)
    m = st.mean(vals)
    s = st.pstdev(vals) if len(vals) > 1 else 0.0
    return (m, s, len(vals))


def _fmt(m, s):
    if m is None:
        return "n/a"
    return f"{m:.4f}\u00b1{s:.4f}"


def aggregate(master_dir, out_dir, seeds, guard=None):
    rec = collect(master_dir)
    os.makedirs(out_dir, exist_ok=True)
    if guard:
        guard(out_dir)

    metrics = ["AP_old_cum", "AP_new_cum", "AP_all_cum", "AP_old_oldonly",
               "AP_old_S", "AP_old_M", "AP_old_L", "competition_gap"]

    # F_fixed[cond][seed] = AP_old_cum(stage0,seed) - AP_old_cum(final,seed)
    f_fixed = {c: {} for c in CONDITIONS}
    for c in CONDITIONS:
        for seed in seeds:
            a0 = rec.get("stage0", {}).get(seed, {}).get("AP_old_cum")
            a1 = rec.get(c, {}).get(seed, {}).get("AP_old_cum")
            if a0 is not None and a1 is not None:
                f_fixed[c][seed] = a0 - a1

    # summary_by_seed.csv
    with open(os.path.join(out_dir, "summary_by_seed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "seed"] + metrics + ["F_fixed"])
        for c in CONDITIONS:
            for seed in seeds:
                r = rec.get(c, {}).get(seed, {})
                w.writerow([c, seed] + [r.get(m) for m in metrics]
                           + [f_fixed[c].get(seed)])

    # summary.csv (mean +/- std over seeds)
    agg = {}
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "n_seeds"] + metrics + ["F_fixed"])
        for c in CONDITIONS:
            row = [c, COND_LABEL[c]]
            ms = {}
            n = max((len(rec.get(c, {})), 0), default=0)
            row.append(len(rec.get(c, {})))
            for m in metrics:
                mm = _mean_std([rec.get(c, {}).get(s, {}).get(m) for s in seeds])
                ms[m] = mm
                row.append(_fmt(mm[0], mm[1]))
            ff = _mean_std([f_fixed[c].get(s) for s in seeds])
            ms["F_fixed"] = ff
            row.append(_fmt(ff[0], ff[1]))
            agg[c] = ms
            w.writerow(row)

    # factorial interactions I = D - B - C + A (paired per seed)
    inter_metrics = ["AP_old_cum", "AP_new_cum", "AP_all_cum",
                     "AP_old_S", "AP_old_M", "AP_old_L"]
    with open(os.path.join(out_dir, "factorial_interactions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "B-A", "C-A", "D-B", "D-C", "interaction_I(D-B-C+A)"])
        interactions = {}
        for m in inter_metrics:
            def diff(x, y):
                vals = []
                for s in seeds:
                    a = rec.get(x, {}).get(s, {}).get(m)
                    b = rec.get(y, {}).get(s, {}).get(m)
                    if a is not None and b is not None:
                        vals.append(a - b)
                return _mean_std(vals)
            I_vals = []
            for s in seeds:
                A = rec.get("A", {}).get(s, {}).get(m)
                B = rec.get("B", {}).get(s, {}).get(m)
                C = rec.get("C", {}).get(s, {}).get(m)
                Dd = rec.get("D", {}).get(s, {}).get(m)
                if None not in (A, B, C, Dd):
                    I_vals.append(Dd - B - C + A)
            ba, ca, db, dc, ii = (diff("B", "A"), diff("C", "A"), diff("D", "B"),
                                  diff("D", "C"), _mean_std(I_vals))
            interactions[m] = ii
            w.writerow([m, _fmt(*ba[:2]), _fmt(*ca[:2]), _fmt(*db[:2]),
                        _fmt(*dc[:2]), _fmt(*ii[:2])])

    # efficiency & storage (best-effort from run dirs)
    _efficiency_csv(master_dir, out_dir, seeds)

    # headline comparison.md
    _write_comparison_md(out_dir, agg, seeds, rec)

    # plots (best-effort)
    try:
        _plots(out_dir, agg)
    except Exception as e:
        print(f"[aggregate] WARN: plots failed: {e}")

    completeness = {c: len(rec.get(c, {})) for c in CONDITIONS}
    print(f"[aggregate] seeds-per-condition: {completeness} -> {out_dir}")
    return {"completeness": completeness}


def _efficiency_csv(master_dir, out_dir, seeds):
    rows = []
    for c, sub in (("C", "C"), ("D", "D")):
        for s in seeds:
            wd = glob.glob(os.path.join(master_dir, "runs", f"{sub}_seed{s}*"))
            wd = wd[0] if wd else None
            timing = _load(os.path.join(wd, "timing.json")) if wd else None
            gpu = _load(os.path.join(wd, "gpu_peak.json")) if wd else None
            rows.append({"condition": c, "seed": s,
                         "train_seconds": (timing or {}).get("train_seconds"),
                         "peak_gpu_bytes": (gpu or {}).get("peak_alloc_bytes")})
    with open(os.path.join(out_dir, "efficiency_and_storage.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "seed", "train_seconds",
                                          "peak_gpu_bytes"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _write_comparison_md(out_dir, agg, seeds, rec):
    lines = ["# Old-object label repair x object-crop replay -- results",
             "", f"Seeds: {seeds}. Mean +/- std over seeds; paired factorial design.",
             "",
             "> Absolute numbers carry the COCO-pretrained continual-adaptation",
             "> exposure caveat (init = Ultralytics COCO-80 detection pretrain);",
             "> the A/B/C/D comparison is controlled (identical exposure).", "",
             "## Headline (fixed evaluation, cumulative prompt)", "",
             "| Condition | AP_old | AP_new | AP_all | F_fixed | AP_old_S | AP_old_M | AP_old_L | comp_gap |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        a = agg.get(c, {})
        def g(m):
            mm = a.get(m, (None, None, 0))
            return _fmt(mm[0], mm[1])
        lines.append(f"| {c} ({COND_LABEL[c]}) | {g('AP_old_cum')} | {g('AP_new_cum')} "
                     f"| {g('AP_all_cum')} | {g('F_fixed')} | {g('AP_old_S')} "
                     f"| {g('AP_old_M')} | {g('AP_old_L')} | {g('competition_gap')} |")
    lines += ["", "See `factorial_interactions.csv` for I = D - B - C + A, "
              "`summary_by_seed.csv` for paired per-seed values, and "
              "`efficiency_and_storage.csv`.", "",
              "Incomplete conditions (seeds found): "
              + ", ".join(f"{c}={len(rec.get(c, {}))}" for c in CONDITIONS)]
    with open(os.path.join(out_dir, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def _plots(out_dir, agg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs = os.path.join(out_dir, "figures")
    os.makedirs(figs, exist_ok=True)
    for metric in ("AP_old_cum", "AP_new_cum", "AP_all_cum"):
        xs, ys, es = [], [], []
        for c in CONDITIONS:
            mm = agg.get(c, {}).get(metric, (None, None, 0))
            if mm[0] is not None:
                xs.append(c); ys.append(mm[0]); es.append(mm[1])
        if not xs:
            continue
        plt.figure(figsize=(5, 3))
        plt.bar(xs, ys, yerr=es, capsize=4)
        plt.title(metric); plt.tight_layout()
        plt.savefig(os.path.join(figs, f"{metric}.png"), dpi=120)
        plt.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master-run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    guard = None
    try:
        sys.path.insert(0, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..",
            "scripts", "object_crop_replay"))
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass
    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    aggregate(args.master_run_dir, os.path.abspath(args.out_dir), seeds, guard=guard)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
