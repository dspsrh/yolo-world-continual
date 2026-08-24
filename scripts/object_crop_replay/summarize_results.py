#!/usr/bin/env python3
"""Aggregate results across seeds/conditions and emit CSVs, plots and a
comparison report (Section 30).

Reads the master-run layout produced by master_pipeline.sh:
  runs/stage0_seed{S}/eval_stage0/metrics.json                (base @ intro)
  runs/{cond}_seed{S}_stage1/eval_stage1/metrics.json         (final)
  runs/{cond}_seed{S}_stage1/{timing.json,gpu_peak.json,replay_statistics.json}
where cond in {no_replay, replay}.

Forgetting (Section 16): for each base class c,
  forgetting_c = AP_c(after stage 0) - AP_c(after final stage).
Reported as mean over old classes.  Conclusions are stated conservatively.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONDITIONS = ["no_replay", "replay"]


def _load(path):
    try:
        return json.load(open(path))
    except Exception:
        return None


def per_class_ap_map(metrics):
    """coco_id -> AP from an eval metrics.json per_class_table."""
    out = {}
    for row in metrics.get("per_class_table", []):
        out[int(row["coco_id"])] = float(row["AP"])
    return out


def collect(master, seeds):
    runs = os.path.join(master, "runs")
    data = {"stage0": {}, "no_replay": {}, "replay": {}, "seeds_found": []}
    for s in seeds:
        s0 = _load(os.path.join(runs, f"stage0_seed{s}", "eval_stage0", "metrics.json"))
        if s0 is None:
            continue
        data["seeds_found"].append(s)
        data["stage0"][s] = s0
        for cond in CONDITIONS:
            m = _load(os.path.join(runs, f"{cond}_seed{s}_stage1", "eval_stage1", "metrics.json"))
            timing = _load(os.path.join(runs, f"{cond}_seed{s}_stage1", "timing.json")) or {}
            gpu = _load(os.path.join(runs, f"{cond}_seed{s}_stage1", "gpu_peak.json")) or {}
            replay = _load(os.path.join(runs, f"{cond}_seed{s}_stage1", "replay_statistics.json")) or {}
            if m is not None:
                data[cond][s] = dict(metrics=m, timing=timing, gpu=gpu, replay=replay)
    return data


def forgetting_for(stage0_metrics, final_metrics):
    ap0 = per_class_ap_map(stage0_metrics)          # base classes @ intro
    apf = per_class_ap_map(final_metrics)
    old_ids = [int(r["coco_id"]) for r in final_metrics["per_class_table"]
               if r["membership"] == "old"]
    per = {c: ap0.get(c, 0.0) - apf.get(c, 0.0) for c in old_ids if c in ap0}
    mean = float(np.mean(list(per.values()))) if per else 0.0
    return mean, per


def _agg(vals):
    a = np.array(vals, dtype=float)
    return (float(a.mean()), float(a.std())) if a.size else (float("nan"), float("nan"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--master-run-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    os.makedirs(args.out, exist_ok=True)
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    data = collect(args.master_run_dir, seeds)
    found = data["seeds_found"]
    if not found:
        print("[summarize] no completed runs found yet", file=sys.stderr)

    # per-seed table
    rows = []
    for cond in CONDITIONS:
        for s in found:
            if s not in data[cond] or s not in data["stage0"]:
                continue
            m = data[cond][s]["metrics"]
            fmean, _ = forgetting_for(data["stage0"][s], m)
            rows.append(dict(
                condition=cond, seed=s,
                AP_old=m["AP_old"], AP_new=m["AP_new"], AP_all=m["AP_all"],
                AP50=m["AP50"], AP75=m["AP75"],
                AP_small=m["AP_small"], AP_medium=m["AP_medium"], AP_large=m["AP_large"],
                forgetting=fmean,
                train_seconds=data[cond][s]["timing"].get("train_seconds"),
                peak_gpu_mb=(data[cond][s]["gpu"].get("peak_alloc_bytes", 0) or 0) / 1e6,
                replay_inserted=data[cond][s]["replay"].get("inserted"),
            ))

    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

    # aggregate mean/std by condition
    agg_rows = []
    for cond in CONDITIONS:
        cr = [r for r in rows if r["condition"] == cond]
        if not cr:
            continue
        rec = {"condition": cond, "n_seeds": len(cr)}
        for k in ("AP_old", "AP_new", "AP_all", "AP50", "AP75",
                  "AP_small", "AP_medium", "AP_large", "forgetting",
                  "train_seconds", "peak_gpu_mb"):
            mu, sd = _agg([r[k] for r in cr if r[k] is not None])
            rec[f"{k}_mean"] = mu
            rec[f"{k}_std"] = sd
        agg_rows.append(rec)
    with open(os.path.join(args.out, "summary_by_stage.csv"), "w", newline="") as f:
        if agg_rows:
            w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
            w.writeheader(); w.writerows(agg_rows)

    # per-class comparison (mean AP per class across seeds, both conditions)
    per_class = {}
    for cond in CONDITIONS:
        for s in found:
            if s not in data[cond]:
                continue
            for r in data[cond][s]["metrics"]["per_class_table"]:
                cid = int(r["coco_id"])
                per_class.setdefault(cid, {"name": r["name"], "membership": r["membership"],
                                           "no_replay": [], "replay": []})
                per_class[cid][cond].append(float(r["AP"]))
    with open(os.path.join(args.out, "per_class_comparison.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coco_id", "name", "membership", "no_replay_AP", "replay_AP", "delta"])
        for cid, d in sorted(per_class.items()):
            nr = np.mean(d["no_replay"]) if d["no_replay"] else float("nan")
            rp = np.mean(d["replay"]) if d["replay"] else float("nan")
            w.writerow([cid, d["name"], d["membership"], f"{nr:.4f}", f"{rp:.4f}",
                        f"{(rp - nr):.4f}" if d["no_replay"] and d["replay"] else ""])

    _plots(data, found, agg_rows, per_class, fig_dir)
    _report(args, data, found, agg_rows, per_class)
    print(f"[summarize] wrote CSVs + {len(os.listdir(fig_dir))} figures + comparison.md -> {args.out}")
    return 0


def _plots(data, found, agg_rows, per_class, fig_dir):
    amap = {r["condition"]: r for r in agg_rows}
    if amap:
        # AP_old / AP_new / AP_all bars
        for metric in ("AP_old", "AP_new", "AP_all", "forgetting",
                       "AP_small", "AP_medium", "AP_large",
                       "train_seconds", "peak_gpu_mb"):
            fig, ax = plt.subplots(figsize=(5, 4))
            conds = [c for c in CONDITIONS if c in amap]
            means = [amap[c][f"{metric}_mean"] for c in conds]
            stds = [amap[c][f"{metric}_std"] for c in conds]
            ax.bar(conds, means, yerr=stds, capsize=6,
                   color=["#888", "#2a7"])
            ax.set_title(f"{metric} (mean +/- std over seeds)")
            ax.set_ylabel(metric)
            fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"{metric}.png"), dpi=110)
            plt.close(fig)

    # per-class AP delta (replay - no_replay), old classes
    old = [(cid, d) for cid, d in per_class.items() if d["membership"] == "old"
           and d["no_replay"] and d["replay"]]
    if old:
        old.sort(key=lambda x: np.mean(x[1]["replay"]) - np.mean(x[1]["no_replay"]))
        names = [d["name"] for _, d in old]
        deltas = [np.mean(d["replay"]) - np.mean(d["no_replay"]) for _, d in old]
        fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.22)))
        ax.barh(names, deltas, color=["#c33" if x < 0 else "#2a7" for x in deltas])
        ax.set_title("Per old-class AP delta (replay - no_replay)")
        ax.axvline(0, color="k", lw=0.8)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "per_class_delta_old.png"), dpi=110)
        plt.close(fig)

    # replay class + size distribution (from replay condition stats)
    for s in found:
        rp = data["replay"].get(s, {}).get("replay", {})
        if rp.get("per_class_inserted"):
            cls = rp["per_class_inserted"]
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ks = sorted(cls, key=lambda k: int(k))
            ax.bar(ks, [cls[k] for k in ks], color="#279")
            ax.set_title(f"Replay insertions by class (seed {s})")
            ax.set_xlabel("contiguous class id"); ax.tick_params(axis="x", labelsize=5, rotation=90)
            fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"replay_class_dist_seed{s}.png"), dpi=110)
            plt.close(fig)
        if rp.get("per_size_inserted"):
            sz = rp["per_size_inserted"]
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.bar(list(sz.keys()), list(sz.values()), color="#279")
            ax.set_title(f"Replay insertions by size (seed {s})")
            fig.tight_layout(); fig.savefig(os.path.join(fig_dir, f"replay_size_dist_seed{s}.png"), dpi=110)
            plt.close(fig)
        break


def _report(args, data, found, agg_rows, per_class):
    amap = {r["condition"]: r for r in agg_rows}
    lines = ["# Minimal ABR-inspired Object-Crop Replay -- Results\n",
             "Model: YOLO-World with YOLOv12s backbone (yolo_world_test).",
             "Protocol: COCO 40+40 class-incremental (2 stages), recovered from yolo_iod.",
             f"Seeds completed: {found}\n",
             "> The ONLY methodological difference between conditions is minimal",
             "> ABR-inspired object-crop replay. No KD/CPR/IKS/ERD/GDA/teacher/",
             "> pseudo-labels are used.\n",
             "## Aggregate (mean +/- std over seeds)\n",
             "| condition | AP_all | AP_old | AP_new | forgetting | AP_s | AP_m | AP_l | train_s | peak_gpu_MB |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDITIONS:
        if c not in amap:
            continue
        r = amap[c]
        def f(k):
            return f"{r[k+'_mean']:.4f}±{r[k+'_std']:.4f}"
        lines.append(f"| {c} | {f('AP_all')} | {f('AP_old')} | {f('AP_new')} | "
                     f"{f('forgetting')} | {f('AP_small')} | {f('AP_medium')} | "
                     f"{f('AP_large')} | {r['train_seconds_mean']:.0f} | {r['peak_gpu_mb_mean']:.0f} |")

    if "no_replay" in amap and "replay" in amap:
        nr, rp = amap["no_replay"], amap["replay"]
        d_old = rp["AP_old_mean"] - nr["AP_old_mean"]
        d_new = rp["AP_new_mean"] - nr["AP_new_mean"]
        d_all = rp["AP_all_mean"] - nr["AP_all_mean"]
        d_forget = rp["forgetting_mean"] - nr["forgetting_mean"]
        lines += ["\n## Effect of replay (replay - no_replay)\n",
                  f"- AP_old: {d_old:+.4f}",
                  f"- AP_new: {d_new:+.4f}",
                  f"- AP_all: {d_all:+.4f}",
                  f"- forgetting: {d_forget:+.4f} (negative = less forgetting)\n",
                  "## Conclusion (stated conservatively)\n"]
        concl = []
        concl.append(f"- Replay {'REDUCES' if d_forget < 0 else 'does not reduce'} "
                     f"mean forgetting of old classes ({d_forget:+.4f}).")
        concl.append(f"- Old-class retention (AP_old) {'improves' if d_old > 0 else 'does not improve'} "
                     f"with replay ({d_old:+.4f}).")
        concl.append(f"- New-class learning (AP_new) change: {d_new:+.4f} "
                     f"({'acceptable' if d_new > -0.02 else 'notably reduced'}).")
        concl.append(f"- Overall AP_all change: {d_all:+.4f}.")
        concl.append("- Interpret absolute numbers with the documented leakage caveat "
                     "(COCO-pretrained backbone init); the A-vs-B comparison is controlled.")
        lines += concl
    else:
        lines += ["\n_(Aggregation will be completed when both conditions finish for >=1 seed.)_"]

    lines += ["\n## Figures\n", "See `figures/` (AP_old/new/all, forgetting, size APs, "
              "per-class delta, replay distributions, training time, peak GPU memory)."]
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
