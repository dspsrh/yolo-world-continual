#!/usr/bin/env python3
"""Generate publication figures for the label-repair x object-crop-replay report.

Reads the aggregated CSVs (results/old_label_repair/) + the master-run diagnostics
(offline missing-label + gradient) and writes a rich figure set into
results/old_label_repair/figures/. Offline; matplotlib Agg. Robust to missing data.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COND_ORDER = ["A", "B", "C", "D", "J"]
COND_LABEL = {"A": "A\nno-replay", "B": "B\nreplay", "C": "C\nlabel-repair",
              "D": "D\nreplay+LR", "J": "J\njoint UB"}
COLORS = {"A": "#9aa7b8", "B": "#4c78a8", "C": "#e4572e", "D": "#f2a900", "J": "#2a9d5c"}


def parse_ms(s):
    """'0.4366±0.0012' -> (0.4366, 0.0012); 'n/a' -> (nan, 0)."""
    if s is None or "n/a" in str(s):
        return (float("nan"), 0.0)
    s = str(s).replace("\u00b1", "+/-")
    if "+/-" in s:
        m, e = s.split("+/-")
        return (float(m), float(e))
    try:
        return (float(s), 0.0)
    except ValueError:
        return (float("nan"), 0.0)


def load_summary(rd):
    out = {}
    with open(os.path.join(rd, "summary.csv")) as f:
        for r in csv.DictReader(f):
            out[r["condition"]] = r
    return out


def _bar(ax, conds, means, errs, title, ylabel, colors=None):
    x = np.arange(len(conds))
    ax.bar(x, means, yerr=errs, capsize=4,
           color=[COLORS.get(c, "#888") for c in conds] if colors is None else colors)
    ax.set_xticks(x)
    ax.set_xticklabels([COND_LABEL.get(c, c) for c in conds], fontsize=8)
    ax.set_title(title, fontsize=11, weight="bold")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for xi, m in zip(x, means):
        if not np.isnan(m):
            ax.text(xi, m, f"{m:.3f}", ha="center", va="bottom", fontsize=7.5)


def fig_headline(summ, figs):
    conds = [c for c in COND_ORDER if c in summ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, key, title in zip(
            axes, ["AP_old_cum", "AP_new_cum", "AP_all_cum"],
            ["AP_old (base-40 retention)", "AP_new (novel-40)", "AP_all (all 80)"]):
        ms = [parse_ms(summ[c][key]) for c in conds]
        _bar(ax, conds, [m[0] for m in ms], [m[1] for m in ms], title, "AP")
    fig.suptitle("Fixed evaluation (cumulative 80-class prompt), mean\u00b1std over seeds 0/1/2",
                 fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(figs, "headline_ap.png"), dpi=140)
    plt.close(fig)


def fig_forgetting(summ, figs):
    conds = [c for c in COND_ORDER if c in summ]
    ms = [parse_ms(summ[c]["F_fixed"]) for c in conds]
    fig, ax = plt.subplots(figsize=(6, 4))
    _bar(ax, conds, [m[0] for m in ms], [m[1] for m in ms],
         "Fixed forgetting  F_fixed = AP_old(stage0) \u2212 AP_old(final)  (\u2193 better)",
         "F_fixed (AP units)")
    ax.axhline(0, color="k", lw=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "forgetting.png"), dpi=140)
    plt.close(fig)


def fig_size(summ, figs):
    conds = [c for c in COND_ORDER if c in summ]
    sizes = [("AP_old_S", "small"), ("AP_old_M", "medium"), ("AP_old_L", "large")]
    x = np.arange(len(sizes)); w = 0.16
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, c in enumerate(conds):
        vals = [parse_ms(summ[c][k])[0] for k, _ in sizes]
        errs = [parse_ms(summ[c][k])[1] for k, _ in sizes]
        ax.bar(x + (i - len(conds) / 2) * w + w / 2, vals, w, yerr=errs, capsize=3,
               label=c, color=COLORS.get(c, "#888"))
    ax.set_xticks(x); ax.set_xticklabels([s for _, s in sizes])
    ax.set_ylabel("AP_old"); ax.set_title("Old-class AP by object size (fixed eval)",
                                          fontsize=11, weight="bold")
    ax.legend(ncol=5, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "ap_old_size.png"), dpi=140)
    plt.close(fig)


def fig_interaction(rd, figs):
    rows = {}
    with open(os.path.join(rd, "factorial_interactions.csv")) as f:
        for r in csv.DictReader(f):
            rows[r["metric"]] = r
    metrics = ["AP_old_cum", "AP_all_cum", "AP_new_cum", "AP_old_S", "AP_old_M", "AP_old_L"]
    cols = ["B-A", "C-A", "D-B", "D-C", "interaction_I(D-B-C+A)"]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(metrics)); w = 0.15
    palette = ["#4c78a8", "#e4572e", "#f2a900", "#54a24b", "#b279a2"]
    for i, col in enumerate(cols):
        vals = [parse_ms(rows.get(m, {}).get(col))[0] for m in metrics]
        ax.bar(x + (i - len(cols) / 2) * w + w / 2, vals, w, label=col, color=palette[i])
    ax.set_xticks(x); ax.set_xticklabels(metrics, rotation=20, fontsize=8)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("\u0394 AP (paired, seed-mean)")
    ax.set_title("Factorial contrasts and interaction  I = (D\u2212B) \u2212 (C\u2212A) = D\u2212B\u2212C+A",
                 fontsize=11, weight="bold")
    ax.legend(ncol=5, fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "factorial_interaction.png"), dpi=140)
    plt.close(fig)


def fig_pseudo_recovery(master, figs):
    seeds = []
    for s in (0, 1, 2):
        p = os.path.join(master, "diagnostics", f"offline_seed{s}",
                         "offline_missing_label_diagnostics.json")
        if os.path.exists(p):
            seeds.append(json.load(open(p)))
    if not seeds:
        return None
    def avg(k):
        return np.mean([d["counts"][k] for d in seeds])
    hidden = avg("hidden_total")
    parts = [avg("recovered_pseudo"), avg("ignore_covered"),
             avg("background") - 0, avg("teacher_miss")]
    # background includes teacher_miss objects (miss -> background); show miss separately
    recovered = avg("recovered_pseudo"); ignore = avg("ignore_covered")
    miss = avg("teacher_miss"); bg = avg("background")
    detected_bg = max(bg - miss, 0)  # background but teacher saw something below thresholds
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    labels = ["recovered\n(pseudo-pos)", "ignore\nregion", "background\n(teacher<\u03c4)", "teacher\nmiss"]
    vals = [recovered, ignore, detected_bg, miss]
    cols = ["#2a9d5c", "#f2a900", "#9aa7b8", "#c44"]
    ax.bar(labels, vals, color=cols)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v/hidden*100:.0f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("hidden old objects (avg/seed)")
    ax.set_title(f"Fate of {hidden:.0f} hidden old objects on stage-1 train images\n"
                 "(offline diagnostic only)", fontsize=10.5, weight="bold")
    ax.grid(axis="y", alpha=0.3)
    # held-out pseudo precision/recall from thresholds
    ax2 = axes[1]
    precs, recs = [], []
    for s in (0, 1, 2):
        tp = os.path.join(master, "thresholds", f"seed_{s}", "thresholds.json")
        if os.path.exists(tp):
            q = json.load(open(tp))["held_out_quality"]["overall"]
            precs.append(q["precision"]); recs.append(q["recall"])
    ax2.bar(["held-out\nprecision", "held-out\nrecall", "offline\nrecall"],
            [np.mean(precs) if precs else 0, np.mean(recs) if recs else 0,
             recovered / hidden],
            color=["#4c78a8", "#e4572e", "#e4572e"])
    ax2.axhline(0.90, color="k", ls="--", lw=0.8, label="0.90 precision target")
    ax2.axhline(0.85, color="grey", ls=":", lw=0.8, label="0.85 advancement gate")
    ax2.set_ylim(0, 1); ax2.set_ylabel("fraction")
    ax2.set_title("Pseudo-label quality (frozen thresholds)", fontsize=10.5, weight="bold")
    ax2.legend(fontsize=7.5); ax2.grid(axis="y", alpha=0.3)
    for i, v in enumerate([np.mean(precs) if precs else 0, np.mean(recs) if recs else 0,
                           recovered / hidden]):
        ax2.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "pseudo_recovery.png"), dpi=140)
    plt.close(fig)
    return {"hidden": hidden, "recovered": recovered, "ignore": ignore,
            "miss": miss, "background": bg,
            "held_out_precision": float(np.mean(precs)) if precs else None,
            "held_out_recall": float(np.mean(recs)) if recs else None}


def fig_gradient_conflict(master, figs):
    """Conflict frequency + mean cosine per (group, pair) for C and D."""
    groups_order = ["late_backbone", "neck_p3", "neck_p4", "neck_p5",
                    "cls_head", "box_dfl_head"]
    data = {}  # cond -> {(group,pair): [cosines]}
    for cond in ("C", "D"):
        agg = defaultdict(list)
        for s in (0, 1, 2):
            p = os.path.join(master, "diagnostics", f"grad_{cond}_seed{s}",
                             "gradient_diagnostics.csv")
            if not os.path.exists(p):
                continue
            with open(p) as f:
                for r in csv.DictReader(f):
                    if r["status"] != "ok" or r["cosine"] in ("", "None"):
                        continue
                    pair = f"{r['source_a'].replace('L_','')}\u2013{r['source_b'].replace('L_','')}"
                    agg[(r["group"], pair)].append(float(r["cosine"]))
        data[cond] = agg
    # build matrix of mean cosine (rows=groups, cols=pairs) for C and D
    pairs = sorted({k[1] for cond in data for k in data[cond]})
    if not pairs:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, cond in zip(axes, ("C", "D")):
        rows_g = [g for g in groups_order if any(k[0] == g for k in data[cond])]
        M = np.full((len(rows_g), len(pairs)), np.nan)
        for i, g in enumerate(rows_g):
            for j, pr in enumerate(pairs):
                vals = data[cond].get((g, pr))
                if vals:
                    M[i, j] = np.mean(vals)
        im = ax.imshow(M, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(pairs))); ax.set_xticklabels(pairs, rotation=25, fontsize=7.5)
        ax.set_yticks(range(len(rows_g))); ax.set_yticklabels(rows_g, fontsize=8)
        ax.set_title(f"Cond {cond}: mean gradient cosine\n(source pairs \u00d7 param group)",
                     fontsize=10, weight="bold")
        for i in range(len(rows_g)):
            for j in range(len(pairs)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i,j]:+.2f}", ha="center", va="center",
                            fontsize=7, color="k")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Non-interventional gradient diagnostics (cos<0 = conflict; blue=aligned, red=conflict)",
                 fontsize=11, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(figs, "gradient_conflict.png"), dpi=140)
    plt.close(fig)
    return {"pairs": pairs}


def fig_efficiency(rd, figs):
    rows = []
    p = os.path.join(rd, "efficiency_and_storage.csv")
    if not os.path.exists(p):
        return
    with open(p) as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(list)
    for r in rows:
        if r.get("train_seconds"):
            by[r["condition"]].append((float(r["train_seconds"]),
                                       float(r["peak_gpu_bytes"] or 0)))
    conds = sorted(by)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    t_means = [np.mean([v[0] for v in by[c]]) / 60 for c in conds]
    g_means = [np.mean([v[1] for v in by[c]]) / 1e6 for c in conds]
    axes[0].bar(conds, t_means, color=[COLORS.get(c, "#888") for c in conds])
    axes[0].set_ylabel("minutes"); axes[0].set_title("Stage-1 training time (per run)",
                                                     fontsize=11, weight="bold")
    for i, v in enumerate(t_means):
        axes[0].text(i, v, f"{v:.0f}m", ha="center", va="bottom", fontsize=8)
    axes[1].bar(conds, g_means, color=[COLORS.get(c, "#888") for c in conds])
    axes[1].set_ylabel("MB"); axes[1].set_title("Peak GPU memory (per run)",
                                                fontsize=11, weight="bold")
    for i, v in enumerate(g_means):
        axes[1].text(i, v, f"{v:.0f}", ha="center", va="bottom", fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "efficiency.png"), dpi=140)
    plt.close(fig)


def fig_per_seed(rd, figs):
    rows = []
    with open(os.path.join(rd, "summary_by_seed.csv")) as f:
        rows = list(csv.DictReader(f))
    by = defaultdict(dict)
    for r in rows:
        try:
            by[r["condition"]][int(r["seed"])] = float(r["AP_old_cum"])
        except (ValueError, TypeError):
            pass
    conds = [c for c in COND_ORDER if c in by]
    seeds = sorted({s for c in conds for s in by[c]})
    x = np.arange(len(conds)); w = 0.25
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, s in enumerate(seeds):
        ax.bar(x + (i - len(seeds) / 2) * w + w / 2,
               [by[c].get(s, 0) for c in conds], w, label=f"seed {s}")
    ax.set_xticks(x); ax.set_xticklabels(conds)
    ax.set_ylabel("AP_old (cumulative prompt)")
    ax.set_title("Per-seed AP_old consistency", fontsize=11, weight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "per_seed_ap_old.png"), dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------
# Detailed per-class + prompt-mode + gradient tables/figures
# --------------------------------------------------------------------------
def load_per_class(master, conds=("A", "B", "C", "D", "J"), seeds=(0, 1, 2)):
    """Return {cond: {coco_id: {'name','AP','AP_s','AP_m','AP_l'}}} averaged over
    seeds, from the cumulative fixed-eval per-class tables (old classes)."""
    out = {}
    for c in conds:
        rows = defaultdict(lambda: defaultdict(list))
        names = {}
        for s in seeds:
            p = os.path.join(master, "fixed_eval", f"{c}_seed{s}",
                             "fixed_metrics_cumulative.json")
            if not os.path.exists(p):
                continue
            d = json.load(open(p))
            # OLD classes only: the 'old' set's per-class table is the 40 base classes
            for r in d.get("sets", {}).get("old", {}).get("per_class_table", []):
                if r.get("membership") != "old":
                    continue
                cid = int(r["coco_id"]); names[cid] = r["name"]
                for k in ("AP", "AP_s", "AP_m", "AP_l", "AP50", "AP75"):
                    if r.get(k) is not None:
                        rows[cid][k].append(float(r[k]))
        out[c] = {cid: {"name": names[cid],
                        **{k: float(np.mean(v)) for k, v in d.items()}}
                  for cid, d in rows.items()}
    return out


def export_per_class_csv(pc, rd):
    """Per-class A vs B vs C vs D vs J old-class AP -> per_class_comparison.csv."""
    old_ids = sorted(pc.get("C", {}).keys(),
                     key=lambda i: pc["C"][i]["AP"], reverse=True)
    path = os.path.join(rd, "per_class_comparison.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coco_id", "name", "membership",
                    "A_AP", "B_AP", "C_AP", "D_AP", "J_AP", "C_minus_A"])
        # old classes first (sorted by C AP), then new
        c_old = pc.get("C", {})
        # membership: old if in the first 40 contiguous; infer from J/C set overlap
        for cid in old_ids:
            row = [cid, pc["C"][cid]["name"], "old"]
            for cond in ("A", "B", "C", "D", "J"):
                row.append(f"{pc.get(cond, {}).get(cid, {}).get('AP', float('nan')):.4f}")
            row.append(f"{pc.get('C', {}).get(cid, {}).get('AP', 0) - pc.get('A', {}).get(cid, {}).get('AP', 0):+.4f}")
            w.writerow(row)
    return path


def fig_per_class_recovery(pc, figs, topn=20):
    """Top-N old classes by C AP: A vs C vs J bars (recovery)."""
    if "C" not in pc or not pc["C"]:
        return None
    ids = sorted(pc["C"].keys(), key=lambda i: pc["C"][i]["AP"], reverse=True)[:topn]
    names = [pc["C"][i]["name"] for i in ids]
    y = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(9, 8))
    h = 0.26
    for off, cond, col in [(-h, "A", COLORS["A"]), (0, "C", COLORS["C"]), (h, "J", COLORS["J"])]:
        vals = [pc.get(cond, {}).get(i, {}).get("AP", 0) for i in ids]
        ax.barh(y + off, vals, h, label=cond, color=col)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("AP (fixed eval, cumulative prompt)")
    ax.set_title(f"Top-{topn} old-class recovery: A (none) vs C (label-repair) vs J (joint)",
                 fontsize=11, weight="bold")
    ax.legend(); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "per_class_recovery.png"), dpi=140)
    plt.close(fig)
    return True


def fig_prompt_mode(master, figs, seeds=(0, 1, 2)):
    """AP_old under old-only prompt vs cumulative prompt (competition gap)."""
    conds = ["A", "B", "C", "D", "J"]
    oo, cum = {}, {}
    for c in conds:
        oo_v, cum_v = [], []
        for s in seeds:
            base = os.path.join(master, "fixed_eval", f"{c}_seed{s}")
            po = os.path.join(base, "fixed_metrics_old_only.json")
            pc = os.path.join(base, "fixed_metrics_cumulative.json")
            if os.path.exists(po):
                oo_v.append(json.load(open(po))["sets"]["old"]["AP_old"])
            if os.path.exists(pc):
                cum_v.append(json.load(open(pc))["sets"]["old"]["AP_old"])
        if oo_v:
            oo[c] = np.mean(oo_v)
        if cum_v:
            cum[c] = np.mean(cum_v)
    present = [c for c in conds if c in oo and c in cum]
    x = np.arange(len(present)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar(x - w / 2, [oo[c] for c in present], w, label="old-only prompt (40)",
           color="#4c78a8")
    ax.bar(x + w / 2, [cum[c] for c in present], w, label="cumulative prompt (80)",
           color="#e4572e")
    ax.set_xticks(x); ax.set_xticklabels(present)
    ax.set_ylabel("AP_old"); ax.set_title("Old-class AP: old-only vs cumulative prompt "
                                          "(competition gap \u2248 0)", fontsize=10.5, weight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(figs, "prompt_mode.png"), dpi=140)
    plt.close(fig)
    return True


def aggregate_gradient(master, seeds=(0, 1, 2)):
    """Return {cond: {(group,pair): dict(cos_mean,cos_std,conflict_freq,nr_mean,n)}}
    and component magnitudes."""
    out = {}
    comps = {}
    for cond in ("C", "D"):
        agg = defaultdict(lambda: {"cos": [], "conf": [], "nr": []})
        cvals = defaultdict(list)
        for s in seeds:
            base = os.path.join(master, "diagnostics", f"grad_{cond}_seed{s}")
            csvp = os.path.join(base, "gradient_diagnostics.csv")
            jsp = os.path.join(base, "gradient_diagnostics.json")
            if os.path.exists(csvp):
                for r in csv.DictReader(open(csvp)):
                    if r["status"] != "ok" or r["cosine"] in ("", "None"):
                        continue
                    key = (r["group"], f"{r['source_a']}|{r['source_b']}")
                    agg[key]["cos"].append(float(r["cosine"]))
                    agg[key]["conf"].append(1 if r["conflict"] == "True" else 0)
                    if r["norm_ratio"] not in ("", "None"):
                        agg[key]["nr"].append(float(r["norm_ratio"]))
            if os.path.exists(jsp):
                for sm in json.load(open(jsp)).get("summaries", []):
                    for k, v in sm.get("components", {}).items():
                        cvals[k].append(v)
        out[cond] = {k: {"cos_mean": float(np.mean(v["cos"])),
                         "cos_std": float(np.std(v["cos"])),
                         "conflict_freq": float(np.mean(v["conf"])),
                         "nr_mean": float(np.mean(v["nr"])) if v["nr"] else float("nan"),
                         "n": len(v["cos"])}
                     for k, v in agg.items()}
        comps[cond] = {k: float(np.mean(v)) for k, v in cvals.items()}
    return out, comps


def export_gradient_csv(grad, rd):
    path = os.path.join(rd, "gradient_conflicts.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "param_group", "source_pair", "mean_cosine",
                    "cosine_std", "conflict_freq", "mean_norm_ratio", "n_samples"])
        for cond in grad:
            for (grp, pair), d in sorted(grad[cond].items()):
                w.writerow([cond, grp, pair.replace("|", " vs "),
                            f"{d['cos_mean']:.4f}", f"{d['cos_std']:.4f}",
                            f"{d['conflict_freq']:.4f}",
                            f"{d['nr_mean']:.4f}" if d['nr_mean'] == d['nr_mean'] else "nan",
                            d["n"]])
    return path


PAIR_SHORT = {"L_new_gt|L_pseudo_old": "new vs pseudo",
              "L_new_gt|L_replay_old": "new vs replay",
              "L_pseudo_old|L_replay_old": "pseudo vs replay",
              "L_background|L_pseudo+L_replay": "bg vs pseudo+replay"}
GROUP_ORDER = ["neck_p3", "neck_p4", "neck_p5", "cls_head", "box_dfl_head"]


def fig_gradient_detail(grad, comps, figs):
    """Multi-panel: mean cosine per group for the 2 key pairs (C vs D),
    conflict frequency, norm ratio, and source-loss component magnitudes."""
    if not grad.get("C"):
        return None
    pairs = ["L_new_gt|L_pseudo_old", "L_background|L_pseudo+L_replay"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # (a) mean cosine per group, new vs pseudo (C vs D)
    def panel_cos(ax, pair, title):
        groups = [g for g in GROUP_ORDER if (g, pair) in grad["C"]]
        x = np.arange(len(groups)); w = 0.38
        for i, cond in enumerate(("C", "D")):
            vals = [grad[cond].get((g, pair), {}).get("cos_mean", np.nan) for g in groups]
            errs = [grad[cond].get((g, pair), {}).get("cos_std", 0) for g in groups]
            ax.bar(x + (i - 0.5) * w, vals, w, yerr=errs, capsize=3,
                   label=f"cond {cond}", color=COLORS[cond])
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, fontsize=8)
        ax.set_ylabel("mean cosine"); ax.set_title(title, fontsize=10, weight="bold")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    panel_cos(axes[0, 0], "L_new_gt|L_pseudo_old",
              "cos(g_new, g_pseudo)  \u2014 aligned (>0) = pseudo reinforces new")
    panel_cos(axes[0, 1], "L_background|L_pseudo+L_replay",
              "cos(g_background, g_pseudo+g_replay)  \u2014 <0 = forgetting pressure")

    # (c) conflict frequency per group per pair (cond C)
    ax = axes[1, 0]
    groups = [g for g in GROUP_ORDER if any((g, p) in grad["C"] for p in pairs)]
    x = np.arange(len(groups)); w = 0.38
    for i, pair in enumerate(pairs):
        vals = [100 * grad["C"].get((g, pair), {}).get("conflict_freq", np.nan) for g in groups]
        ax.bar(x + (i - 0.5) * w, vals, w, label=PAIR_SHORT.get(pair, pair),
               color=["#e4572e", "#4c78a8"][i])
    ax.set_xticks(x); ax.set_xticklabels(groups, rotation=20, fontsize=8)
    ax.set_ylabel("conflict frequency (%)")
    ax.set_title("Conflict frequency (cos<0) per group \u2014 cond C", fontsize=10, weight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    # (d) source-loss component magnitudes (C vs D)
    ax = axes[1, 1]
    keys = ["L_new_gt", "L_pseudo_old", "L_replay_old", "L_background"]
    x = np.arange(len(keys)); w = 0.38
    for i, cond in enumerate(("C", "D")):
        vals = [comps.get(cond, {}).get(k, 0) for k in keys]
        ax.bar(x + (i - 0.5) * w, vals, w, label=f"cond {cond}", color=COLORS[cond])
    ax.set_xticks(x); ax.set_xticklabels([k.replace("L_", "") for k in keys],
                                         rotation=15, fontsize=8)
    ax.set_ylabel("loss component (probe mean)")
    ax.set_title("Source-decomposed loss magnitudes (reconstructs total, |err|<1e-6)",
                 fontsize=10, weight="bold")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Gradient diagnostics detail (non-interventional; torch.autograd.grad, no optimizer step)",
                 fontsize=12, weight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(figs, "gradient_detail.png"), dpi=140)
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.abspath(os.path.join(here, "..", ".."))
    ap.add_argument("--results-dir", default=os.path.join(root, "results", "old_label_repair"))
    ap.add_argument("--master-run-dir", required=True)
    args = ap.parse_args()
    figs = os.path.join(args.results_dir, "figures")
    os.makedirs(figs, exist_ok=True)
    summ = load_summary(args.results_dir)
    fig_headline(summ, figs)
    fig_forgetting(summ, figs)
    fig_size(summ, figs)
    fig_interaction(args.results_dir, figs)
    fig_per_seed(args.results_dir, figs)
    fig_efficiency(args.results_dir, figs)
    pr = fig_pseudo_recovery(args.master_run_dir, figs)
    gc = fig_gradient_conflict(args.master_run_dir, figs)
    # ---- detailed extras ----
    pc = load_per_class(args.master_run_dir)
    export_per_class_csv(pc, args.results_dir)
    pcr = fig_per_class_recovery(pc, figs)
    pm = fig_prompt_mode(args.master_run_dir, figs)
    grad, comps = aggregate_gradient(args.master_run_dir)
    export_gradient_csv(grad, args.results_dir)
    gd = fig_gradient_detail(grad, comps, figs)
    print(f"[assets] figures -> {figs}")
    print(f"[assets] pseudo_recovery={'ok' if pr else 'missing'} "
          f"gradient_conflict={'ok' if gc else 'missing'} "
          f"per_class_recovery={'ok' if pcr else 'missing'} "
          f"prompt_mode={'ok' if pm else 'missing'} "
          f"gradient_detail={'ok' if gd else 'missing'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
