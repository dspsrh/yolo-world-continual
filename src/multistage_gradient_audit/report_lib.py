"""Shared results-loading + figure-generation for the multistage_gradient_audit
report (notebook + PDF share this, so numbers/figures never diverge).

Loads every machine-readable output of a completed master run and computes the
publication metrics (final AP, per-task-group, class-age & S/M/L retention,
stage-wise forgetting / BWT / avg-incremental-AP / joint gap, teacher pseudo-label
aging, oracle residual-gap attribution, Gradient Audit v2 energy + predicted
old-loss change, efficiency, and integrity). Pure stdlib + numpy + matplotlib.
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

SEEDS = [0, 1, 2]
CONDS = ["MS-A", "MS-C", "MS-J"]
TASKS = ["task0", "task1", "task2"]
TASK_AGE = {"task0": 2, "task1": 1, "task2": 0}   # age at final T2


def _load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _cum(fm):
    return ((fm or {}).get("results", {}) or {}).get("cumulative", {}) if fm else {}


def load_results(master: str) -> dict:
    master = os.path.abspath(master)
    fe = os.path.join(master, "fixed_eval")
    ga = os.path.join(master, "gradient_audit")
    R = {"master": master}

    # ---- fixed-eval metrics: (cond, seed, stage) -> cumulative dict ----------
    fixed = {}
    for cond in CONDS:
        for s in SEEDS:
            for stg in (1, 2):
                fm = _load(os.path.join(fe, f"{cond}_seed{s}_stage{stg}",
                                        "fixed_metrics_cumulative.json"))
                if fm:
                    fixed[(cond, s, stg)] = fm
    # stage-0 (shared) eval, prompt=40 classes
    for s in SEEDS:
        fm = _load(os.path.join(fe, f"stage0_seed{s}_stage0", "fixed_metrics_cumulative.json"))
        if fm:
            fixed[("stage0", s, 0)] = fm
    R["fixed"] = fixed

    # ---- main table (final T2) mean+/-std over seeds ------------------------
    def series(cond, key):
        vals = [_cum(fixed.get((cond, s, 2)))[key] for s in SEEDS
                if fixed.get((cond, s, 2)) and key in _cum(fixed.get((cond, s, 2)))]
        return [v for v in vals if v is not None]
    R["main"] = {}
    for cond in CONDS:
        row = {}
        for key in ("AP_all", "AP_old", "AP_new", "AP_task0", "AP_task1", "AP_task2",
                    "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
                    "AP_task0_S", "AP_task0_M", "AP_task0_L",
                    "AP_task1_S", "AP_task1_M", "AP_task1_L"):
            v = series(cond, key)
            row[key] = (float(np.mean(v)) if v else None,
                        float(np.std(v)) if len(v) > 1 else 0.0, len(v))
        R["main"][cond] = row

    # ---- stage-wise forgetting / BWT / avg incremental AP / joint gap -------
    # AP_task_k after learning k: task0 -> stage0 eval; task1 -> stageN post-T1;
    # task2 -> final. Uses each condition's own post-stage checkpoint.
    stagewise = {}
    for cond in ("MS-A", "MS-C"):
        per_seed = []
        for s in SEEDS:
            f0 = _cum(fixed.get(("stage0", s, 0)))
            f1 = _cum(fixed.get((cond, s, 1)))
            f2 = _cum(fixed.get((cond, s, 2)))
            if not (f0 and f1 and f2):
                continue
            ap_task0_intro = f0.get("AP_task0")
            ap_task1_intro = f1.get("AP_task1")
            F0 = (ap_task0_intro - f2.get("AP_task0")) if ap_task0_intro is not None else None
            F1 = (ap_task1_intro - f2.get("AP_task1")) if ap_task1_intro is not None else None
            avg_forget = np.mean([x for x in (F0, F1) if x is not None]) if (F0 is not None or F1 is not None) else None
            # avg incremental AP = mean cumulative AP across the 3 checkpoints
            inc = np.mean([x for x in (f0.get("AP_all"), f1.get("AP_all"), f2.get("AP_all")) if x is not None])
            per_seed.append({"seed": s, "F_task0": F0, "F_task1": F1,
                             "avg_forgetting": float(avg_forget) if avg_forget is not None else None,
                             "bwt": float(-avg_forget) if avg_forget is not None else None,
                             "avg_incremental_AP": float(inc),
                             "ap_task0_intro": ap_task0_intro, "ap_task1_intro": ap_task1_intro,
                             "ap_task0_final": f2.get("AP_task0"), "ap_task1_final": f2.get("AP_task1")})
        stagewise[cond] = per_seed
    R["stagewise"] = stagewise

    # joint gap (final AP_all): MS-J - MS-C (seed-matched where J present)
    jc = _cum(fixed.get(("MS-J", 0, 2)))
    R["joint_gap"] = {
        "MS-J_AP_all": jc.get("AP_all"), "MS-J_AP_old": jc.get("AP_old"),
        "MS-C_AP_all_mean": R["main"]["MS-C"]["AP_all"][0],
        "MS-C_AP_old_mean": R["main"]["MS-C"]["AP_old"][0],
        "gap_AP_all": (jc.get("AP_all") - R["main"]["MS-C"]["AP_all"][0]) if jc.get("AP_all") else None,
        "gap_AP_old": (jc.get("AP_old") - R["main"]["MS-C"]["AP_old"][0]) if jc.get("AP_old") else None,
        "MS-J_seeds": [s for s in SEEDS if fixed.get(("MS-J", s, 2))],
    }

    # ---- teacher pseudo-label aging (per seed, per transition) --------------
    aging = []
    for s in SEEDS:
        for stg in (1, 2):
            t = _load(os.path.join(master, "thresholds", f"seed_{s}", f"stage_{stg}",
                                   "thresholds.json"))
            tc = _load(os.path.join(master, "teacher", f"seed_{s}", f"stage_{stg}",
                                    "teacher_cache", "manifest.json"))
            if not t:
                continue
            q = t.get("held_out_quality", {}).get("overall", {})
            aging.append({"seed": s, "transition": f"T{stg-1}->T{stg}",
                          "old_through_stage": t.get("old_through_stage"),
                          "n_old_classes": t.get("num_old_classes"),
                          "pseudo_precision": q.get("precision"),
                          "pseudo_recall": q.get("recall"),
                          "n_candidates": (tc or {}).get("num_candidates"),
                          "n_imgs_with_cands": (tc or {}).get("num_images_with_candidates")})
    R["aging"] = aging

    # ---- oracle residual-gap attribution (seed 0, T2) ----------------------
    msc0 = _cum(fixed.get(("MS-C", 0, 2)))
    oi = _cum(_load(os.path.join(fe, "O-ignore_seed0_stage2", "fixed_metrics_cumulative.json")))
    op = _cum(_load(os.path.join(fe, "O-positive_seed0_stage2", "fixed_metrics_cumulative.json")))
    R["oracle"] = {
        "MS-C": msc0, "O-IGNORE": oi, "O-POSITIVE": op,
        "d_ignore_AP_old": (oi.get("AP_old") - msc0.get("AP_old")) if (oi and msc0) else None,
        "d_positive_AP_old": (op.get("AP_old") - msc0.get("AP_old")) if (op and msc0) else None,
        "d_positive_minus_ignore_AP_old": (op.get("AP_old") - oi.get("AP_old")) if (op and oi) else None,
        "gap_to_joint_AP_old": (jc.get("AP_old") - msc0.get("AP_old")) if (jc and msc0) else None,
    }

    # ---- Gradient Audit v2 -------------------------------------------------
    grad = {}
    for cond in ("MS-A", "MS-C"):
        for s in SEEDS:
            for stg in (1, 2):
                d = _load(os.path.join(ga, f"{cond}_seed{s}_stage{stg}",
                                       "gradient_audit_manifest.json"))
                if d:
                    grad[(cond, s, stg)] = d
    R["grad"] = grad

    # ---- efficiency / timing ----------------------------------------------
    timing = {}
    for name in os.listdir(os.path.join(master, "runs")):
        tj = _load(os.path.join(master, "runs", name, "timing.json"))
        if tj:
            timing[name] = tj.get("train_seconds")
    R["timing"] = timing

    # ---- integrity / provenance -------------------------------------------
    R["status"] = _load(os.path.join(master, "master_status.json"))
    R["home_boundary"] = _load(os.path.join(master, "home_boundary_manifest.json"))
    R["init_reuse"] = _load(os.path.join(master, "initialization_reuse_audit.json"))
    return R


# --------------------------------------------------------------------------- #
# figures                                                                      #
# --------------------------------------------------------------------------- #
def make_figures(R: dict, figdir: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    figs = {}
    fixed = R["fixed"]

    def _m(cond, key):
        return R["main"][cond][key][0]

    def _save(fig, name):
        p = os.path.join(figdir, name)
        fig.tight_layout(); fig.savefig(p, dpi=140, bbox_inches="tight"); plt.close(fig)
        figs[name] = p

    COL = {"MS-A": "#c43c3c", "MS-C": "#22885a", "MS-J": "#2a5db0"}

    # 1. per-task AP trajectory across stages (mean over seeds)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    stages_x = [0, 1, 2]
    for cond in ("MS-A", "MS-C"):
        # cumulative AP_all after stage0/T1/T2
        ys = []
        for stg, key in ((0, ("stage0", "AP_all")), (1, (cond, "AP_all")), (2, (cond, "AP_all"))):
            vs = []
            for s in SEEDS:
                fmkey = ("stage0", s, 0) if stg == 0 else (cond, s, stg)
                c = _cum(fixed.get(fmkey))
                if c.get("AP_all") is not None:
                    vs.append(c["AP_all"])
            ys.append(np.mean(vs) if vs else np.nan)
        ax.plot(stages_x, ys, "-o", color=COL[cond], label=f"{cond} (cumulative AP_all)")
    jc = _cum(fixed.get(("MS-J", 0, 2)))
    if jc.get("AP_all"):
        ax.axhline(jc["AP_all"], ls="--", color=COL["MS-J"], label="MS-J (joint, final)")
    ax.set_xticks(stages_x); ax.set_xticklabels(["after T0", "after T1", "after T2"])
    ax.set_ylabel("cumulative AP (all seen classes)"); ax.set_ylim(0, 0.55)
    ax.set_title("Cumulative AP across incremental stages (40->60->80)")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    _save(fig, "01_cumulative_ap_trajectory.png")

    # 2. final AP by task group (mean +/- std)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(3); w = 0.26
    for i, cond in enumerate(CONDS):
        means = [_m(cond, f"AP_{t}") for t in TASKS]
        errs = [R["main"][cond][f"AP_{t}"][1] for t in TASKS]
        ax.bar(x + (i - 1) * w, means, w, yerr=errs, capsize=3, color=COL[cond], label=cond)
    ax.set_xticks(x); ax.set_xticklabels(["T0 (age 2)", "T1 (age 1)", "T2 (age 0)"])
    ax.set_ylabel("final AP (all-80 prompt)"); ax.set_title("Final per-task-group AP by class age")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    _save(fig, "02_final_task_ap_by_age.png")

    # 3. old S/M/L retention (T0 sizes) MS-A/MS-C/MS-J
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sizes = ["S", "M", "L"]; x = np.arange(3)
    for i, cond in enumerate(CONDS):
        means = [_m(cond, f"AP_task0_{sz}") for sz in sizes]
        ax.bar(x + (i - 1) * w, [m if m is not None else 0 for m in means], w,
               color=COL[cond], label=cond)
    ax.set_xticks(x); ax.set_xticklabels(["small", "medium", "large"])
    ax.set_ylabel("final AP_T0 by object size"); ax.set_title("Oldest-task (T0) retention by object size")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    _save(fig, "03_t0_size_retention.png")

    # 4. teacher pseudo-label aging (recall/precision by transition)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ag = defaultdict(lambda: {"recall": [], "precision": []})
    for a in R["aging"]:
        ag[a["transition"]]["recall"].append(a["pseudo_recall"])
        ag[a["transition"]]["precision"].append(a["pseudo_precision"])
    trans = sorted(ag)
    xr = np.arange(len(trans))
    rec = [np.mean([v for v in ag[t]["recall"] if v is not None]) for t in trans]
    pre = [np.mean([v for v in ag[t]["precision"] if v is not None]) for t in trans]
    ax.plot(xr, rec, "-o", color="#22885a", label="pseudo recall")
    ax.plot(xr, pre, "-s", color="#2a5db0", label="pseudo precision")
    ax.set_xticks(xr); ax.set_xticklabels(trans); ax.set_ylim(0, 1)
    ax.set_ylabel("held-out pseudo-label quality")
    ax.set_title("Rolling-teacher aging: pseudo recall drops as the teacher ages")
    ax.legend(); ax.grid(alpha=0.3)
    _save(fig, "04_teacher_aging.png")

    # 5. oracle residual-gap decomposition (seed 0, T2) -- WATERMARKED
    fig, ax = plt.subplots(figsize=(7, 4.2))
    o = R["oracle"]
    labels = ["MS-C\n(valid)", "O-IGNORE\n(oracle)", "O-POSITIVE\n(oracle)", "MS-J\n(joint)"]
    vals = [o["MS-C"].get("AP_old"), o["O-IGNORE"].get("AP_old"),
            o["O-POSITIVE"].get("AP_old"), _cum(fixed.get(("MS-J", 0, 2))).get("AP_old")]
    cols = ["#22885a", "#b0862a", "#b0862a", "#2a5db0"]
    ax.bar(range(4), [v if v is not None else 0 for v in vals], color=cols)
    ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("AP_old (seed 0, final T2)")
    ax.set_title("Oracle residual-gap attribution (old-class AP)")
    ax.text(0.5, 0.94, "ORACLE DIAGNOSTIC - NOT A VALID IOD METHOD", transform=ax.transAxes,
            ha="center", va="top", color="#b0862a", fontsize=8, weight="bold")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "05_oracle_residual_gap.png")

    # 6. gradient harmful energy by feature scale (MS-C, mean over seeds/stages)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    scales = ["feat_P3", "feat_P4", "feat_P5", "all_params"]
    pair = "new_gt->pseudo_old"
    energy = defaultdict(list)
    for (cond, s, stg), d in R["grad"].items():
        if cond != "MS-C":
            continue
        he = d.get("harmful_energy_summary", {})
        for sc in scales:
            v = he.get(f"{sc}|{pair}", {}).get("mean")
            if v is not None:
                energy[sc].append(v)
    xs = np.arange(len(scales))
    ax.bar(xs, [np.mean(energy[sc]) if energy[sc] else 0 for sc in scales], color="#22885a")
    ax.set_xticks(xs); ax.set_xticklabels(scales)
    ax.set_ylabel("harmful energy E (new_gt vs pseudo_old)")
    ax.set_title("Gradient Audit v2: harmful-interference energy by feature scale (MS-C)")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "06_gradient_harmful_energy.png")

    # 7. predicted old-loss change (virtual AdamW update) by condition/stage
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    rows = []
    for (cond, s, stg), d in sorted(R["grad"].items()):
        rows.append((f"{cond}\nT{stg} s{s}", d.get("predicted_delta_L_old_mean"), COL.get(cond, "#888")))
    ax.bar(range(len(rows)), [r[1] if r[1] is not None else 0 for r in rows],
           color=[r[2] for r in rows])
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([r[0] for r in rows], fontsize=7, rotation=0)
    ax.set_ylabel("predicted ΔL_old (>0 = harmful)")
    ax.set_title("Optimizer-aware virtual update: predicted old-loss change")
    ax.grid(alpha=0.3, axis="y")
    _save(fig, "07_predicted_old_loss_change.png")

    # 8. efficiency: training time per run
    fig, ax = plt.subplots(figsize=(8, 4.2))
    items = sorted(R["timing"].items(), key=lambda kv: kv[1] or 0)
    names = [k for k, _ in items]; secs = [(v or 0) / 3600.0 for _, v in items]
    ax.barh(range(len(names)), secs, color="#5a6b8c")
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("training time (hours)"); ax.set_title("Per-run training cost")
    ax.grid(alpha=0.3, axis="x")
    _save(fig, "08_training_cost.png")

    return figs
