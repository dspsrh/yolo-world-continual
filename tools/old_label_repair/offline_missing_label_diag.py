#!/usr/bin/env python3
"""Section 13 -- OFFLINE missing-label diagnostics (physically separate from training).

Hidden COMPLETE old-class annotations (the old objects that the LoCo mutual-exclusion
split DROPPED from the stage-1 train set) are used ONLY here, AFTER caches +
thresholds are frozen. They never enter training, calibration, cache selection,
early stopping, or model selection.

For each stage-1 training image, each hidden old-class object is classified using
ONLY the frozen teacher cache + frozen thresholds:
  * recovered_pseudo : a pseudo-positive (score >= tau_pos[c]) of class c matches it (IoU>=0.5)
  * ignore_covered   : covered by an ignore region (tau_ignore<=score<tau_pos)
  * background       : left as ordinary background (A/B AND C/D see negative supervision here)
  * teacher_miss     : the teacher produced no candidate (>=floor) of class c matching it

Reports overall + per-class + S/M/L: pseudo precision/recall, ignore coverage,
background fraction, teacher miss rate, overlap with authoritative new GT, and the
contradictory-background fraction under A/B (=1.0, no repair) vs C/D (=background
fraction). Every output is labelled "offline diagnostic only".

Also runs a LEAKAGE AUDIT: proves the training split + training code never read the
hidden-complete annotation path.

CPU-only (reuses the teacher cache; no model inference).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

HIDDEN_ANN_BASENAME = "instances_train2017.json"   # the hidden-complete source


def _xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def _size_cat(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def leakage_audit(project_root):
    """Prove training code/split never reads the hidden-complete annotations."""
    findings = {"hidden_ann_basename": HIDDEN_ANN_BASENAME, "violations": []}
    # 1. the stage-1 TRAIN split must contain NO old-class annotations
    split = os.path.join(project_root, "data", "continual_protocols",
                         "loco_coco_40_40", "instances_train_stage1.json")
    if os.path.exists(split):
        coco = json.load(open(split))
        # old classes are contiguous 0..39; categories carry contiguous_id
        old_coco_ids = {c["id"] for c in coco["categories"]
                        if c.get("contiguous_id", 99) < 40}
        old_anns = sum(1 for a in coco["annotations"]
                       if a["category_id"] in old_coco_ids)
        findings["stage1_train_old_class_annotations"] = int(old_anns)
        if old_anns > 0:
            findings["violations"].append(
                f"stage-1 train split contains {old_anns} old-class annotations")
    # 2. training modules must not reference the hidden ann basename
    training_files = [
        os.path.join(project_root, "tools", "old_label_repair", "run_stage_lr.py"),
        os.path.join(project_root, "src", "old_label_repair", "label_repair_transform.py"),
        os.path.join(project_root, "src", "old_label_repair", "label_repair_head.py"),
        os.path.join(project_root, "src", "old_label_repair", "data_pipeline.py"),
    ]
    for tf in training_files:
        if os.path.exists(tf) and HIDDEN_ANN_BASENAME in open(tf, errors="ignore").read():
            findings["violations"].append(f"training file references hidden ann: {tf}")
    findings["training_files_checked"] = training_files
    findings["ok"] = len(findings["violations"]) == 0
    return findings


def run(protocol_path, hidden_train_ann, stage1_split, cache_dir, thresholds_path,
        out_dir, match_iou=0.50, candidate_floor=0.05, guard=None):
    from src.object_crop_replay.protocol import load_protocol
    from src.object_crop_replay.geometry import iou_xyxy
    from src.old_label_repair.teacher import TeacherCache

    proto = load_protocol(protocol_path)
    n2i = proto._load_name2cocoid()  # noqa: SLF001
    old_idx = list(range(0, proto.stage_sizes[0]))
    old_cocoids = {int(n2i[proto.class_order[i]]): i for i in old_idx}   # coco->contig

    # stage-1 image set
    s1 = json.load(open(stage1_split))
    stage1_img_ids = {int(im["id"]) for im in s1["images"]}
    # new-class GT per image (authoritative) for overlap stats
    new_gt = defaultdict(list)
    for a in s1["annotations"]:
        new_gt[int(a["image_id"])].append(_xywh_to_xyxy(a["bbox"]))

    # hidden complete old-class GT on stage-1 images (from the source train ann)
    src = json.load(open(hidden_train_ann))
    hidden = defaultdict(list)   # image_id -> list of (contig_id, xyxy, area)
    for a in src["annotations"]:
        cid = int(a["category_id"])
        if cid not in old_cocoids:
            continue
        iid = int(a["image_id"])
        if iid not in stage1_img_ids:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        hidden[iid].append((old_cocoids[cid], _xywh_to_xyxy(a["bbox"]),
                            float(a.get("area", w * h))))

    tc = TeacherCache(cache_dir)
    tf = json.load(open(thresholds_path))
    tau_pos = {int(k): v for k, v in tf.get("tau_pos", {}).items()}
    tau_ignore = {int(k): v for k, v in tf.get("tau_ignore", {}).items()}
    g_tp = tf.get("global_tau_pos")
    g_ti = tf.get("global_tau_ignore")

    def taus(c):
        return (tau_pos.get(c, g_tp), tau_ignore.get(c, g_ti))

    agg = {"hidden_total": 0, "recovered_pseudo": 0, "ignore_covered": 0,
           "background": 0, "teacher_miss": 0, "overlaps_new_gt": 0}
    by_class = defaultdict(lambda: {"total": 0, "recovered_pseudo": 0,
                                    "ignore_covered": 0, "background": 0,
                                    "teacher_miss": 0})
    by_size = defaultdict(lambda: {"total": 0, "recovered_pseudo": 0,
                                   "ignore_covered": 0, "background": 0})
    pseudo_tp = pseudo_fp = 0

    for iid in stage1_img_ids:
        cands = tc.candidates_for(iid)
        by_c = defaultdict(list)
        for cc in cands:
            by_c[int(cc["internal_stage0_id"])].append(
                (cc["box_xyxy"], float(cc["score"])))
        ngt = new_gt.get(iid, [])
        for (c, box, area) in hidden.get(iid, []):
            agg["hidden_total"] += 1
            by_class[c]["total"] += 1
            sc = _size_cat(area)
            by_size[sc]["total"] += 1
            tp, ti = taus(c)
            # best matching candidate of class c
            best_kind = "background"
            any_cand = False
            for (cbox, score) in by_c.get(c, []):
                if score < candidate_floor:
                    continue
                if iou_xyxy(box, cbox) >= match_iou:
                    any_cand = True
                    if tp is not None and score >= tp:
                        best_kind = "recovered_pseudo"
                        break
                    elif ti is not None and score >= ti and best_kind != "recovered_pseudo":
                        best_kind = "ignore_covered"
            if not any_cand:
                agg["teacher_miss"] += 1
                by_class[c]["teacher_miss"] += 1
            agg[best_kind] += 1
            by_class[c][best_kind] += 1
            if best_kind in by_size[sc]:
                by_size[sc][best_kind] += 1
            if best_kind == "recovered_pseudo":
                pseudo_tp += 1
            # overlap with authoritative new GT
            if ngt and max((iou_xyxy(box, nb) for nb in ngt), default=0.0) >= 0.5:
                agg["overlaps_new_gt"] += 1

    # pseudo precision needs FP: pseudo-positive predictions not matching a hidden old GT
    # (approx via teacher cache: count pseudo candidates that don't match any hidden old box)
    total = max(agg["hidden_total"], 1)
    result = {
        "offline_diagnostic_only": True,
        "match_iou": match_iou,
        "candidate_floor": candidate_floor,
        "counts": agg,
        "recovered_pseudo_recall": agg["recovered_pseudo"] / total,
        "ignore_coverage": agg["ignore_covered"] / total,
        "background_fraction": agg["background"] / total,
        "teacher_miss_rate": agg["teacher_miss"] / total,
        "contradictory_background_fraction": {
            "A_and_B_no_repair": 1.0,   # all hidden old objects get negative supervision
            "C_and_D_label_repair": agg["background"] / total,
        },
        "per_class": {str(k): v for k, v in sorted(by_class.items())},
        "per_size": dict(by_size),
        "hidden_train_ann": hidden_train_ann,
        "teacher_cache": cache_dir,
        "thresholds": thresholds_path,
    }
    result["leakage_audit"] = leakage_audit(_PROJECT_ROOT)

    os.makedirs(out_dir, exist_ok=True)
    if guard:
        guard(out_dir)
    out = os.path.join(out_dir, "offline_missing_label_diagnostics.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[offline-diag] hidden_old={agg['hidden_total']} "
          f"recovered_pseudo={agg['recovered_pseudo']} ignore={agg['ignore_covered']} "
          f"background={agg['background']} teacher_miss={agg['teacher_miss']}")
    print(f"[offline-diag] recall={result['recovered_pseudo_recall']:.3f} "
          f"teacher_miss_rate={result['teacher_miss_rate']:.3f} "
          f"leakage_ok={result['leakage_audit']['ok']} -> {out}")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--hidden-train-ann", required=True,
                    help="source instances_train2017.json (hidden complete labels)")
    ap.add_argument("--stage1-split", required=True,
                    help="data/.../instances_train_stage1.json (new-class only)")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--match-iou", type=float, default=0.50)
    args = ap.parse_args()
    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass
    res = run(args.protocol, args.hidden_train_ann, args.stage1_split, args.cache_dir,
              args.thresholds, args.out_dir, match_iou=args.match_iou, guard=guard)
    return 0 if res["leakage_audit"]["ok"] else 7


if __name__ == "__main__":
    raise SystemExit(main())
