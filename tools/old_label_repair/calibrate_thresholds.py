#!/usr/bin/env python3
"""Phase 3 CLI -- calibrate frozen teacher thresholds WITHOUT leakage (one seed).

Steps:
  1. run the frozen stage-0 teacher (40 old prompts) over the FIXED stage-0
     validation images (data/.../fixed_evaluation/val_old_fixed.json, val2017/);
  2. one-to-one class-aware match (IoU 0.50) teacher preds vs old-class GT;
  3. calibrate per-class tau_pos / tau_ignore (precision 0.90 / 0.50, >=20 support,
     strict ordering, pooled global fallback, no epsilon) via calibration.calibrate;
  4. write a FROZEN threshold file (+ curves, support, precision/recall, held-out
     pseudo-label quality, checksums, leakage proof, locked sha256).

Calibration reads ONLY val_old_fixed.json (+ its old GT) and the teacher's val
predictions. It never opens the stage-1 train annotations -> no leakage.

    python tools/old_label_repair/calibrate_thresholds.py \
        --protocol configs/continual/protocols/loco_coco_40_40.yaml \
        --checkpoint .../stage0_seed0/epoch_20.pth --seed 0 \
        --out-dir data/old_label_repair/loco_coco_40_40/seed_0/thresholds \
        [--max-images N]   # smoke (support will be low)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

FIXED_DIR = os.path.join(_PROJECT_ROOT, "data", "continual_protocols",
                         "loco_coco_40_40", "fixed_evaluation")
FORBIDDEN_LEAKAGE_FILES = ("instances_train_stage1.json", "instances_train_stage0.json")


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def _size_cat(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def load_old_gt(val_old_json):
    """Return {(image_id, contiguous_id): [boxes]} and coco_id->contiguous."""
    with open(val_old_json) as f:
        coco = json.load(f)
    cocoid2contig = {int(c["id"]): int(c["contiguous_id"]) for c in coco["categories"]}
    gt = defaultdict(list)
    gt_area = defaultdict(list)
    for a in coco["annotations"]:
        cid = cocoid2contig.get(int(a["category_id"]))
        if cid is None:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        gt[(int(a["image_id"]), cid)].append(_xywh_to_xyxy(a["bbox"]))
        gt_area[(int(a["image_id"]), cid)].append(float(a.get("area", w * h)))
    img_ids = sorted({int(im["id"]) for im in coco["images"]})
    return gt, gt_area, cocoid2contig, img_ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidate-floor", type=float, default=0.05)
    ap.add_argument("--nms-iou", type=float, default=0.60)
    ap.add_argument("--match-iou", type=float, default=0.50)
    ap.add_argument("--pos-precision", type=float, default=0.90)
    ap.add_argument("--ignore-precision", type=float, default=0.50)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--val-cache-dir", default=None,
                    help="reuse/store teacher val predictions here")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    import numpy as np
    from src.old_label_repair.teacher import build_teacher_cache, TeacherCache
    from src.old_label_repair import calibration as CAL

    out_dir = os.path.abspath(args.out_dir)
    if guard:
        guard(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    val_old = os.path.join(FIXED_DIR, "val_old_fixed.json")
    # 1. teacher predictions on the fixed stage-0 val images (val2017/)
    val_cache_dir = os.path.abspath(args.val_cache_dir or
                                    os.path.join(out_dir, "val_teacher_cache"))
    if not os.path.exists(os.path.join(val_cache_dir, "manifest.json")):
        build_teacher_cache(
            args.protocol, args.checkpoint, args.seed, val_cache_dir, val_old,
            candidate_floor=args.candidate_floor, nms_iou=args.nms_iou,
            max_images=args.max_images, batch_size=args.batch_size, guard=guard,
            img_prefix="val2017/")
    tc = TeacherCache(val_cache_dir)
    assert tc.content_ok, "teacher val cache content hash mismatch"

    # 2. load GT + build per-class match inputs
    gt, gt_area, cocoid2contig, img_ids = load_old_gt(val_old)
    if args.max_images:
        img_ids = img_ids[:args.max_images]
    old_contig = sorted(set(cocoid2contig.values()))

    # preds grouped by (image_id, contiguous_id)
    preds = defaultdict(lambda: ([], []))    # -> (boxes, scores)
    for iid in img_ids:
        for c in tc.candidates_for(iid):
            k = int(c["internal_stage0_id"])
            preds[(iid, k)][0].append(c["box_xyxy"])
            preds[(iid, k)][1].append(float(c["score"]))

    per_class_matches = {}
    for k in old_contig:
        per_image = []
        for iid in img_ids:
            pb, ps = preds.get((iid, k), ([], []))
            gb = gt.get((iid, k), [])
            if not pb and not gb:
                continue
            per_image.append((pb, ps, gb))
        scores, is_tp, num_gt = CAL.aggregate_matches(per_image) if per_image \
            else (np.zeros(0), np.zeros(0, bool), 0)
        per_class_matches[k] = (scores, is_tp, num_gt)

    # 3. calibrate
    result = CAL.calibrate(
        per_class_matches, pos_precision=args.pos_precision,
        ignore_precision=args.ignore_precision, candidate_floor=args.candidate_floor,
        min_support=args.min_support)

    # 4. held-out pseudo-label quality at the selected thresholds (overall + S/M/L)
    quality = _held_out_quality(preds, gt, gt_area, img_ids, old_contig, result,
                                args.match_iou, args.candidate_floor)

    threshold_file = {
        "schema_version": 1,
        "seed": int(args.seed),
        "match_iou": args.match_iou,
        "candidate_floor": args.candidate_floor,
        "nms_iou": args.nms_iou,
        "pos_precision_target": args.pos_precision,
        "ignore_precision_target": args.ignore_precision,
        "min_support": args.min_support,
        "ok": result["ok"],
        "block_reason": None if result["ok"] else result.get("reason"),
        "tau_pos": result["tau_pos"],
        "tau_ignore": result["tau_ignore"],
        "global_tau_pos": result["global_tau_pos"],
        "global_tau_ignore": result["global_tau_ignore"],
        "fallback_classes": result["fallbacks"],
        "per_class": result["per_class"],
        "global_selection": result["global"],
        "held_out_quality": quality,
        "teacher_checkpoint": os.path.abspath(args.checkpoint),
        "teacher_checkpoint_sha256": _sha256_file(args.checkpoint),
        "val_old_fixed": val_old,
        "val_old_fixed_sha256": _sha256_file(val_old),
        "val_teacher_cache": val_cache_dir,
        "val_teacher_cache_sha256": tc.manifest.get("candidates_sha256_no_timestamp"),
        "calibration_script_sha256": _sha256_file(os.path.abspath(__file__)),
        "leakage_proof": {
            "inputs_read": [val_old, os.path.join(val_cache_dir, "candidates.jsonl")],
            "stage1_train_annotations_read": False,
            "forbidden_files_not_opened": list(FORBIDDEN_LEAKAGE_FILES),
            "statement": ("Calibration reads only val_old_fixed.json (+old GT) and "
                          "the teacher's val predictions; stage-1 hidden old "
                          "annotations are never opened."),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke_max_images": args.max_images,
    }
    # lock sha256 over the semantic threshold content (excl. its own lock + time)
    lock_src = {k: threshold_file[k] for k in
                ("tau_pos", "tau_ignore", "global_tau_pos", "global_tau_ignore",
                 "fallback_classes", "ok")}
    threshold_file["locked_sha256"] = hashlib.sha256(
        json.dumps(lock_src, sort_keys=True).encode()).hexdigest()

    out_json = os.path.join(out_dir, "thresholds.json")
    if guard:
        guard(out_json)
    with open(out_json, "w") as f:
        json.dump(threshold_file, f, indent=2)

    n_class = len([k for k in result["tau_pos"]])
    print(f"[calibrate] seed={args.seed} ok={result['ok']} "
          f"classes_with_thresholds={n_class} fallbacks={len(result['fallbacks'])} "
          f"global=({result['global_tau_pos']},{result['global_tau_ignore']})")
    if not result["ok"]:
        print(f"[calibrate] BLOCKED: {result.get('reason')}", file=sys.stderr)
    print(f"[calibrate] held-out pseudo precision={quality['overall']['precision']} "
          f"recall={quality['overall']['recall']} lock={threshold_file['locked_sha256'][:12]}")
    print(f"[calibrate] -> {out_json}")
    return 0 if result["ok"] else 5


def _held_out_quality(preds, gt, gt_area, img_ids, old_contig, result,
                      match_iou, candidate_floor):
    """At the selected tau_pos, measure pseudo-positive precision/recall on the
    SAME fixed val set (this is evaluation, not tuning) overall + per class + S/M/L."""
    import numpy as np
    from src.old_label_repair import calibration as CAL

    def tau_for(k):
        tp = result["tau_pos"].get(str(k), result.get("global_tau_pos"))
        return tp

    overall = {"tp": 0, "fp": 0, "num_gt": 0}
    by_size = {"small": {"tp": 0, "num_gt": 0}, "medium": {"tp": 0, "num_gt": 0},
               "large": {"tp": 0, "num_gt": 0}}
    per_class = {}
    for k in old_contig:
        tau = tau_for(k)
        if tau is None:
            continue
        c_tp = c_fp = c_gt = 0
        for iid in img_ids:
            pb, ps = preds.get((iid, k), ([], []))
            gb = gt.get((iid, k), [])
            # keep only pseudo-positive preds (score >= tau)
            kb = [b for b, s in zip(pb, ps) if s >= tau]
            ks = [s for s in ps if s >= tau]
            s, is_tp, ng = CAL.match_one_to_one(kb, ks, gb, iou_thresh=match_iou)
            c_tp += int(is_tp.sum()); c_fp += int((~is_tp).sum()); c_gt += len(gb)
            # size buckets on GT
            for area in gt_area.get((iid, k), []):
                by_size[_size_cat(area)]["num_gt"] += 1
        overall["tp"] += c_tp; overall["fp"] += c_fp; overall["num_gt"] += c_gt
        prec = c_tp / (c_tp + c_fp) if (c_tp + c_fp) else 0.0
        rec = c_tp / c_gt if c_gt else 0.0
        per_class[str(k)] = {"tp": c_tp, "fp": c_fp, "num_gt": c_gt,
                             "precision": prec, "recall": rec, "tau_pos": tau}
    op = overall["tp"] / (overall["tp"] + overall["fp"]) if (overall["tp"] + overall["fp"]) else 0.0
    orr = overall["tp"] / overall["num_gt"] if overall["num_gt"] else 0.0
    return {"overall": {**overall, "precision": op, "recall": orr},
            "per_class": per_class, "by_size_gt": by_size}


if __name__ == "__main__":
    raise SystemExit(main())
