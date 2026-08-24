#!/usr/bin/env python3
"""Phase 3 CLI -- stage-aware ROLLING-teacher threshold calibration (Section 7),
without leakage, for one seed at one incremental transition.

At transition into stage ``t`` the OLD classes are the cumulative classes learned
through stage ``t-1``. Calibration:
  1. runs the rolling teacher (old_through_stage=t-1) over the FIXED
     ``val_seen_after_t{t-1}_fixed.json`` validation images (val2017/);
  2. one-to-one class-aware match (IoU 0.50) vs old-class GT;
  3. per-class tau_pos / tau_ignore (precision 0.90 / 0.50, >=20 support, strict
     ordering, pooled global fallback, no epsilon) via calibration.calibrate;
  4. writes a FROZEN threshold file (+ held-out pseudo quality, checksums,
     leakage proof, locked sha256).

Reads ONLY val_seen_after_t{t-1}_fixed.json (+ its old GT) and the teacher's val
predictions. It NEVER opens any stage TRAIN annotations -> no leakage. Reuses the
validated helpers from tools/old_label_repair/calibrate_thresholds.py and the
calibration library.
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
for p in (_PROJECT_ROOT,
          os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(_PROJECT_ROOT, "tools", "old_label_repair")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True, help="rolling teacher checkpoint")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--stage", type=int, required=True, help="stage being trained")
    ap.add_argument("--fixed-eval-dir", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidate-floor", type=float, default=0.05)
    ap.add_argument("--nms-iou", type=float, default=0.60)
    ap.add_argument("--match-iou", type=float, default=0.50)
    ap.add_argument("--pos-precision", type=float, default=0.90)
    ap.add_argument("--ignore-precision", type=float, default=0.50)
    ap.add_argument("--min-support", type=int, default=20)
    ap.add_argument("--val-cache-dir", default=None)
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
    # reuse validated helpers from the 40+40 calibrator (no behavior change)
    from calibrate_thresholds import load_old_gt, _held_out_quality  # type: ignore

    if args.stage < 1:
        print("[calibrate_ms] --stage must be >= 1", file=sys.stderr)
        return 2
    old_through_stage = args.stage - 1

    out_dir = os.path.abspath(args.out_dir)
    if guard:
        guard(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    val_old = os.path.join(os.path.abspath(args.fixed_eval_dir),
                           f"val_seen_after_t{old_through_stage}_fixed.json")
    if not os.path.exists(val_old):
        print(f"[calibrate_ms] missing fixed old-val set {val_old}", file=sys.stderr)
        return 2

    # forbidden leakage files = ALL stage train annotations for this protocol
    forbidden = [os.path.join(os.path.abspath(args.split_dir),
                              f"instances_train_stage{s}.json")
                 for s in range(10)
                 if os.path.exists(os.path.join(os.path.abspath(args.split_dir),
                                                f"instances_train_stage{s}.json"))]

    # 1. teacher predictions on the fixed old-val images (val2017/)
    val_cache_dir = os.path.abspath(args.val_cache_dir or
                                    os.path.join(out_dir, "val_teacher_cache"))
    if not os.path.exists(os.path.join(val_cache_dir, "manifest.json")):
        build_teacher_cache(
            args.protocol, args.checkpoint, args.seed, val_cache_dir, val_old,
            candidate_floor=args.candidate_floor, nms_iou=args.nms_iou,
            max_images=args.max_images, batch_size=args.batch_size, guard=guard,
            img_prefix="val2017/", old_through_stage=old_through_stage)
    tc = TeacherCache(val_cache_dir)
    assert tc.content_ok, "teacher val cache content hash mismatch"

    # 2. GT + per-class match inputs
    gt, gt_area, cocoid2contig, img_ids = load_old_gt(val_old)
    if args.max_images:
        img_ids = img_ids[:args.max_images]
    old_contig = sorted(set(cocoid2contig.values()))

    preds = defaultdict(lambda: ([], []))
    for iid in img_ids:
        for c in tc.candidates_for(iid):
            k = int(c["internal_stage0_id"])   # cumulative old contiguous id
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

    # 4. held-out pseudo-label quality at selected thresholds
    quality = _held_out_quality(preds, gt, gt_area, img_ids, old_contig, result,
                                args.match_iou, args.candidate_floor)

    threshold_file = {
        "schema_version": 1, "seed": int(args.seed),
        "trained_stage": int(args.stage), "old_through_stage": int(old_through_stage),
        "num_old_classes": len(old_contig),
        "match_iou": args.match_iou, "candidate_floor": args.candidate_floor,
        "nms_iou": args.nms_iou,
        "pos_precision_target": args.pos_precision,
        "ignore_precision_target": args.ignore_precision,
        "min_support": args.min_support,
        "ok": result["ok"], "block_reason": None if result["ok"] else result.get("reason"),
        "tau_pos": result["tau_pos"], "tau_ignore": result["tau_ignore"],
        "global_tau_pos": result["global_tau_pos"],
        "global_tau_ignore": result["global_tau_ignore"],
        "fallback_classes": result["fallbacks"],
        "per_class": result["per_class"], "global_selection": result["global"],
        "held_out_quality": quality,
        "teacher_checkpoint": os.path.abspath(args.checkpoint),
        "teacher_checkpoint_sha256": _sha256_file(args.checkpoint),
        "val_seen_fixed": val_old, "val_seen_fixed_sha256": _sha256_file(val_old),
        "val_teacher_cache": val_cache_dir,
        "val_teacher_cache_sha256": tc.manifest.get("candidates_sha256_no_timestamp"),
        "calibration_script_sha256": _sha256_file(os.path.abspath(__file__)),
        "leakage_proof": {
            "inputs_read": [val_old, os.path.join(val_cache_dir, "candidates.jsonl")],
            "stage_train_annotations_read": False,
            "forbidden_files_not_opened": forbidden,
            "statement": ("Calibration reads only the fixed old-val set (+old GT) "
                          "and the teacher's val predictions; no stage TRAIN "
                          "annotations are opened."),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "smoke_max_images": args.max_images,
    }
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

    n_class = len(result["tau_pos"])
    print(f"[calibrate_ms] stage={args.stage} old_through={old_through_stage} "
          f"seed={args.seed} ok={result['ok']} classes_with_thresholds={n_class} "
          f"fallbacks={len(result['fallbacks'])} "
          f"global=({result['global_tau_pos']},{result['global_tau_ignore']})")
    print(f"[calibrate_ms] held-out pseudo precision={quality['overall']['precision']:.3f} "
          f"recall={quality['overall']['recall']:.3f} lock={threshold_file['locked_sha256'][:12]}")
    print(f"[calibrate_ms] -> {out_json}")
    return 0 if result["ok"] else 5


if __name__ == "__main__":
    raise SystemExit(main())
