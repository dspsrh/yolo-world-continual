#!/usr/bin/env python3
"""Phase 2 CLI -- build the frozen stage-0 teacher pseudo-label cache for ONE seed.

Reuses the completed OCR run's seed-specific stage-0 checkpoint as the teacher and
runs it over the stage-1 training images (raw), caching old-class candidates.

    python tools/old_label_repair/build_teacher_cache.py \
        --protocol configs/continual/protocols/loco_coco_40_40.yaml \
        --checkpoint runs/object_crop_replay/master_20260721_034448/runs/stage0_seed0/epoch_20.pth \
        --seed 0 \
        --image-ann data/continual_protocols/loco_coco_40_40/instances_train_stage1.json \
        --out-dir data/old_label_repair/loco_coco_40_40/seed_0/teacher_cache \
        [--max-images N]   # smoke
"""
from __future__ import annotations

import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--image-ann", required=True,
                    help="COCO json enumerating the stage-1 TRAIN images")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--candidate-floor", type=float, default=0.05)
    ap.add_argument("--nms-iou", type=float, default=0.60)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-images", type=int, default=None)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    from src.old_label_repair.teacher import build_teacher_cache
    man = build_teacher_cache(
        args.protocol, args.checkpoint, args.seed, args.out_dir, args.image_ann,
        candidate_floor=args.candidate_floor, nms_iou=args.nms_iou,
        max_images=args.max_images, num_workers=args.num_workers,
        batch_size=args.batch_size, guard=guard)
    print(f"[teacher] seed={man['seed']} images={man['num_images_processed']} "
          f"imgs_with_cands={man['num_images_with_candidates']} "
          f"candidates={man['num_candidates']} "
          f"hash={man['candidates_sha256_no_timestamp'][:12]}")
    print(f"[teacher] frozen: total={man['teacher_total_params']} "
          f"trainable={man['teacher_trainable_params']}")
    print(f"[teacher] -> {man['candidates_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
