#!/usr/bin/env python3
"""Phase 3 CLI -- build a ROLLING frozen-teacher pseudo-label cache for one seed
at one incremental transition (Section 7).

At transition into stage ``t`` (``--stage t``), the teacher is:
  * T1 (t=1): the seed's FRESH stage-0 MS-C checkpoint, prompted with the 40 T0 classes;
  * T2 (t=2): the seed's MS-C POST-T1 checkpoint (immutable frozen copy),
    prompted with the 60 T0+T1 classes.

It runs the frozen teacher ONCE, offline, over the raw stage-``t`` TRAIN images and
caches old-class candidates (score >= candidate_floor) with class-aware NMS. No
runtime teacher module is ever used in training. Teacher identity is asserted:
checkpoint sha256 (optional expected), prompt vocabulary, and stage are recorded in
the manifest; the wrong teacher/vocabulary/stage will produce a different cache hash
and be rejected downstream.

Reuses src.old_label_repair.teacher.build_teacher_cache with old_through_stage=t-1.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _sha256_file(path):
    import hashlib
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
    ap.add_argument("--stage", type=int, required=True,
                    help="the stage being TRAINED (teacher knows stages < this)")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--expect-teacher-sha256", default=None,
                    help="assert the teacher checkpoint has this sha256")
    ap.add_argument("--teacher-source-run", default=None,
                    help="provenance: run dir that produced this teacher")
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

    if args.stage < 1:
        print("[rolling_teacher] --stage must be >= 1 (T0 has no teacher)", file=sys.stderr)
        return 2
    old_through_stage = args.stage - 1

    # teacher identity assertion
    got_sha = _sha256_file(args.checkpoint)
    if args.expect_teacher_sha256 and got_sha != args.expect_teacher_sha256:
        print(f"[rolling_teacher] TEACHER MISMATCH: expected "
              f"{args.expect_teacher_sha256} got {got_sha}", file=sys.stderr)
        return 6

    image_ann = os.path.join(os.path.abspath(args.split_dir),
                             f"instances_train_stage{args.stage}.json")
    if not os.path.exists(image_ann):
        print(f"[rolling_teacher] missing stage train ann {image_ann}", file=sys.stderr)
        return 2

    from src.old_label_repair.teacher import build_teacher_cache
    man = build_teacher_cache(
        args.protocol, args.checkpoint, args.seed, args.out_dir, image_ann,
        candidate_floor=args.candidate_floor, nms_iou=args.nms_iou,
        max_images=args.max_images, num_workers=args.num_workers,
        batch_size=args.batch_size, guard=guard, img_prefix="train2017/",
        old_through_stage=old_through_stage)

    # augment manifest with rolling-teacher provenance (append-only side file)
    prov = {
        "trained_stage": int(args.stage),
        "old_through_stage": int(old_through_stage),
        "teacher_checkpoint_sha256": got_sha,
        "teacher_source_run": args.teacher_source_run,
        "num_prompt_classes": man["num_prompt_classes"],
        "prompt_order_contiguous_ids": man["prompt_order_contiguous_ids"],
    }
    prov_path = os.path.join(os.path.abspath(args.out_dir), "rolling_teacher_provenance.json")
    if guard:
        guard(prov_path)
    with open(prov_path, "w") as f:
        json.dump(prov, f, indent=2)

    print(f"[rolling_teacher] stage={args.stage} old_through={old_through_stage} "
          f"seed={args.seed} prompts={man['num_prompt_classes']} "
          f"imgs_with_cands={man['num_images_with_candidates']} "
          f"candidates={man['num_candidates']} hash={man['candidates_sha256_no_timestamp'][:12]}")
    print(f"[rolling_teacher] frozen total={man['teacher_total_params']} "
          f"trainable={man['teacher_trainable_params']} -> {man['candidates_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
