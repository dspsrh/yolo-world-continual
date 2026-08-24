#!/usr/bin/env python3
"""Build an immutable replay-memory snapshot after a completed stage
(Sections 12.1-12.3, 12.5).

The eligible candidate pool = ALL old-class GT objects legitimately
available from COMPLETED stages' TRAINING annotations (each stage json
holds only that stage's new-class objects, so their union == all classes
introduced so far).  We NEVER use val/test images and NEVER write into
the source dataset.

Deterministic: fixed inputs + seed -> identical snapshot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"))

from src.object_crop_replay.protocol import load_protocol  # noqa: E402
from src.object_crop_replay.replay_memory import build_replay_memory  # noqa: E402
try:
    from path_guard import assert_safe_write_path
except Exception:  # pragma: no cover
    def assert_safe_write_path(p):
        return p


def candidates_from_stage_json(stage_json_path, img_root, contiguous_to_name,
                               cocoid_to_contiguous, intro_stage_of_contiguous):
    with open(stage_json_path) as f:
        coco = json.load(f)
    imgs = {im["id"]: im for im in coco["images"]}
    cands = []
    for a in coco["annotations"]:
        cid_coco = a["category_id"]
        if cid_coco not in cocoid_to_contiguous:
            continue
        contig = cocoid_to_contiguous[cid_coco]
        im = imgs.get(a["image_id"])
        if im is None:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        cands.append(dict(
            image_id=a["image_id"],
            ann_id=a["id"],
            category_id=cid_coco,
            contiguous_id=contig,
            class_name=contiguous_to_name[contig],
            intro_stage=intro_stage_of_contiguous[contig],
            bbox_xyxy=[x, y, x + w, y + h],
            image_path=os.path.join(img_root, im["file_name"]),
            image_width=im["width"],
            image_height=im["height"],
        ))
    return cands


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True,
                    help="dir with instances_train_stage*.json")
    ap.add_argument("--completed-stage", type=int, required=True,
                    help="index t of the just-completed stage; pool = stages 0..t")
    ap.add_argument("--out", required=True, help="replay_memory output dir")
    ap.add_argument("--budget-mb", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--context-padding", type=float, default=0.05)
    ap.add_argument("--class-balanced", type=int, default=1)
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    assert_safe_write_path(os.path.abspath(args.out))

    name2cocoid = {proto.class_order[i]: proto.coco_id(i)
                   for i in range(proto.num_classes)}
    cocoid2contig = {}
    contig2name = {}
    intro_stage = {}
    for t in range(args.completed_stage + 1):
        for i in proto.new_class_indices(t):
            name = proto.class_order[i]
            cocoid2contig[name2cocoid[name]] = i
            contig2name[i] = name
            intro_stage[i] = t

    img_root = os.path.join(proto.data_root, proto.train_img_prefix.rstrip("/"))

    cands = []
    for t in range(args.completed_stage + 1):
        sj = os.path.join(args.split_dir, f"instances_train_stage{t}.json")
        if not os.path.exists(sj):
            print(f"[replay-mem] WARNING: missing {sj}", file=sys.stderr)
            continue
        c = candidates_from_stage_json(
            sj, img_root, contig2name, cocoid2contig, intro_stage)
        print(f"[replay-mem] stage {t}: {len(c)} eligible old-class objects")
        cands.extend(c)

    if not cands:
        print("[replay-mem] FATAL: no eligible candidates", file=sys.stderr)
        return 2

    lineage = {
        "completed_stage": args.completed_stage,
        "target_stage": args.completed_stage + 1,
        "source_split_dir": os.path.abspath(args.split_dir),
        "eligible_candidates": len(cands),
        "note": f"stage-{args.completed_stage} memory -> stage-"
                f"{args.completed_stage + 1} training",
    }
    meta = build_replay_memory(
        cands, os.path.abspath(args.out),
        budget_mb=args.budget_mb, seed=args.seed,
        context_padding=args.context_padding,
        class_balanced=bool(args.class_balanced),
        lineage=lineage)
    print(f"[replay-mem] built {meta['n_crops']} crops, "
          f"payload={meta['payload_bytes']/1e6:.1f}MB "
          f"(budget={meta['budget_mb']}MB), "
          f"total_on_disk={meta['total_on_disk_bytes']/1e6:.1f}MB")
    print(f"[replay-mem] per-class range: "
          f"{min(meta['per_class_counts'].values())}-"
          f"{max(meta['per_class_counts'].values())} crops/class over "
          f"{len(meta['per_class_counts'])} classes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
