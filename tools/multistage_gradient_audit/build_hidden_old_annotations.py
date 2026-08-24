#!/usr/bin/env python3
"""ORACLE/DIAGNOSTIC-ONLY: build the hidden OLD ground-truth for a transition.

For stage ``t``, this writes the complete hidden old-class GT boxes that are present
in stage-``t`` TRAIN images but DROPPED by the LoCo new-class-only training policy
(the corruption the rolling teacher tries to repair). These annotations are the
oracle's ground truth and the offline gradient-audit ``old_oracle_reference`` /
``background_teacher_miss_old`` source.

!!! ISOLATION !!!
  * This file is used ONLY by oracle training (behind --allow-oracle-diagnostic) and
    the offline oracle-reference gradient-probe mode. It MUST NEVER be read by valid
    MS-A/MS-C cache generation, calibration, or training. The filename ends in
    ``_hidden_old.json`` and is recorded in oracle/offline manifests only.
  * Removing/renaming this file must not affect valid MS-C (proven by unit test).

Output: data/continual_protocols/<proto>/instances_train_stage{t}_hidden_old.json
        + instances_train_stage{t}_hidden_old.manifest.json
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


def _size_cat(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--stage", type=int, required=True, help="the stage being trained (t)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--allow-oracle-diagnostic", action="store_true", required=False,
                    help="MUST be set: this produces hidden-annotation oracle data")
    args = ap.parse_args()

    if not args.allow_oracle_diagnostic:
        print("[hidden_old] REFUSING: --allow-oracle-diagnostic is required "
              "(this writes hidden-GT oracle data).", file=sys.stderr)
        return 7
    if args.stage < 1:
        print("[hidden_old] --stage must be >= 1", file=sys.stderr)
        return 2

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    from src.object_crop_replay.protocol import load_protocol
    proto = load_protocol(args.protocol)
    split = os.path.abspath(args.split_dir)

    old_idx = list(proto.cumulative_indices(args.stage - 1))   # classes before stage t
    n2i = proto._load_name2cocoid()  # noqa: SLF001
    old_cocoids = {int(n2i[proto.class_order[i]]): i for i in old_idx}   # coco->contig
    cats = [{"id": int(n2i[proto.class_order[i]]), "name": proto.class_order[i],
             "supercategory": proto.class_order[i], "contiguous_id": int(i),
             "class_age_at_stage_t": int(args.stage - proto.stage_of_class(i))}
            for i in old_idx]

    # stage-t assigned TRAIN images
    with open(os.path.join(split, f"instances_train_stage{args.stage}.json")) as f:
        stage_train = json.load(f)
    stage_img_ids = set(int(im["id"]) for im in stage_train["images"])
    imgs_by_id = {int(im["id"]): im for im in stage_train["images"]}

    # source train annotations -> hidden old boxes on stage-t images
    src_train_path = os.path.join(proto.data_root, proto.train_ann)
    with open(src_train_path) as f:
        src = json.load(f)

    hidden_anns = []
    by_age = defaultdict(int)
    by_size = {"small": 0, "medium": 0, "large": 0}
    by_class = defaultdict(int)
    for a in src["annotations"]:
        iid = int(a["image_id"])
        if iid not in stage_img_ids:
            continue
        cid = int(a["category_id"])
        if cid not in old_cocoids:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        hidden_anns.append(a)
        contig = old_cocoids[cid]
        by_age[args.stage - proto.stage_of_class(contig)] += 1
        by_size[_size_cat(float(a.get("area", w * h)))] += 1
        by_class[contig] += 1

    hidden_img_ids = sorted(set(int(a["image_id"]) for a in hidden_anns))
    images = [imgs_by_id[i] for i in hidden_img_ids]
    hidden_anns.sort(key=lambda a: a["id"])

    out = args.out or os.path.join(split, f"instances_train_stage{args.stage}_hidden_old.json")
    if guard:
        guard(out)
    payload = {"info": src.get("info", {}), "licenses": src.get("licenses", []),
               "categories": cats, "images": images, "annotations": hidden_anns}
    with open(out, "w") as f:
        json.dump(payload, f)

    man = {
        "ORACLE_DIAGNOSTIC_ONLY": True,
        "valid_incremental_method": False,
        "uses_hidden_training_annotations": True,
        "protocol": proto.name, "stage_trained": args.stage,
        "old_through_stage": args.stage - 1,
        "num_old_classes": len(old_idx),
        "num_stage_train_images": len(stage_img_ids),
        "num_hidden_old_images": len(hidden_img_ids),
        "num_hidden_old_boxes": len(hidden_anns),
        "by_class_age": {str(k): v for k, v in sorted(by_age.items())},
        "by_size": by_size,
        "by_class_contiguous": {str(k): v for k, v in sorted(by_class.items())},
        "source_train_ann": src_train_path,
        "output": out,
        "isolation_statement": ("Used ONLY by oracle training (behind "
            "--allow-oracle-diagnostic) and the offline oracle-reference gradient "
            "probe. NEVER read by valid MS-A/MS-C cache/calibration/training."),
    }
    man_path = out.replace(".json", ".manifest.json")
    if guard:
        guard(man_path)
    with open(man_path, "w") as f:
        json.dump(man, f, indent=2)

    print(f"[hidden_old] stage={args.stage} old_classes={len(old_idx)} "
          f"hidden_imgs={len(hidden_img_ids)} hidden_boxes={len(hidden_anns)} "
          f"by_age={man['by_class_age']} by_size={by_size}")
    print(f"[hidden_old] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
