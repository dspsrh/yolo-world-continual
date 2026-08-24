#!/usr/bin/env python3
"""Create a tiny deterministic subset of a generated protocol split for
fast smoke testing (Section 19).  Never touches the source dataset.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"))
try:
    from path_guard import assert_safe_write_path
except Exception:
    def assert_safe_write_path(p):
        return p


def subset(in_json, out_json, n_images):
    coco = json.load(open(in_json))
    imgs = sorted(coco["images"], key=lambda im: im["id"])[:n_images]
    keep = {im["id"] for im in imgs}
    anns = [a for a in coco["annotations"] if a["image_id"] in keep]
    coco["images"] = imgs
    coco["annotations"] = anns
    assert_safe_write_path(out_json)
    with open(out_json, "w") as f:
        json.dump(coco, f)
    return len(imgs), len(anns)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-stages", type=int, default=2)
    ap.add_argument("--train-images", type=int, default=48)
    ap.add_argument("--val-images", type=int, default=32)
    args = ap.parse_args()

    assert_safe_write_path(os.path.abspath(args.out_dir))
    os.makedirs(args.out_dir, exist_ok=True)
    for t in range(args.num_stages):
        for kind, n in (("train", args.train_images), ("val", args.val_images)):
            src = os.path.join(args.in_dir, f"instances_{kind}_stage{t}.json")
            dst = os.path.join(args.out_dir, f"instances_{kind}_stage{t}.json")
            ni, na = subset(src, dst, n)
            print(f"[smoke-split] stage{t} {kind}: {ni} imgs {na} anns -> {dst}")
        # copy class texts verbatim
        ct_src = os.path.join(args.in_dir, f"coco_class_texts_stage{t}.json")
        ct_dst = os.path.join(args.out_dir, f"coco_class_texts_stage{t}.json")
        assert_safe_write_path(ct_dst)
        with open(ct_dst, "w") as f:
            json.dump(json.load(open(ct_src)), f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
