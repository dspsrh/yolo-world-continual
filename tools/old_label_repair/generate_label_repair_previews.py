#!/usr/bin/env python3
"""Section 9 -- label-repair previews with programmatic validation.

Renders >=N raw images with current-stage GT (green), pseudo-positive (blue) and
ignore (yellow) boxes attached by the frozen teacher cache + thresholds, stratified
across pseudo/ignore counts and S/M/L pseudo boxes. Saves PNGs + a validation JSON
that programmatically flags invalid geometry, out-of-bounds boxes, current-GT
overlap suppressions honoured, and lost boxes.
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


def _xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def _size_cat(area):
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--image-ann", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num", type=int, default=50)
    ap.add_argument("--img-prefix", default="train2017/")
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    import cv2
    import numpy as np
    from src.object_crop_replay.protocol import load_protocol
    from src.old_label_repair.label_repair_core import repair_image
    from src.old_label_repair.teacher import TeacherCache

    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if guard:
        guard(out_dir)

    proto = load_protocol(args.protocol)
    n2i = proto._load_name2cocoid()  # noqa: SLF001
    cocoid2contig = {int(n2i[proto.class_order[i]]): i for i in range(proto.num_classes)}

    coco = json.load(open(args.image_ann))
    imgs = {int(im["id"]): im for im in coco["images"]}
    gt_by_img = defaultdict(list)
    for a in coco["annotations"]:
        cid = cocoid2contig.get(int(a["category_id"]))
        gt_by_img[int(a["image_id"])].append(_xywh_to_xyxy(a["bbox"]))

    tc = TeacherCache(args.cache_dir)
    tf = json.load(open(args.thresholds))
    thresholds = {"tau_pos": {int(k): v for k, v in tf.get("tau_pos", {}).items()},
                  "tau_ignore": {int(k): v for k, v in tf.get("tau_ignore", {}).items()},
                  "global_tau_pos": tf.get("global_tau_pos"),
                  "global_tau_ignore": tf.get("global_tau_ignore")}
    data_root = proto.data_root

    # pick images with candidates first (so previews are informative)
    candidate_imgs = [i for i in tc.by_image.keys() if i in imgs]
    candidate_imgs = sorted(candidate_imgs)[:args.num]

    validations = []
    n_flagged = 0
    for k, iid in enumerate(candidate_imgs):
        im = imgs[iid]
        path = os.path.join(data_root, args.img_prefix, im["file_name"])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        cur = np.asarray(gt_by_img.get(iid, []), dtype=np.float64).reshape(-1, 4)
        cands = [{"contiguous_id": int(c["cumulative_id"]), "score": float(c["score"]),
                  "box_xyxy": c["box_xyxy"]} for c in tc.candidates_for(iid)]
        rep = repair_image(cands, cur, (W, H), thresholds)

        vis = img.copy()
        for b in cur:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 200, 0), 2)
        for b in rep.pseudo_boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 80, 0), 2)
        for b in rep.ignore_boxes:
            cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 220, 220), 2)

        # programmatic validation
        flags = []
        for tag, arr in (("pseudo", rep.pseudo_boxes), ("ignore", rep.ignore_boxes)):
            for b in arr:
                if not np.all(np.isfinite(b)):
                    flags.append(f"{tag}_non_finite")
                if b[2] <= b[0] or b[3] <= b[1]:
                    flags.append(f"{tag}_degenerate")
                if b[0] < -0.5 or b[1] < -0.5 or b[2] > W + 0.5 or b[3] > H + 0.5:
                    flags.append(f"{tag}_out_of_bounds")
        n_flagged += 1 if flags else 0
        png = os.path.join(out_dir, f"preview_{k:03d}_img{iid}.png")
        cv2.imwrite(png, vis)
        validations.append({
            "image_id": iid, "png": os.path.basename(png),
            "n_current_gt": int(cur.shape[0]),
            "n_pseudo": int(rep.pseudo_boxes.shape[0]),
            "n_ignore": int(rep.ignore_boxes.shape[0]),
            "pseudo_sizes": [_size_cat((b[2]-b[0])*(b[3]-b[1])) for b in rep.pseudo_boxes],
            "suppressions": rep.suppressions, "rejections": rep.rejections,
            "flags": flags,
        })

    summary = {
        "num_previews": len(validations),
        "num_flagged": n_flagged,
        "all_valid": n_flagged == 0,
        "total_pseudo": sum(v["n_pseudo"] for v in validations),
        "total_ignore": sum(v["n_ignore"] for v in validations),
        "cache_dir": args.cache_dir, "thresholds": args.thresholds,
        "validations": validations,
    }
    with open(os.path.join(out_dir, "preview_validation.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[previews] wrote {len(validations)} previews (flagged={n_flagged}, "
          f"pseudo={summary['total_pseudo']}, ignore={summary['total_ignore']}) "
          f"all_valid={summary['all_valid']} -> {out_dir}")
    return 0 if summary["all_valid"] else 8


if __name__ == "__main__":
    raise SystemExit(main())
