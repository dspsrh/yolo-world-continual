#!/usr/bin/env python3
"""Generate + programmatically validate object-crop replay previews
(Section 18).

For >= N current-stage images we insert old-class crops and render:
  * original image + original GT boxes (GREEN),
  * replayed image + replay OBJECT boxes (RED) and full paste rectangles
    (BLUE dashed),
with class names, item ids, resize factors, paste coords, attempts and
final overlaps.  Each example is programmatically checked and any anomaly
(out-of-bounds box, wrong label, wrong transformed box, excessive scale,
empty/corrupt crop, severe overlap, too-small object) is FLAGGED.

Writes artifacts/object_crop_replay_preview/{*.png, index.html,
validation.json}.  Exits nonzero if any HARD flag is raised.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.object_crop_replay.protocol import load_protocol
from src.object_crop_replay.replay_memory import ReplayMemory
from src.object_crop_replay.replay_core import ReplayConfig, apply_object_crop_replay
from src.object_crop_replay.geometry import resize_box_in_crop


def draw(ax, img_bgr, title):
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--memory-dir", required=True)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=50)
    ap.add_argument("--replay-config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    memory = ReplayMemory(args.memory_dir)
    os.makedirs(args.out, exist_ok=True)

    # replay config
    rc = {}
    if args.replay_config:
        import yaml
        rc = yaml.safe_load(open(args.replay_config)).get("replay", {})
    rc = {k: v for k, v in rc.items() if k in ReplayConfig.__dataclass_fields__}
    rc["enabled"] = True
    # force at least some insertions for preview clarity
    rc.setdefault("probability", 1.0)
    rc["probability"] = 1.0
    rc.setdefault("max_objects_per_image", 3)
    cfg = ReplayConfig.from_dict(rc)

    # stage image + GT
    stage_json = os.path.join(args.split_dir, f"instances_train_stage{args.stage}.json")
    coco = json.load(open(stage_json))
    imgs = {im["id"]: im for im in coco["images"]}
    cocoid2contig = {proto.coco_id(i): i for i in range(proto.num_classes)}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(a["image_id"], []).append(a)

    img_root = os.path.join(proto.data_root, proto.train_img_prefix.rstrip("/"))
    rng = np.random.default_rng(args.seed)
    order = list(imgs.keys())
    rng.shuffle(order)

    examples = []
    flags_total = []
    for img_id in order:
        if len(examples) >= args.num:
            break
        im = imgs[img_id]
        path = os.path.join(img_root, im["file_name"])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]
        gts = anns_by_img.get(img_id, [])
        gt_boxes, gt_labels, gt_names = [], [], []
        for a in gts:
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            gt_boxes.append([x, y, x + w, y + h])
            c = cocoid2contig.get(a["category_id"], -1)
            gt_labels.append(c)
            gt_names.append(proto.class_order[c] if c >= 0 else "?")
        gt_boxes = np.array(gt_boxes, dtype=np.float64).reshape(-1, 4)

        num_old = len(proto.old_class_indices(args.stage))
        r_rng = np.random.default_rng(_hash(args.seed, img_id))
        new_img, new_boxes, new_labels, stats = apply_object_crop_replay(
            img, gt_boxes, np.array(gt_labels, dtype=np.int64), memory, r_rng, cfg)
        if stats["inserted"] == 0:
            continue

        # ---- programmatic validation ----
        ex_flags = []
        for ins in stats["insertions"]:
            bx = ins["object_box_xyxy"]
            if bx[0] < -1 or bx[1] < -1 or bx[2] > W + 1 or bx[3] > H + 1:
                ex_flags.append(f"box_out_of_bounds {ins['item_id']}")
            if bx[2] - bx[0] < cfg.minimum_box_width or bx[3] - bx[1] < cfg.minimum_box_height:
                ex_flags.append(f"box_too_small {ins['item_id']}")
            # replayed class must be an OLD class (contiguous id < num_old)
            if ins["contiguous_class_id"] >= num_old:
                ex_flags.append(f"replayed_non_old_class {ins['item_id']}")
            if ins["scale"] > cfg.max_scale + 1e-6 or ins["scale"] < cfg.min_scale - 1e-6:
                ex_flags.append(f"scale_out_of_range {ins['item_id']}")
            if ins["iou_existing"] > cfg.max_iou_with_existing_boxes + 1e-6:
                ex_flags.append(f"overlap_existing_exceeded {ins['item_id']}")
            if ins["iou_replay"] > cfg.max_iou_between_replay_boxes + 1e-6:
                ex_flags.append(f"overlap_replay_exceeded {ins['item_id']}")
            # verify transformed box == recomputed from item geometry
            item = next((it for it in memory.items if it["item_id"] == ins["item_id"]), None)
            if item is not None:
                px = ins["paste_xyxy"]
                recomputed = resize_box_in_crop(
                    np.array(item["object_box_in_crop_xyxy"]),
                    ins["sx"], ins["sy"], px[0], px[1])
                recomputed = np.clip(recomputed, [0, 0, 0, 0], [W, H, W, H])
                if not np.allclose(recomputed, bx, atol=1.0):
                    ex_flags.append(f"transformed_box_mismatch {ins['item_id']}")
        flags_total.extend(ex_flags)

        # ---- render ----
        idx = len(examples)
        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        draw(axes[0], img, f"ORIGINAL img_id={img_id} ({len(gt_boxes)} GT)")
        for b, nm in zip(gt_boxes, gt_names):
            axes[0].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                              fill=False, edgecolor="lime", linewidth=1.5))
            axes[0].text(b[0], max(0, b[1] - 2), nm, color="lime", fontsize=7)
        draw(axes[1], new_img, f"REPLAYED (+{stats['inserted']} old-class crops)")
        for b, nm in zip(gt_boxes, gt_names):
            axes[1].add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                              fill=False, edgecolor="lime", linewidth=1.0, alpha=0.5))
        for ins in stats["insertions"]:
            px = ins["paste_xyxy"]
            axes[1].add_patch(Rectangle((px[0], px[1]), px[2] - px[0], px[3] - px[1],
                              fill=False, edgecolor="deepskyblue", linewidth=1.2, linestyle="--"))
            bx = ins["object_box_xyxy"]
            axes[1].add_patch(Rectangle((bx[0], bx[1]), bx[2] - bx[0], bx[3] - bx[1],
                              fill=False, edgecolor="red", linewidth=1.8))
            axes[1].text(bx[0], max(0, bx[1] - 2),
                         f"{ins['class_name']} s={ins['scale']:.2f}",
                         color="red", fontsize=7)
        png = f"preview_{idx:03d}.png"
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, png), dpi=90)
        plt.close(fig)

        examples.append(dict(
            index=idx, png=png, img_id=img_id, file_name=im["file_name"],
            n_gt=int(len(gt_boxes)), n_inserted=stats["inserted"],
            insertions=stats["insertions"], flags=ex_flags))

    # ---- index.html ----
    with open(os.path.join(args.out, "index.html"), "w") as f:
        f.write("<html><head><meta charset='utf-8'><title>Object-Crop Replay Previews</title>"
                "<style>body{font-family:sans-serif}img{max-width:100%;border:1px solid #ccc}"
                ".ex{margin:18px 0;padding:10px;border-bottom:1px solid #eee}"
                ".flag{color:#b00;font-weight:bold}</style></head><body>")
        f.write(f"<h2>Object-Crop Replay Previews ({len(examples)} examples)</h2>")
        f.write("<p>GREEN = original GT boxes; RED = replayed object boxes; "
                "BLUE dashed = full paste rectangle.</p>")
        for ex in examples:
            f.write(f"<div class='ex'><h4>#{ex['index']} img_id={ex['img_id']} "
                    f"({ex['file_name']}) GT={ex['n_gt']} inserted={ex['n_inserted']}</h4>")
            if ex["flags"]:
                f.write(f"<p class='flag'>FLAGS: {ex['flags']}</p>")
            f.write(f"<img src='{ex['png']}'/>")
            f.write("<ul>")
            for ins in ex["insertions"]:
                f.write(f"<li>{ins['class_name']} (id={ins['contiguous_class_id']}, "
                        f"item={ins['item_id']}) scale={ins['scale']:.3f} "
                        f"paste={[round(v,1) for v in ins['paste_xyxy']]} "
                        f"box={[round(v,1) for v in ins['object_box_xyxy']]} "
                        f"attempts={ins['attempts']} iou_gt={ins['iou_existing']:.3f} "
                        f"iou_replay={ins['iou_replay']:.3f}</li>")
            f.write("</ul></div>")
        f.write("</body></html>")

    validation = {
        "num_examples": len(examples),
        "requested": args.num,
        "total_insertions": int(sum(e["n_inserted"] for e in examples)),
        "hard_flags": flags_total,
        "passed": len(flags_total) == 0 and len(examples) >= args.num,
    }
    with open(os.path.join(args.out, "validation.json"), "w") as f:
        json.dump(validation, f, indent=2)

    print(f"[previews] generated {len(examples)} examples "
          f"(requested {args.num}); insertions={validation['total_insertions']}; "
          f"hard_flags={len(flags_total)}")
    if not validation["passed"]:
        print(f"[previews] VALIDATION FAILED: flags={flags_total[:10]} "
              f"examples={len(examples)}", file=sys.stderr)
        return 1
    print(f"[previews] OK -> {os.path.join(args.out, 'index.html')}")
    return 0


def _hash(seed, img_id):
    import hashlib
    return int.from_bytes(hashlib.sha256(f"{seed}|{img_id}".encode()).digest()[:8], "little")


if __name__ == "__main__":
    raise SystemExit(main())
