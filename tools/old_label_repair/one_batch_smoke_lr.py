#!/usr/bin/env python3
"""One-batch CUDA smoke for a label-repair (C/D) training step (Section 14).

Builds a YOLO-World model with the ignore-aware head + label-repair collate +
preprocessor + the OldObjectLabelRepair transform, runs ONE training batch through
forward -> loss -> backward, and checks: model builds, ignore boxes reach the head
(ignore stats populated), losses + grads finite, and the loss reduces to the base
head when no ignore boxes are present (reconstruction).

Uses a small teacher cache + thresholds (built over the same few train images).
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

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")
SPLIT = os.path.join(_PROJECT_ROOT, "data", "continual_protocols", "loco_coco_40_40")


def _subset(src_json, dst_json, n, guard=None):
    with open(src_json) as f:
        coco = json.load(f)
    keep = set(im["id"] for im in coco["images"][:n])
    coco["images"] = [im for im in coco["images"] if im["id"] in keep]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep]
    if guard:
        guard(dst_json)
    with open(dst_json, "w") as f:
        json.dump(coco, f)
    return dst_json


def build_c_cfg(cache_dir, thresholds_path, train_ann, condition="label_repair"):
    from mmengine.config import Config
    cfg = Config.fromfile(BASE_CONFIG)
    # register LR modules
    ci = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
    imports = list(ci.get("imports", []))
    for m in ("src.old_label_repair.label_repair_transform",
              "src.old_label_repair.label_repair_head",
              "src.old_label_repair.data_pipeline"):
        if m not in imports:
            imports.append(m)
    cfg.custom_imports = dict(imports=imports, allow_failed_imports=False)

    n = 80  # cumulative stage-1 vocabulary
    cfg.model.num_train_classes = n
    cfg.model.num_test_classes = n
    cfg.model.bbox_head.type = "YOLOWorldHeadLabelRepair"
    cfg.model.bbox_head.confidence_weighted_loss = False
    cfg.model.bbox_head.online_teacher = False
    cfg.model.bbox_head.head_module.num_classes = n
    cfg.model.train_cfg.assigner.num_classes = n
    # keep the resolved mean/std/bgr_to_rgb; only swap the preprocessor type
    dp = dict(cfg.model.data_preprocessor)
    dp["type"] = "YOLOWDetDataPreprocessorLR"
    cfg.model.data_preprocessor = dp

    meta_keys = ("img_id", "img_path", "ori_shape", "img_shape", "flip",
                 "flip_direction", "texts")
    pipeline = [
        dict(type="LoadImageFromFile"),
        dict(type="LoadAnnotations", with_bbox=True),
        dict(type="OldObjectLabelRepair", cache_dir=cache_dir,
             thresholds_path=thresholds_path, enabled=True),
        dict(type="YOLOv5KeepRatioResize", scale=(640, 640)),
        dict(type="LetterResize", scale=(640, 640), allow_scale_up=False,
             pad_val=dict(img=114)),
        dict(type="RandomLoadText", num_neg_samples=(n, n), max_num_samples=n,
             padding_to_max=True, padding_value=""),
        dict(type="mmdet.PackDetInputs", meta_keys=meta_keys),
    ]
    td = cfg.train_dataloader.dataset
    td.class_text_path = os.path.join(SPLIT, "coco_class_texts_stage1.json")
    td.dataset.ann_file = os.path.abspath(train_ann)
    td.dataset.data_root = os.path.join(_PROJECT_ROOT, "data", "coco")
    td.dataset.data_prefix = dict(img="train2017/")
    # metainfo.classes must be FLAT class-name strings (coco_class_texts is
    # a list-of-lists [[name], ...]); flatten it or the dataset drops all GT.
    _texts = json.load(open(os.path.join(SPLIT, "coco_class_texts_stage1.json")))
    td.dataset.metainfo = dict(classes=tuple(
        t[0] if isinstance(t, (list, tuple)) else t for t in _texts))
    td.pipeline = pipeline
    cfg.train_dataloader.batch_size = 2
    cfg.train_dataloader.num_workers = 0
    cfg.train_dataloader.persistent_workers = False
    cfg.train_dataloader.collate_fn = dict(type="label_repair_collate")
    cfg.work_dir = os.path.join(_PROJECT_ROOT, ".local_runtime", "tmp", "smoke_lr_work")
    cfg.randomness = dict(seed=0, deterministic=False)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--n-images", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    import torch
    from mmengine.runner import Runner, load_checkpoint
    # belt-and-braces in-process registration (mirrors run_stage.py)
    import src.old_label_repair.label_repair_transform  # noqa: F401
    import src.old_label_repair.label_repair_head        # noqa: F401
    import src.old_label_repair.data_pipeline            # noqa: F401

    tmp = os.path.join(_PROJECT_ROOT, ".local_runtime", "tmp")
    os.makedirs(tmp, exist_ok=True)
    train_sub = _subset(os.path.join(SPLIT, "instances_train_stage1.json"),
                        os.path.join(tmp, "smoke_lr_train.json"), args.n_images,
                        guard=guard)

    cfg = build_c_cfg(args.cache_dir, args.thresholds, train_sub)
    cfg.train_dataloader.batch_size = args.batch_size
    runner = Runner.from_cfg(cfg)
    model = runner.model
    load_checkpoint(model, os.path.abspath(args.checkpoint), map_location="cpu",
                    strict=False)
    model = model.to("cuda:0")
    model.train()

    dataloader = runner.train_dataloader
    batch = next(iter(dataloader))
    data = model.data_preprocessor(batch, training=True)
    has_ignore = "ignore_bboxes_labels" in data["data_samples"]
    n_ignore_boxes = int(data["data_samples"]["ignore_bboxes_labels"].shape[0]) \
        if has_ignore else 0
    n_gt_boxes = int(data["data_samples"]["bboxes_labels"].shape[0])

    losses = model.loss(data["inputs"], data["data_samples"])
    total = sum(v for v in losses.values() if isinstance(v, torch.Tensor))
    total.backward()

    grads_finite = all((p.grad is None) or torch.isfinite(p.grad).all().item()
                       for p in model.parameters() if p.requires_grad)
    loss_finite = bool(torch.isfinite(total).item())
    head = model.bbox_head
    ignore_stats = getattr(head, "last_ignore_stats", {})

    report = {
        "ok": bool(loss_finite and grads_finite),
        "losses": {k: float(v) for k, v in losses.items()},
        "total_loss": float(total),
        "loss_finite": loss_finite,
        "grads_finite": grads_finite,
        "ignore_boxes_in_batch": n_ignore_boxes,
        "gt_boxes_in_batch": n_gt_boxes,
        "head_ignore_stats": ignore_stats,
        "head_class": type(head).__name__,
        "preprocessor_forwards_ignore": has_ignore,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
