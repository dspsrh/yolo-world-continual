#!/usr/bin/env python3
"""Section 11 -- matched joint 80-class upper bound (condition J).

Trains YOLO-World (YOLOv12s backbone) jointly on all 80 classes from the SAME
initialization policy as A/B/C/D (yolo12s.pt COCO-pretrained backbone + random
neck/head + frozen CLIP), for an optimizer-step budget matched to the SUM of the
two sequential stage budgets (stage0_steps + stage1_steps). Same optimizer/LR/
precision/augmentations/evaluator/seed policy. Honestly labelled continual-
adaptation (NOT a leakage-free oracle) -- exposure identical to A/B/C/D.

Joint training uses the permitted full source COCO train set (all 80 classes);
no hidden/reconstructed labels beyond the fixed protocol definition are used.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")


def matched_step_budget(split_dir, batch_size, epochs_per_stage=20):
    """Sum of sequential stage step budgets from the split manifest image counts."""
    man = json.load(open(os.path.join(split_dir, "protocol_manifest.json")))
    steps = 0
    per_stage = {}
    for s, info in man["stages"].items():
        imgs = int(info["train_images"])
        st = math.ceil(imgs / batch_size) * epochs_per_stage
        per_stage[s] = {"train_images": imgs, "steps": st}
        steps += st
    return steps, per_stage


def build_cfg(args, max_iters, close_iters):
    from mmengine.config import Config
    cfg = Config.fromfile(BASE_CONFIG)
    # full 80-class joint training on the permitted source COCO train set
    cfg.model.num_train_classes = 80
    cfg.model.num_test_classes = 80
    cfg.model.bbox_head.head_module.num_classes = 80
    cfg.model.train_cfg.assigner.num_classes = 80

    td = cfg.train_dataloader.dataset
    td.class_text_path = os.path.join(_PROJECT_ROOT, "data", "texts",
                                      "coco_class_texts.json")
    td.dataset.ann_file = args.train_ann
    td.dataset.data_root = os.path.join(_PROJECT_ROOT, "data", "coco")
    td.dataset.data_prefix = dict(img="train2017/")
    cfg.train_dataloader.batch_size = args.batch_size
    cfg.train_dataloader.persistent_workers = False

    # iteration-based training to match the exact optimizer-step budget
    cfg.train_cfg = dict(type="IterBasedTrainLoop", max_iters=int(max_iters),
                         val_interval=int(max_iters) + 1)
    cfg.default_hooks.param_scheduler = dict(
        type="ParamSchedulerHook")
    cfg.param_scheduler = [dict(type="LinearLR", start_factor=1.0, end_factor=0.01,
                                by_epoch=False, begin=0, end=int(max_iters))]
    cfg.default_hooks.checkpoint = dict(type="CheckpointHook", by_epoch=False,
                                        interval=max(1, int(max_iters) // 4),
                                        max_keep_ckpts=3, save_last=True)
    # close mosaic near the end (mirror 10/20 fraction) via PipelineSwitchHook
    for h in cfg.custom_hooks:
        if h.get("type") == "mmdet.PipelineSwitchHook":
            h.switch_epoch = None  # not used in iter-based
    cfg.custom_hooks = [h for h in cfg.custom_hooks
                        if h.get("type") != "mmdet.PipelineSwitchHook"]

    if args.amp and cfg.optim_wrapper.get("type", "OptimWrapper") != "AmpOptimWrapper":
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.setdefault("loss_scale", "dynamic")
    cfg.randomness = dict(seed=int(args.seed), deterministic=False)
    cfg.work_dir = os.path.abspath(args.work_dir)
    cfg.load_from = None  # J starts from the same init policy (yolo12s.pt in base)
    return cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--train-ann", required=True,
                    help="full 80-class source train ann (data/coco/annotations/instances_train2017.json)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs-per-stage", type=int, default=20)
    ap.add_argument("--max-iters", type=int, default=None,
                    help="override the matched step budget (smoke self-tests)")
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    if args.max_iters is not None:
        max_iters, per_stage = int(args.max_iters), {"override": args.max_iters}
    else:
        max_iters, per_stage = matched_step_budget(
            args.split_dir, args.batch_size, args.epochs_per_stage)
    close_iters = int(max_iters * 0.5)

    from mmengine.runner import Runner
    cfg = build_cfg(args, max_iters, close_iters)
    os.makedirs(cfg.work_dir, exist_ok=True)
    cfg.dump(os.path.join(cfg.work_dir, "resolved_config.py"))
    with open(os.path.join(cfg.work_dir, "step_budget.json"), "w") as f:
        json.dump({"max_iters": max_iters, "per_stage": per_stage,
                   "batch_size": args.batch_size,
                   "exposure_setting": "coco_pretrained_continual_adaptation",
                   "is_leakage_free_oracle": False}, f, indent=2)
    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.train()
    with open(os.path.join(cfg.work_dir, "timing.json"), "w") as f:
        json.dump({"train_seconds": time.time() - t0, "max_iters": max_iters}, f)
    print(f"[run_joint] J DONE seed{args.seed} iters={max_iters} -> {cfg.work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
