#!/usr/bin/env python3
"""Train/eval ONE incremental stage for a LABEL-REPAIR condition (C or D).

Conditions:
  * label_repair               (C): label repair ON,  crop replay OFF
  * object_replay_label_repair (D): label repair ON,  crop replay ON

Identical to the OCR ``run_stage.py`` for a given seed in EVERY field except the
two intended factorial switches. Adds, vs. the base:
  * bbox_head -> ``YOLOWorldHeadLabelRepair`` (ignore-aware; reconstructs the base
    loss when no ignore boxes; positive weight 1.0; no confidence weighting);
  * data_preprocessor -> ``YOLOWDetDataPreprocessorLR`` + collate ``label_repair_collate``
    (thread ignore boxes to the head);
  * ``OldObjectLabelRepair`` inserted right AFTER ``LoadAnnotations`` in every
    (pre_)transform (so it also applies to Mosaic/MixUp sub-images), consuming the
    frozen per-seed teacher cache + threshold file;
  * for D, the already-validated ``ObjectCropReplay`` is additionally inserted
    before ``RandomLoadText`` (identical to OCR condition B).

Eval reuses the fixed-evaluation runner semantics via ``metrics``. No KD / online
teacher / gradient correction (enforced by method_audit_ext).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(_PROJECT_ROOT, "tools", "continual")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")
CONDITIONS = ("label_repair", "object_replay_label_repair")


def _yaml_load(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _find_idx(pipeline, ttype):
    for i, t in enumerate(pipeline):
        if isinstance(t, dict) and t.get("type") == ttype:
            return i
    return -1


def _set_randomloadtext(pipeline, num_classes):
    i = _find_idx(pipeline, "RandomLoadText")
    if i >= 0:
        pipeline[i]["num_neg_samples"] = (num_classes, num_classes)
        pipeline[i]["max_num_samples"] = num_classes


def _insert_after_loadann(pipeline, lr_dict):
    """Insert a copy of lr_dict right after each LoadAnnotations, recursing into
    any nested ``pre_transform`` lists (Mosaic/MixUp)."""
    if not isinstance(pipeline, list):
        return
    i = 0
    while i < len(pipeline):
        t = pipeline[i]
        if isinstance(t, dict):
            for k in ("pre_transform",):
                if isinstance(t.get(k), list):
                    _insert_after_loadann(t[k], lr_dict)
            if t.get("type") == "LoadAnnotations":
                # avoid double-insert
                if not (i + 1 < len(pipeline)
                        and isinstance(pipeline[i + 1], dict)
                        and pipeline[i + 1].get("type") == "OldObjectLabelRepair"):
                    pipeline.insert(i + 1, dict(lr_dict))
                    i += 1
        i += 1


def _insert_replay(pipeline, transform_dict):
    i = _find_idx(pipeline, "RandomLoadText")
    if i < 0:
        raise RuntimeError("RandomLoadText not found; cannot place ObjectCropReplay")
    pipeline.insert(i, dict(transform_dict))
    return i


def build_cfg(args, proto):
    from mmengine.config import Config
    # in-process registration
    import src.old_label_repair.label_repair_transform  # noqa: F401
    import src.old_label_repair.label_repair_head        # noqa: F401
    import src.old_label_repair.data_pipeline            # noqa: F401
    import src.object_crop_replay.replay_transform       # noqa: F401

    stage = args.stage
    cum = proto.cumulative_count(stage)
    cum_names = tuple(proto.names(proto.cumulative_indices(stage)))
    split = os.path.abspath(args.split_dir)
    train_ann = os.path.join(split, f"instances_train_stage{stage}.json")
    val_ann = os.path.join(split, f"instances_val_stage{stage}.json")
    class_texts = os.path.join(split, f"coco_class_texts_stage{stage}.json")

    cfg = Config.fromfile(BASE_CONFIG)
    ci = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
    imports = list(ci.get("imports", []))
    for mod in ("src.old_label_repair.label_repair_transform",
                "src.old_label_repair.label_repair_head",
                "src.old_label_repair.data_pipeline",
                "src.object_crop_replay.replay_transform"):
        if mod not in imports:
            imports.append(mod)
    cfg.custom_imports = dict(imports=imports, allow_failed_imports=False)

    # ---- cumulative vocab + label-repair head/preprocessor ----------
    cfg.model.num_train_classes = cum
    cfg.model.num_test_classes = cum
    cfg.model.bbox_head.type = "YOLOWorldHeadLabelRepair"
    cfg.model.bbox_head.confidence_weighted_loss = False
    cfg.model.bbox_head.online_teacher = False
    cfg.model.bbox_head.head_module.num_classes = cum
    cfg.model.train_cfg.assigner.num_classes = cum
    dp = dict(cfg.model.data_preprocessor)
    dp["type"] = "YOLOWDetDataPreprocessorLR"
    cfg.model.data_preprocessor = dp

    # ---- datasets ----------------------------------------------------
    td = cfg.train_dataloader.dataset
    td.class_text_path = class_texts
    td.dataset.ann_file = train_ann
    td.dataset.data_root = proto.data_root
    td.dataset.data_prefix = dict(img=proto.train_img_prefix)
    td.dataset.metainfo = dict(classes=cum_names)
    _set_randomloadtext(td.pipeline, cum)
    cfg.train_dataloader.collate_fn = dict(type="label_repair_collate")

    vd = cfg.val_dataloader.dataset
    vd.class_text_path = class_texts
    vd.dataset.ann_file = val_ann
    vd.dataset.data_root = proto.data_root
    vd.dataset.data_prefix = dict(img=proto.val_img_prefix)
    vd.dataset.metainfo = dict(classes=cum_names)
    cfg.test_dataloader = cfg.val_dataloader
    cfg.val_evaluator = dict(type="mmdet.CocoMetric", proposal_nums=(100, 1, 10),
                             ann_file=val_ann, metric="bbox", classwise=True)
    cfg.test_evaluator = cfg.val_evaluator

    # ---- schedule (shared) ------------------------------------------
    sch = proto.schedule
    max_epochs = int(args.max_epochs) if args.max_epochs else int(sch.get("max_epochs", 20))
    close_mosaic = int(args.close_mosaic) if args.close_mosaic is not None else int(sch.get("close_mosaic_epochs", 10))
    bs = int(args.batch_size) if args.batch_size else int(sch.get("batch_size", 16))
    cfg.train_dataloader.batch_size = bs
    cfg.train_dataloader.persistent_workers = False
    cfg.val_dataloader.persistent_workers = False
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs,
                         val_interval=max_epochs + 1)
    cfg.default_hooks.param_scheduler.max_epochs = max_epochs
    cfg.default_hooks.checkpoint.max_keep_ckpts = 3
    cfg.default_hooks.checkpoint.save_best = None
    cfg.default_hooks.checkpoint.save_last = True
    cfg.default_hooks.checkpoint.interval = int(args.ckpt_interval) if args.ckpt_interval else int(sch.get("save_epoch_intervals", 5))
    switch_epoch = max_epochs - close_mosaic
    for h in cfg.custom_hooks:
        if h.get("type") == "mmdet.PipelineSwitchHook":
            h.switch_epoch = switch_epoch

    # ---- label-repair transform (C and D) ---------------------------
    lr_dict = dict(type="OldObjectLabelRepair",
                   cache_dir=os.path.abspath(args.cache_dir),
                   thresholds_path=os.path.abspath(args.thresholds),
                   enabled=True,
                   stats_dir=os.path.join(os.path.abspath(args.work_dir), "lr_stats"))
    _insert_after_loadann(cfg.train_dataloader.dataset.pipeline, lr_dict)
    for h in cfg.custom_hooks:
        if h.get("type") == "mmdet.PipelineSwitchHook":
            _set_randomloadtext(h.switch_pipeline, cum)
            _insert_after_loadann(h.switch_pipeline, lr_dict)

    # ---- object-crop replay (D only) --------------------------------
    replay_enabled = (args.condition == "object_replay_label_repair"
                      and stage >= 1 and args.replay_memory_dir)
    replay_params = {}
    if replay_enabled and args.replay_config:
        rc = _yaml_load(args.replay_config).get("replay", {})
        replay_params = {k: v for k, v in rc.items()
                         if k not in ("enabled", "memory_budget_mb", "seed")}
    if replay_enabled:
        stats_dir = os.path.join(os.path.abspath(args.work_dir), "replay_stats")
        tdict = dict(type="ObjectCropReplay",
                     memory_dir=os.path.abspath(args.replay_memory_dir),
                     stage=stage, experiment_seed=args.seed,
                     stats_dir=stats_dir, enabled=True, seed=args.seed,
                     **replay_params)
        _insert_replay(cfg.train_dataloader.dataset.pipeline, tdict)
        for h in cfg.custom_hooks:
            if h.get("type") == "mmdet.PipelineSwitchHook":
                _insert_replay(h.switch_pipeline, tdict)
        cfg.custom_hooks.append(dict(type="ReplayEpochHook"))

    # ---- init / precision / reproducibility -------------------------
    if args.load_from:
        cfg.load_from = os.path.abspath(args.load_from)
    if args.resume:
        cfg.resume = True
    if args.amp and cfg.optim_wrapper.get("type", "OptimWrapper") != "AmpOptimWrapper":
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.setdefault("loss_scale", "dynamic")
    cfg.randomness = dict(seed=int(args.seed), deterministic=False, diff_rank_seed=False)
    cfg.work_dir = os.path.abspath(args.work_dir)

    meta = dict(cumulative=cum, cum_names=cum_names, val_ann=val_ann,
                replay_enabled=replay_enabled, max_epochs=max_epochs,
                label_repair=True)
    return cfg, meta


def do_train(args, proto):
    from mmengine.runner import Runner
    from src.old_label_repair.method_audit_ext import (
        audit_config_lr, audit_runner_lr, assert_clean)

    cfg, meta = build_cfg(args, proto)
    os.makedirs(cfg.work_dir, exist_ok=True)
    cfg.dump(os.path.join(cfg.work_dir, "resolved_config.py"))

    lr_cfg = {"enabled": True, "teacher_mode": "frozen_stage0_cached",
              "online_teacher": False, "refresh_cache_during_training": False,
              "confidence_weighted_loss": False, "positive_loss_weight": 1.0}
    cfg_audit = audit_config_lr(cfg, label_repair_cfg=lr_cfg)
    with open(os.path.join(cfg.work_dir, "method_audit_config.json"), "w") as f:
        json.dump(cfg_audit, f, indent=2)
    assert_clean(cfg_audit)

    runner = Runner.from_cfg(cfg)
    rt_audit = audit_runner_lr(runner)
    with open(os.path.join(cfg.work_dir, "method_audit.json"), "w") as f:
        json.dump({"config": cfg_audit, "runtime": rt_audit}, f, indent=2)
    assert_clean(rt_audit)

    t0 = time.time()
    runner.train()
    dt = time.time() - t0
    with open(os.path.join(cfg.work_dir, "timing.json"), "w") as f:
        json.dump({"train_seconds": dt}, f)
    try:
        import torch
        with open(os.path.join(cfg.work_dir, "gpu_peak.json"), "w") as f:
            json.dump({"peak_alloc_bytes": int(torch.cuda.max_memory_allocated(0))}, f)
    except Exception:
        pass
    print(f"[run_stage_lr] train DONE ({args.condition}) in {dt:.1f}s -> {cfg.work_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["train"])   # eval uses evaluate_fixed.py
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--condition", choices=CONDITIONS, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--cache-dir", required=True, help="frozen teacher cache (this seed)")
    ap.add_argument("--thresholds", required=True, help="frozen threshold file (this seed)")
    ap.add_argument("--load-from", default=None)
    ap.add_argument("--replay-memory-dir", default=None)
    ap.add_argument("--replay-config", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--close-mosaic", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--ckpt-interval", type=int, default=None)
    args = ap.parse_args()

    from src.object_crop_replay.protocol import load_protocol
    proto = load_protocol(args.protocol)
    return do_train(args, proto)


if __name__ == "__main__":
    raise SystemExit(main())
