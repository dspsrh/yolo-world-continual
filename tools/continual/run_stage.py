#!/usr/bin/env python3
"""Train or evaluate ONE incremental stage of the YOLOv12s-backbone
YOLO-World model under a given condition/seed (Sections 11, 13, 14, 15).

Both conditions (no_replay / replay) build from the SAME proven base
config (configs/yoloworld_s_yolo12s_coco.py) and differ ONLY by whether
the ObjectCropReplay transform is inserted (Section 14).  No KD / teacher
/ CPR / IKS / ERD / GDA / pseudo-labels are ever added.

Usage (train):
  run_stage.py train --protocol P --split-dir D --stage T --condition C \
      --seed S --work-dir W [--load-from CKPT] [--replay-memory-dir M] \
      [--replay-config R.yaml] [--amp] [--resume]

Usage (eval):
  run_stage.py eval --protocol P --split-dir D --stage T --condition C \
      --seed S --work-dir W --eval-checkpoint CKPT
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")


def _yaml_load(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def _find_transform_idx(pipeline, ttype):
    for i, t in enumerate(pipeline):
        if isinstance(t, dict) and t.get("type") == ttype:
            return i
    return -1


def _set_randomloadtext(pipeline, num_classes):
    i = _find_transform_idx(pipeline, "RandomLoadText")
    if i >= 0:
        pipeline[i]["num_neg_samples"] = (num_classes, num_classes)
        pipeline[i]["max_num_samples"] = num_classes


def _insert_replay(pipeline, transform_dict):
    i = _find_transform_idx(pipeline, "RandomLoadText")
    if i < 0:
        raise RuntimeError("RandomLoadText not found; cannot place ObjectCropReplay")
    pipeline.insert(i, dict(transform_dict))
    return i


def build_cfg(args, proto):
    from mmengine.config import Config

    stage = args.stage
    cum = proto.cumulative_count(stage)
    cum_names = tuple(proto.names(proto.cumulative_indices(stage)))
    split = os.path.abspath(args.split_dir)
    train_ann = os.path.join(split, f"instances_train_stage{stage}.json")
    val_ann = os.path.join(split, f"instances_val_stage{stage}.json")
    class_texts = os.path.join(split, f"coco_class_texts_stage{stage}.json")

    cfg = Config.fromfile(BASE_CONFIG)

    # force in-process registration of ObjectCropReplay + hooks into the
    # mmyolo registries (belt-and-braces alongside cfg.custom_imports)
    import src.object_crop_replay.replay_transform  # noqa: F401

    # make the replay transform + hooks importable/registered
    ci = cfg.get("custom_imports", dict(imports=[], allow_failed_imports=False))
    imports = list(ci.get("imports", []))
    for mod in ("src.object_crop_replay.replay_transform",):
        if mod not in imports:
            imports.append(mod)
    cfg.custom_imports = dict(imports=imports, allow_failed_imports=False)

    # ---- cumulative vocabulary sizing (Section 10) -------------------
    cfg.model.num_train_classes = cum
    cfg.model.num_test_classes = cum
    cfg.model.bbox_head.head_module.num_classes = cum
    cfg.model.train_cfg.assigner.num_classes = cum

    # ---- train dataset ----------------------------------------------
    td = cfg.train_dataloader.dataset            # MultiModalDataset
    td.class_text_path = class_texts
    td.dataset.ann_file = train_ann
    td.dataset.data_root = proto.data_root
    td.dataset.data_prefix = dict(img=proto.train_img_prefix)
    td.dataset.metainfo = dict(classes=cum_names)
    _set_randomloadtext(td.pipeline, cum)

    # ---- val dataset + evaluator ------------------------------------
    vd = cfg.val_dataloader.dataset
    vd.class_text_path = class_texts
    vd.dataset.ann_file = val_ann
    vd.dataset.data_root = proto.data_root
    vd.dataset.data_prefix = dict(img=proto.val_img_prefix)
    vd.dataset.metainfo = dict(classes=cum_names)
    cfg.test_dataloader = cfg.val_dataloader

    cfg.val_evaluator = dict(
        type="mmdet.CocoMetric", proposal_nums=(100, 1, 10),
        ann_file=val_ann, metric="bbox", classwise=True)
    cfg.test_evaluator = cfg.val_evaluator

    # ---- schedule (shared by both conditions) -----------------------
    sch = proto.schedule
    max_epochs = int(args.max_epochs) if getattr(args, "max_epochs", None) else int(sch.get("max_epochs", 20))
    close_mosaic = int(args.close_mosaic) if getattr(args, "close_mosaic", None) is not None else int(sch.get("close_mosaic_epochs", 10))
    bs = int(args.batch_size) if getattr(args, "batch_size", None) else int(sch.get("batch_size", 16))
    cfg.train_dataloader.batch_size = bs
    cfg.train_dataloader.persistent_workers = False   # for ReplayEpochHook + fairness
    cfg.val_dataloader.persistent_workers = False
    # validate only via the dedicated eval step (keeps train time comparable)
    cfg.train_cfg = dict(type="EpochBasedTrainLoop", max_epochs=max_epochs,
                         val_interval=max_epochs + 1)
    cfg.default_hooks.param_scheduler.max_epochs = max_epochs
    cfg.default_hooks.checkpoint.max_keep_ckpts = 3
    cfg.default_hooks.checkpoint.save_best = None
    cfg.default_hooks.checkpoint.save_last = True
    ckpt_interval = int(args.ckpt_interval) if getattr(args, "ckpt_interval", None) else int(sch.get("save_epoch_intervals", 5))
    cfg.default_hooks.checkpoint.interval = ckpt_interval

    # PipelineSwitchHook (close mosaic) is custom_hooks[1] in the base
    switch_epoch = max_epochs - close_mosaic
    for h in cfg.custom_hooks:
        if h.get("type") == "mmdet.PipelineSwitchHook":
            h.switch_epoch = switch_epoch

    # ---- replay insertion (ONLY difference between conditions) -------
    stats_dir = os.path.join(os.path.abspath(args.work_dir), "replay_stats")
    stats_jsonl = os.path.join(os.path.abspath(args.work_dir), "replay_statistics.jsonl")
    replay_enabled = (args.condition == "replay" and stage >= 1
                      and args.replay_memory_dir)
    replay_params = {}
    if args.condition == "replay" and args.replay_config:
        rc = _yaml_load(args.replay_config).get("replay", {})
        replay_params = {k: v for k, v in rc.items()
                         if k not in ("enabled", "memory_budget_mb", "seed")}
    if replay_enabled:
        tdict = dict(type="ObjectCropReplay",
                     memory_dir=os.path.abspath(args.replay_memory_dir),
                     stage=stage, experiment_seed=args.seed,
                     stats_dir=stats_dir, enabled=True, seed=args.seed,
                     **replay_params)
        _insert_replay(cfg.train_dataloader.dataset.pipeline, tdict)
        # also into the close-mosaic (stage-2) switch pipeline
        for h in cfg.custom_hooks:
            if h.get("type") == "mmdet.PipelineSwitchHook":
                _set_randomloadtext(h.switch_pipeline, cum)
                _insert_replay(h.switch_pipeline, tdict)
        cfg.custom_hooks.append(dict(type="ReplayEpochHook"))
        cfg.custom_hooks.append(dict(type="ReplayStatsLoggerHook",
                                     stats_dir=stats_dir, out_jsonl=stats_jsonl))
        os.environ["OCR_REPLAY_STATS_DIR"] = stats_dir
        os.environ["OCR_REPLAY_STATS_JSONL"] = stats_jsonl
    else:
        # keep RandomLoadText sizing correct in the stage-2 pipeline too
        for h in cfg.custom_hooks:
            if h.get("type") == "mmdet.PipelineSwitchHook":
                _set_randomloadtext(h.switch_pipeline, cum)

    # ---- init / resume ----------------------------------------------
    if args.load_from:
        cfg.load_from = os.path.abspath(args.load_from)
    if getattr(args, "resume", False):
        cfg.resume = True

    # ---- precision (identical for both conditions) ------------------
    if args.amp and cfg.optim_wrapper.get("type", "OptimWrapper") != "AmpOptimWrapper":
        cfg.optim_wrapper.type = "AmpOptimWrapper"
        cfg.optim_wrapper.setdefault("loss_scale", "dynamic")

    # ---- reproducibility --------------------------------------------
    cfg.randomness = dict(seed=int(args.seed), deterministic=False,
                          diff_rank_seed=False)
    cfg.work_dir = os.path.abspath(args.work_dir)

    return cfg, dict(cumulative=cum, cum_names=cum_names, train_ann=train_ann,
                     val_ann=val_ann, class_texts=class_texts,
                     replay_enabled=replay_enabled, max_epochs=max_epochs)


def write_run_manifest(cfg, args, proto, meta, extra=None):
    import torch
    man = {
        "run_id": os.path.basename(os.path.abspath(args.work_dir)),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hostname": os.uname().nodename,
        "protocol": proto.name,
        "stage": args.stage,
        "condition": args.condition,
        "seed": args.seed,
        "cumulative_classes": meta["cumulative"],
        "cumulative_names": list(meta["cum_names"]),
        "new_class_indices": proto.new_class_indices(args.stage),
        "old_class_indices": proto.old_class_indices(args.stage),
        "vocabulary": proto.vocabulary_report(args.stage),
        "load_from": getattr(cfg, "load_from", None),
        "replay_enabled": meta["replay_enabled"],
        "max_epochs": meta["max_epochs"],
        "batch_size": cfg.train_dataloader.batch_size,
        "base_lr": cfg.optim_wrapper.optimizer.lr,
        "python": sys.executable,
        "venv": os.path.realpath(sys.prefix),
        "torch": str(torch.__version__),
        "torch_cuda": str(torch.version.cuda),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else None,
        "HOME_REAL": os.environ.get("HOME_REAL"),
        "PROJECT_ROOT": os.environ.get("PROJECT_ROOT"),
        "YOLO_IOD_ROOT": os.environ.get("YOLO_IOD_ROOT"),
    }
    if extra:
        man.update(extra)
    # JSON is the robust source of truth; also emit YAML best-effort.
    with open(os.path.join(cfg.work_dir, "run_manifest.json"), "w") as f:
        json.dump(man, f, indent=2, default=str)
    try:
        import yaml
        with open(os.path.join(cfg.work_dir, "run_manifest.yaml"), "w") as f:
            yaml.safe_dump(json.loads(json.dumps(man, default=str)), f, sort_keys=False)
    except Exception as e:
        print(f"[run_stage] WARN: yaml manifest failed ({e}); json written")
    return man


def do_train(args, proto):
    from mmengine.runner import Runner
    from src.object_crop_replay.method_audit import audit_config, audit_runner, assert_clean

    cfg, meta = build_cfg(args, proto)
    os.makedirs(cfg.work_dir, exist_ok=True)
    cfg.dump(os.path.join(cfg.work_dir, "resolved_config.py"))

    # static method audit (fail loudly on forbidden mechanism)
    cfg_audit = audit_config(cfg)
    with open(os.path.join(cfg.work_dir, "method_audit_config.json"), "w") as f:
        json.dump(cfg_audit, f, indent=2)
    assert_clean(cfg_audit)

    runner = Runner.from_cfg(cfg)

    rt_audit = audit_runner(runner)
    with open(os.path.join(cfg.work_dir, "method_audit.json"), "w") as f:
        json.dump({"config": cfg_audit, "runtime": rt_audit}, f, indent=2)
    assert_clean(rt_audit)

    write_run_manifest(cfg, args, proto, meta,
                       extra={"method_audit": {"config_ok": not cfg_audit["violations"],
                                               "runtime_ok": not rt_audit["violations"],
                                               "trainable_params": rt_audit["info"].get("trainable_params"),
                                               "total_params": rt_audit["info"].get("total_params")}})
    t0 = time.time()
    runner.train()
    dt = time.time() - t0
    with open(os.path.join(cfg.work_dir, "timing.json"), "w") as f:
        json.dump({"train_seconds": dt}, f, indent=2)
    # peak GPU memory
    try:
        import torch
        with open(os.path.join(cfg.work_dir, "gpu_peak.json"), "w") as f:
            json.dump({"peak_alloc_bytes": int(torch.cuda.max_memory_allocated(0))}, f)
    except Exception:
        pass
    # final replay-statistics aggregate (Section 16/22)
    if meta["replay_enabled"]:
        try:
            from src.object_crop_replay.replay_transform import aggregate_replay_stats
            agg = aggregate_replay_stats(os.path.join(cfg.work_dir, "replay_stats"))
            if agg is not None:
                with open(os.path.join(cfg.work_dir, "replay_statistics.json"), "w") as f:
                    json.dump(agg, f, indent=2)
                print(f"[run_stage] replay stats: applied={agg.get('applied')} "
                      f"inserted={agg.get('inserted')}")
        except Exception as e:
            print(f"[run_stage] WARN: replay stats aggregate failed: {e}")
    print(f"[run_stage] train DONE in {dt:.1f}s -> {cfg.work_dir}")
    return 0


def do_eval(args, proto):
    from mmengine.runner import Runner
    from src.object_crop_replay import metrics as M

    cfg, meta = build_cfg(args, proto)
    eval_dir = os.path.join(os.path.abspath(args.work_dir),
                            f"eval_stage{args.stage}")
    os.makedirs(eval_dir, exist_ok=True)
    cfg.load_from = os.path.abspath(args.eval_checkpoint)
    cfg.work_dir = os.path.abspath(args.work_dir)
    # dump detections for authoritative per-category AP
    cfg.test_evaluator = dict(
        type="mmdet.CocoMetric", proposal_nums=(100, 1, 10),
        ann_file=meta["val_ann"], metric="bbox", classwise=True,
        outfile_prefix=os.path.join(eval_dir, "dets"))
    cfg.val_evaluator = cfg.test_evaluator

    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.test()
    eval_dt = time.time() - t0

    dt_json = os.path.join(eval_dir, "dets.bbox.json")
    per_cat = M.coco_per_category_ap(meta["val_ann"], dt_json)

    # map coco id -> contiguous / membership
    name2cocoid = {proto.class_order[i]: proto.coco_id(i) for i in range(proto.num_classes)}
    cocoid2contig = {name2cocoid[proto.class_order[i]]: i for i in range(proto.num_classes)}
    old_idx = proto.old_class_indices(args.stage)
    new_idx = proto.new_class_indices(args.stage)
    old_cocoids = [name2cocoid[proto.class_order[i]] for i in old_idx]
    new_cocoids = [name2cocoid[proto.class_order[i]] for i in new_idx]

    summary = M.summarize_stage(per_cat, old_cocoids, new_cocoids,
                                contiguous_of_cocoid=cocoid2contig)
    summary.update({
        "protocol": proto.name, "stage": args.stage,
        "condition": args.condition, "seed": args.seed,
        "checkpoint": cfg.load_from, "eval_seconds": eval_dt,
        "val_ann": meta["val_ann"],
        "old_class_coco_ids": old_cocoids, "new_class_coco_ids": new_cocoids,
        "evaluator": {"type": "CocoMetric", "metric": "bbox",
                      "proposal_nums": [100, 1, 10], "classwise": True},
    })
    with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # per-class AP CSV
    with open(os.path.join(eval_dir, "per_class_ap.csv"), "w") as f:
        f.write("coco_id,contiguous_id,name,membership,AP,AP50,AP75,AP_s,AP_m,AP_l\n")
        for row in summary["per_class_table"]:
            f.write("{coco_id},{contiguous_id},{name},{membership},{AP:.6f},"
                    "{AP50:.6f},{AP75:.6f},{AP_s:.6f},{AP_m:.6f},{AP_l:.6f}\n".format(**row))
    print(f"[run_stage] eval DONE: AP_all={summary['AP_all']:.4f} "
          f"AP_old={summary['AP_old']:.4f} AP_new={summary['AP_new']:.4f} "
          f"-> {eval_dir}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["train", "eval"])
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--condition", choices=["no_replay", "replay"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--load-from", default=None)
    ap.add_argument("--replay-memory-dir", default=None)
    ap.add_argument("--replay-config", default=None)
    ap.add_argument("--eval-checkpoint", default=None)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None, help="override schedule max_epochs (smoke)")
    ap.add_argument("--close-mosaic", type=int, default=None, help="override close_mosaic_epochs (smoke)")
    ap.add_argument("--batch-size", type=int, default=None, help="override batch size (smoke)")
    ap.add_argument("--ckpt-interval", type=int, default=None, help="override checkpoint interval (smoke)")
    args = ap.parse_args()

    from src.object_crop_replay.protocol import load_protocol
    proto = load_protocol(args.protocol)

    if args.mode == "train":
        return do_train(args, proto)
    else:
        if not args.eval_checkpoint:
            print("[run_stage] --eval-checkpoint required for eval", file=sys.stderr)
            return 2
        return do_eval(args, proto)


if __name__ == "__main__":
    raise SystemExit(main())
