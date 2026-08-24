#!/usr/bin/env python3
"""Phase 4 CLI -- fixed multi-stage evaluation of ONE checkpoint (Section 8).

Evaluates a checkpoint at stage ``t`` on the IMMUTABLE fixed sets and reports, per
task group and by class age / size, the retention metrics:
  * cumulative prompt (all classes seen through stage t) -> main result on the
    cumulative fixed set; AP per task group, old/new, AP50/75, S/M/L, per-class;
  * old-only prompt (classes seen before stage t) -> AP_old on val_seen_after_t{t-1}
    to separate retention from vocabulary competition (competition_gap).

Reuses tools/continual/run_stage.build_cfg (model + cumulative vocab) and
src/object_crop_replay/metrics (pycocotools COCOeval per-category AP).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(_PROJECT_ROOT, "tools", "continual")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _truncate_ann(src_json, n, out_json):
    with open(src_json) as f:
        d = json.load(f)
    keep_ids = set(int(im["id"]) for im in d["images"][:n])
    d["images"] = [im for im in d["images"] if int(im["id"]) in keep_ids]
    d["annotations"] = [a for a in d["annotations"] if int(a["image_id"]) in keep_ids]
    with open(out_json, "w") as f:
        json.dump(d, f)
    return out_json


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--fixed-eval-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prompt-mode", choices=["cumulative", "old_only", "both"],
                    default="both")
    ap.add_argument("--max-images", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.out_dir)
    except Exception:
        pass

    import run_stage as RS  # tools/continual/run_stage.py
    from src.object_crop_replay.protocol import load_protocol
    from src.object_crop_replay import metrics as M
    from mmengine.runner import Runner

    proto = load_protocol(args.protocol)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    fixed = os.path.abspath(args.fixed_eval_dir)

    n2i = {proto.class_order[i]: proto.coco_id(i) for i in range(proto.num_classes)}
    cocoid2contig = {n2i[proto.class_order[i]]: i for i in range(proto.num_classes)}

    def _fixed_set_for(stage, cumulative):
        if not cumulative:
            return os.path.join(fixed, f"val_seen_after_t{stage-1}_fixed.json")
        if stage == proto.num_stages - 1:
            return os.path.join(fixed, f"val_all{proto.num_classes}_fixed.json")
        return os.path.join(fixed, f"val_seen_after_t{stage}_fixed.json")

    results = {}

    def _run(prompt_mode):
        cumulative = (prompt_mode == "cumulative")
        # vocab stage: cumulative -> stage t; old_only -> stage t-1
        vstage = args.stage if cumulative else args.stage - 1
        set_json = _fixed_set_for(args.stage, cumulative)
        if not os.path.exists(set_json):
            return None
        if args.max_images:
            set_json = _truncate_ann(set_json, args.max_images,
                                     os.path.join(out_dir, f"_trunc_{os.path.basename(set_json)}"))
        cargs = SimpleNamespace(
            protocol=args.protocol, split_dir=os.path.join(
                _PROJECT_ROOT, "data", "continual_protocols", proto.name),
            stage=vstage, condition="no_replay", seed=0, work_dir=out_dir,
            load_from=None, replay_memory_dir=None, replay_config=None,
            amp=False, resume=False, max_epochs=None, close_mosaic=None,
            batch_size=args.batch_size, ckpt_interval=None)
        cfg, meta = RS.build_cfg(cargs, proto)
        # point val/test at the FIXED set
        vd = cfg.val_dataloader.dataset
        vd.dataset.ann_file = set_json
        vd.dataset.data_root = proto.data_root
        vd.dataset.data_prefix = dict(img=proto.val_img_prefix)
        cfg.test_dataloader = cfg.val_dataloader
        eval_dir = os.path.join(out_dir, prompt_mode)
        os.makedirs(eval_dir, exist_ok=True)
        cfg.test_evaluator = dict(type="mmdet.CocoMetric", proposal_nums=(100, 1, 10),
                                  ann_file=set_json, metric="bbox", classwise=True,
                                  outfile_prefix=os.path.join(eval_dir, "dets"))
        cfg.val_evaluator = cfg.test_evaluator
        cfg.load_from = os.path.abspath(args.checkpoint)
        cfg.work_dir = eval_dir
        runner = Runner.from_cfg(cfg)
        t0 = time.time()
        runner.test()
        dt = time.time() - t0
        per_cat = M.coco_per_category_ap(set_json, os.path.join(eval_dir, "dets.bbox.json"))
        # per task-group AP
        tg = {}
        for k in range(args.stage + 1):
            ids = [n2i[proto.class_order[i]] for i in proto.new_class_indices(k)]
            tg[f"AP_task{k}"] = M._mean([per_cat[c]["AP"] for c in ids if c in per_cat])
            tg[f"AP_task{k}_S"] = M._mean([per_cat[c]["AP_s"] for c in ids if c in per_cat])
            tg[f"AP_task{k}_M"] = M._mean([per_cat[c]["AP_m"] for c in ids if c in per_cat])
            tg[f"AP_task{k}_L"] = M._mean([per_cat[c]["AP_l"] for c in ids if c in per_cat])
        old_ids = [n2i[proto.class_order[i]] for i in proto.old_class_indices(args.stage)]
        new_ids = [n2i[proto.class_order[i]] for i in proto.new_class_indices(args.stage)]
        summ = M.summarize_stage(per_cat, old_ids, new_ids, contiguous_of_cocoid=cocoid2contig)
        summ.update(tg)
        summ.update({"stage": args.stage, "prompt_mode": prompt_mode,
                     "fixed_set": set_json, "checkpoint": os.path.abspath(args.checkpoint),
                     "eval_seconds": dt})
        with open(os.path.join(eval_dir, "metrics.json"), "w") as f:
            json.dump(summ, f, indent=2)
        return summ

    modes = ["cumulative", "old_only"] if args.prompt_mode == "both" else [args.prompt_mode]
    for mode in modes:
        if mode == "old_only" and args.stage == 0:
            continue  # no "old" set before stage 0
        r = _run(mode)
        if r is not None:
            results[mode] = r

    out = {"stage": args.stage, "checkpoint": os.path.abspath(args.checkpoint),
           "results": results}
    if "cumulative" in results and "old_only" in results:
        out["competition_gap_AP_old"] = (
            results["old_only"]["AP_old"] - results["cumulative"]["AP_old"])
    fm = os.path.join(out_dir, "fixed_metrics_cumulative.json")
    if guard:
        guard(fm)
    with open(fm, "w") as f:
        json.dump(out, f, indent=2)
    cum = results.get("cumulative", {})
    print(f"[eval_fixed_ms] stage={args.stage} AP_all={cum.get('AP_all')} "
          f"AP_old={cum.get('AP_old')} AP_new={cum.get('AP_new')} -> {fm}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
