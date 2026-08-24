#!/usr/bin/env python3
"""Phase 1 execution -- evaluate a checkpoint on the FIXED evaluation sets in a
given prompt mode (Section 5).

Two prompt modes, each a single forward pass over the relevant fixed image set:

  old_only   : prompt with the 40 OLD classes only; run over val_old_fixed.json;
               -> AP_old (retention without novel-prompt competition) + S/M/L.
  cumulative : prompt with all 80 classes; run over val_all_fixed.json (the union
               image set); the dumped detections carry correct COCO category ids,
               so per-category AP is then computed against EACH fixed GT json:
                 old  -> val_old_fixed.json   (AP_old cumulative + S/M/L)
                 new  -> val_new_fixed.json   (AP_new cumulative)
                 all  -> val_all_fixed.json   (AP_all cumulative)

Nothing about confidence thresholds, NMS, max detections, image size, or evaluator
behaviour changes between conditions or modes. Original COCO category ids are
preserved. Output metrics.json records the checkpoint sha256, exact prompt order,
evaluated image ids (via the fixed manifest), and evaluator settings.

The heavy 3-seed x 2-condition x 2-mode sweep is driven by the detached master
pipeline; this tool evaluates ONE (checkpoint, prompt_mode) and is also usable
for smoke tests via --max-images.
"""
from __future__ import annotations

import argparse
import hashlib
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
FIXED_DIR = os.path.join(_PROJECT_ROOT, "data", "continual_protocols",
                         "loco_coco_40_40", "fixed_evaluation")


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _subset_ann(src_json: str, dst_json: str, max_images: int, guard=None) -> str:
    """Write a deterministic small subset (first N image ids) for smoke tests."""
    with open(src_json) as f:
        coco = json.load(f)
    keep_ids = set(im["id"] for im in coco["images"][:max_images])
    coco["images"] = [im for im in coco["images"] if im["id"] in keep_ids]
    coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in keep_ids]
    if guard is not None:
        guard(dst_json)
    with open(dst_json, "w") as f:
        json.dump(coco, f)
    return dst_json


def build_eval_cfg(protocol_path, prompt_mode, dataloader_ann, checkpoint,
                   work_dir, eval_dir, num_workers=2):
    from mmengine.config import Config
    from src.object_crop_replay.protocol import load_protocol

    proto = load_protocol(protocol_path)
    if prompt_mode == "old_only":
        idxs = list(range(0, proto.stage_sizes[0]))
        class_texts = os.path.join(_PROJECT_ROOT, "data", "continual_protocols",
                                   proto.name, "coco_class_texts_stage0.json")
    elif prompt_mode == "cumulative":
        idxs = proto.cumulative_indices(proto.num_stages - 1)
        class_texts = os.path.join(_PROJECT_ROOT, "data", "continual_protocols",
                                   proto.name, "coco_class_texts_stage1.json")
    else:
        raise ValueError(prompt_mode)
    names = tuple(proto.names(idxs))
    n = len(names)

    cfg = Config.fromfile(BASE_CONFIG)
    cfg.model.num_train_classes = n
    cfg.model.num_test_classes = n
    cfg.model.bbox_head.head_module.num_classes = n
    if "train_cfg" in cfg.model and cfg.model.train_cfg:
        cfg.model.train_cfg.assigner.num_classes = n

    vd = cfg.val_dataloader.dataset
    vd.class_text_path = class_texts
    vd.dataset.ann_file = dataloader_ann
    vd.dataset.data_root = proto.data_root
    vd.dataset.data_prefix = dict(img=proto.val_img_prefix)
    vd.dataset.metainfo = dict(classes=names)
    cfg.val_dataloader.num_workers = num_workers
    cfg.val_dataloader.persistent_workers = False
    cfg.test_dataloader = cfg.val_dataloader

    cfg.test_evaluator = dict(
        type="mmdet.CocoMetric", proposal_nums=(100, 1, 10),
        ann_file=dataloader_ann, metric="bbox", classwise=True,
        outfile_prefix=os.path.join(eval_dir, "dets"))
    cfg.val_evaluator = cfg.test_evaluator

    cfg.load_from = os.path.abspath(checkpoint)
    cfg.work_dir = os.path.abspath(work_dir)
    cfg.randomness = dict(seed=0, deterministic=False, diff_rank_seed=False)
    # eval-only: no training loop needed
    return cfg, proto, list(idxs), names, class_texts


def evaluate(protocol_path, checkpoint, prompt_mode, out_dir, *, max_images=None,
             guard=None, num_workers=2):
    from mmengine.runner import Runner
    from src.object_crop_replay import metrics as M

    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    if guard is not None:
        guard(out_dir)

    # choose the dataloader image set for this mode (absolute paths: mmengine
    # joins non-absolute ann_file to data_root)
    if prompt_mode == "old_only":
        dl_src = os.path.join(FIXED_DIR, "val_old_fixed.json")
    else:
        dl_src = os.path.join(FIXED_DIR, "val_all_fixed.json")

    dataloader_ann = os.path.abspath(dl_src)
    if max_images:
        dataloader_ann = os.path.abspath(_subset_ann(
            dl_src, os.path.join(out_dir, f"_smoke_dl_{prompt_mode}.json"),
            max_images, guard=guard))

    cfg, proto, idxs, names, class_texts = build_eval_cfg(
        protocol_path, prompt_mode, dataloader_ann, checkpoint, out_dir, out_dir,
        num_workers=num_workers)

    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.test()
    eval_dt = time.time() - t0
    dt_json = os.path.join(out_dir, "dets.bbox.json")

    n2i = proto._load_name2cocoid()  # noqa: SLF001
    old_idx = list(range(0, proto.stage_sizes[0]))
    new_idx = [i for i in proto.cumulative_indices(proto.num_stages - 1)
               if i not in set(old_idx)]
    old_cocoids = [int(n2i[proto.class_order[i]]) for i in old_idx]
    new_cocoids = [int(n2i[proto.class_order[i]]) for i in new_idx]
    cocoid2contig = {int(n2i[proto.class_order[i]]): i
                     for i in range(proto.num_classes)}

    results = {
        "prompt_mode": prompt_mode,
        "checkpoint": os.path.abspath(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "class_text_path": class_texts,
        "prompt_names": list(names),
        "prompt_order_contiguous_ids": [int(i) for i in idxs],
        "eval_seconds": eval_dt,
        "dataloader_ann": dataloader_ann,
        "smoke_max_images": max_images,
        "evaluator": {"type": "CocoMetric", "metric": "bbox",
                      "proposal_nums": [100, 1, 10], "classwise": True},
        "sets": {},
    }

    def _eval_against(gt_json, which, sel_cocoids):
        # pycocotools loadRes requires detection image-ids to be a SUBSET of the
        # GT image-ids; the cumulative dets span val_all, so filter to this GT set.
        gt_img_ids = set(int(im["id"]) for im in json.load(open(gt_json))["images"])
        try:
            all_dets = json.load(open(dt_json))
        except Exception:
            all_dets = []
        fdets = [d for d in all_dets if int(d["image_id"]) in gt_img_ids]
        fpath = os.path.join(out_dir, f"dets_{which}.bbox.json")
        with open(fpath, "w") as _f:
            json.dump(fdets, _f)
        per_cat = M.coco_per_category_ap(gt_json, fpath)
        if which == "all":
            oc, nc = old_cocoids, new_cocoids
        elif which == "old":
            oc, nc = old_cocoids, []
        else:
            oc, nc = [], new_cocoids
        summ = M.summarize_stage(per_cat, oc, nc, contiguous_of_cocoid=cocoid2contig)
        # restrict AP_old S/M/L to the old set explicitly
        old_present = [c for c in old_cocoids if c in per_cat]
        summ["AP_old_small"] = M._mean([per_cat[c]["AP_s"] for c in old_present])
        summ["AP_old_medium"] = M._mean([per_cat[c]["AP_m"] for c in old_present])
        summ["AP_old_large"] = M._mean([per_cat[c]["AP_l"] for c in old_present])
        summ["gt_json"] = gt_json
        return summ

    if prompt_mode == "old_only":
        # non-smoke: dataloader_ann == full val_old_fixed; smoke: the subset.
        results["sets"]["old"] = _eval_against(dataloader_ann, "old", old_cocoids)
    else:
        all_gt = dataloader_ann if max_images else os.path.join(FIXED_DIR, "val_all_fixed.json")
        results["sets"]["all"] = _eval_against(all_gt, "all", old_cocoids + new_cocoids)
        # old/new sub-evals reuse the SAME dets (filtered to each GT image set)
        results["sets"]["old"] = _eval_against(
            os.path.join(FIXED_DIR, "val_old_fixed.json"), "old", old_cocoids)
        results["sets"]["new"] = _eval_against(
            os.path.join(FIXED_DIR, "val_new_fixed.json"), "new", new_cocoids)

    out_json = os.path.join(out_dir, f"fixed_metrics_{prompt_mode}.json")
    if guard is not None:
        guard(out_json)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    # concise print
    for which, s in results["sets"].items():
        print(f"[evaluate_fixed] {prompt_mode}/{which}: "
              f"AP_all={s.get('AP_all', float('nan')):.4f} "
              f"AP_old={s.get('AP_old', float('nan')):.4f} "
              f"AP_new={s.get('AP_new', float('nan')):.4f}")
    print(f"[evaluate_fixed] wrote {out_json}")
    return results


def _main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--prompt-mode", choices=["old_only", "cumulative"], required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-images", type=int, default=None, help="smoke subset")
    ap.add_argument("--num-workers", type=int, default=2)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    evaluate(args.protocol, args.checkpoint, args.prompt_mode, args.out_dir,
             max_images=args.max_images, guard=guard, num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
