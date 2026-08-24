#!/usr/bin/env python3
"""Section 12 -- run non-interventional gradient diagnostics for a checkpoint.

Builds fixed size-stratified probe batches (new_gt + pseudo_old + ignore) from the
frozen teacher cache/thresholds, then measures per-source, per-parameter-group
gradient direction/magnitude/conflict via torch.autograd.grad (NO optimizer step).
Verifies the source decomposition reconstructs the head's total loss.

    python tools/old_label_repair/run_gradient_diagnostics.py \
        --protocol ... --checkpoint <C or D epoch_20.pth> \
        --image-ann data/.../instances_train_stage1.json \
        --cache-dir <seed teacher cache> --thresholds <seed thresholds.json> \
        --out-dir <run>/gradient_diagnostics [--epoch-tag 19] [--max-probe-batches 8]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")


def build_model(protocol_path, checkpoint, num_classes=80):
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmyolo.registry import MODELS
    from mmengine.runner import load_checkpoint
    # register all components (config custom_imports are not auto-run by MODELS.build)
    import yolo_world  # noqa: F401
    import adapters    # noqa: F401
    import src.old_label_repair.label_repair_head  # noqa: F401  (register)
    init_default_scope("mmyolo")

    cfg = Config.fromfile(BASE_CONFIG)
    cfg.model.num_train_classes = num_classes
    cfg.model.num_test_classes = num_classes
    cfg.model.bbox_head.type = "YOLOWorldHeadLabelRepair"
    cfg.model.bbox_head.confidence_weighted_loss = False
    cfg.model.bbox_head.online_teacher = False
    cfg.model.bbox_head.head_module.num_classes = num_classes
    cfg.model.train_cfg.assigner.num_classes = num_classes
    model = MODELS.build(cfg.model)
    load_checkpoint(model, os.path.abspath(checkpoint), map_location="cpu", strict=False)
    model = model.to("cuda:0")
    return model


def pick_probe_image_ids(cache_dir, n_batches, batch_size):
    """Deterministically pick images that have teacher candidates (so pseudo/ignore
    are present), stratified is approximated by cache order."""
    from src.old_label_repair.teacher import TeacherCache
    tc = TeacherCache(cache_dir)
    ids = sorted(tc.by_image.keys())
    need = n_batches * batch_size
    return ids[:need]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--image-ann", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epoch-tag", default="final")
    ap.add_argument("--img-prefix", default="train2017/")
    ap.add_argument("--max-probe-batches", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=2)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    from src.old_label_repair import gradient_diagnostics as G

    out_dir = os.path.abspath(args.out_dir)
    if guard:
        guard(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    model = build_model(args.protocol, args.checkpoint)
    pgroups = G.build_param_groups(model)
    with open(os.path.join(out_dir, "param_groups.json"), "w") as f:
        json.dump({"counts": pgroups["counts"],
                   "names": {k: v[:50] for k, v in pgroups["names"].items()}}, f, indent=2)

    ids = pick_probe_image_ids(args.cache_dir, args.max_probe_batches, args.batch_size)
    batches = [ids[i:i + args.batch_size]
               for i in range(0, len(ids), args.batch_size) if ids[i:i + args.batch_size]]

    all_records = []
    summaries = []
    for bi, batch_ids in enumerate(batches):
        pb = G.build_probe_batch(args.protocol, args.image_ann, batch_ids,
                                 args.cache_dir, args.thresholds,
                                 img_prefix=args.img_prefix)
        pb = G.to_cuda(pb)
        res = G.probe_gradients(model, pb, pgroups)
        for r in res["records"]:
            r["probe_batch"] = bi
            r["epoch_tag"] = args.epoch_tag
            all_records.append(r)
        summaries.append({"probe_batch": bi, "image_ids": batch_ids,
                          "components": res["components"],
                          "reconstruction_abs_err": res["reconstruction_abs_err"],
                          "counts": res["counts"], "manifest": pb["manifest"]})

    with open(os.path.join(out_dir, "gradient_diagnostics.json"), "w") as f:
        json.dump({"epoch_tag": args.epoch_tag, "summaries": summaries}, f, indent=2)
    # CSV
    cols = ["epoch_tag", "probe_batch", "group", "source_a", "source_b",
            "status", "cosine", "dot", "norm_a", "norm_b", "norm_ratio",
            "conflict", "param_count"]
    with open(os.path.join(out_dir, "gradient_diagnostics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in all_records:
            w.writerow(r)

    max_err = max((s["reconstruction_abs_err"] or 0.0) for s in summaries) if summaries else 0.0
    n_conflict = sum(1 for r in all_records if r.get("conflict"))
    print(f"[grad-diag] {args.epoch_tag}: probes={len(batches)} records={len(all_records)} "
          f"max_reconstruction_abs_err={max_err:.3e} conflicts={n_conflict}")
    ok = max_err < 1e-2
    print(f"[grad-diag] reconstruction_ok(<1e-2)={ok}")
    return 0 if ok else 6


if __name__ == "__main__":
    raise SystemExit(main())
