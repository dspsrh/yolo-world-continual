#!/usr/bin/env python3
"""Phase (MS-J) CLI -- matched joint 80-class upper bound for 40+20+20 (Section 6).

Thin wrapper over the validated tools/old_label_repair/run_joint.py: reuses its
matched-step-budget (now summing the THREE stage budgets from the 40+20+20 manifest)
and 80-class joint training on the permitted full source COCO train set, with the
same init/optimizer/precision policy as the sequential conditions. Adds
max_keep_ckpts=1 (disk-conscious) and defaults the train ann to the project COCO.

MS-J is a declared NON-INCREMENTAL upper bound (valid_incremental_method: false),
NOT an oracle: it uses complete joint annotations, never hidden-in-incremental GT.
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
          os.path.join(_PROJECT_ROOT, "tools", "old_label_repair")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--train-ann", default=None,
                    help="full 80-class source train ann (default: project COCO train)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs-per-stage", type=int, default=20)
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.work_dir)
    except Exception:
        pass

    import run_joint as RJ
    from mmengine.runner import Runner

    train_ann = args.train_ann or os.path.join(
        _PROJECT_ROOT, "data", "coco", "annotations", "instances_train2017.json")
    if args.max_iters is not None:
        max_iters, per_stage = int(args.max_iters), {"override": args.max_iters}
    else:
        max_iters, per_stage = RJ.matched_step_budget(
            os.path.abspath(args.split_dir), args.batch_size, args.epochs_per_stage)

    from types import SimpleNamespace
    rj_args = SimpleNamespace(split_dir=os.path.abspath(args.split_dir),
                              train_ann=train_ann, seed=args.seed,
                              work_dir=os.path.abspath(args.work_dir),
                              batch_size=args.batch_size,
                              epochs_per_stage=args.epochs_per_stage,
                              max_iters=max_iters, amp=args.amp)
    cfg = RJ.build_cfg(rj_args, max_iters, int(max_iters * 0.5))
    # disk-conscious: keep only the final joint checkpoint
    cfg.default_hooks.checkpoint["max_keep_ckpts"] = 1
    os.makedirs(cfg.work_dir, exist_ok=True)
    cfg.dump(os.path.join(cfg.work_dir, "resolved_config.py"))
    with open(os.path.join(cfg.work_dir, "step_budget.json"), "w") as f:
        json.dump({"condition": "MS-J", "max_iters": max_iters, "per_stage": per_stage,
                   "batch_size": args.batch_size, "matched_unit": "optimizer_steps",
                   "valid_incremental_method": False, "oracle_diagnostic": False,
                   "exposure_setting": "coco_pretrained_continual_adaptation",
                   "is_leakage_free_oracle": False}, f, indent=2)
    runner = Runner.from_cfg(cfg)
    t0 = time.time()
    runner.train()
    with open(os.path.join(cfg.work_dir, "timing.json"), "w") as f:
        json.dump({"train_seconds": time.time() - t0, "max_iters": max_iters}, f)
    print(f"[run_joint_ms] MS-J DONE seed{args.seed} iters={max_iters} -> {cfg.work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
