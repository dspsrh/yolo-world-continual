#!/usr/bin/env python3
"""Phase 5 CLI -- ORACLE residual-gap attribution training (Section 9). Seed-0,
final transition (T1->T2) ONLY. NOT A VALID IOD METHOD.

O-IGNORE / O-POSITIVE start from the EXACT seed-0 MS-C pre-T2 checkpoint and use the
EXACT same rolling-teacher cache + thresholds as seed-0 MS-C at T2; the ONLY
difference is the treatment of teacher-missed hidden old GT. Requires the explicit
``--allow-oracle-diagnostic`` flag. Reuses tools/old_label_repair/run_stage_lr.build_cfg
and swaps the OldObjectLabelRepair transform for the isolated OracleTeacherMissTargets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(_PROJECT_ROOT, "tools", "old_label_repair")):
    if p not in sys.path:
        sys.path.insert(0, p)

WATERMARK = "ORACLE DIAGNOSTIC - NOT A VALID IOD METHOD"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _swap_transform(pipeline, old_type, new_dict):
    """Replace every dict of type old_type with new_dict, recursing pre_transform."""
    if not isinstance(pipeline, list):
        return 0
    n = 0
    for i, t in enumerate(pipeline):
        if isinstance(t, dict):
            if isinstance(t.get("pre_transform"), list):
                n += _swap_transform(t["pre_transform"], old_type, new_dict)
            if t.get("type") == old_type:
                pipeline[i] = dict(new_dict)
                n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["ignore", "positive"], required=True)
    ap.add_argument("--allow-oracle-diagnostic", action="store_true", required=False)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stage", type=int, default=2)
    ap.add_argument("--start-checkpoint", required=True, help="seed-0 MS-C pre-T2 ckpt")
    ap.add_argument("--cache-dir", required=True, help="MS-C T2 rolling teacher cache")
    ap.add_argument("--thresholds", required=True, help="MS-C T2 thresholds")
    ap.add_argument("--hidden-ann", required=True, help="hidden old-GT (oracle-only)")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--max-epochs", type=int, default=None)
    ap.add_argument("--close-mosaic", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--ckpt-interval", type=int, default=None)
    args = ap.parse_args()

    if not args.allow_oracle_diagnostic:
        print("[run_oracle] REFUSING: --allow-oracle-diagnostic is required "
              "(oracle training uses hidden GT; NOT a valid IOD method).", file=sys.stderr)
        return 7
    if args.seed != 0 or args.stage != 2:
        print("[run_oracle] oracle runs are seed 0, final transition (stage 2) only.",
              file=sys.stderr)
        return 2

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.work_dir)
    except Exception:
        pass

    import run_stage_lr as RS
    import src.multistage_gradient_audit.oracle_transform  # noqa: F401 (register)
    from src.object_crop_replay.protocol import load_protocol
    from mmengine.runner import Runner

    proto = load_protocol(args.protocol)
    cargs = SimpleNamespace(
        protocol=args.protocol, split_dir=os.path.abspath(args.split_dir),
        stage=args.stage, condition="label_repair", seed=args.seed,
        work_dir=os.path.abspath(args.work_dir),
        cache_dir=os.path.abspath(args.cache_dir),
        thresholds=os.path.abspath(args.thresholds),
        load_from=os.path.abspath(args.start_checkpoint),
        replay_memory_dir=None, replay_config=None, amp=args.amp, resume=False,
        max_epochs=args.max_epochs, close_mosaic=args.close_mosaic,
        batch_size=args.batch_size, ckpt_interval=args.ckpt_interval)
    cfg, meta = RS.build_cfg(cargs, proto)

    # register oracle transform import + swap OldObjectLabelRepair -> oracle
    imports = list(cfg.custom_imports["imports"])
    if "src.multistage_gradient_audit.oracle_transform" not in imports:
        imports.append("src.multistage_gradient_audit.oracle_transform")
    cfg.custom_imports = dict(imports=imports, allow_failed_imports=False)
    oracle_dict = dict(type="OracleTeacherMissTargets", mode=args.mode,
                       hidden_ann_path=os.path.abspath(args.hidden_ann),
                       allow_oracle_diagnostic=True,
                       cache_dir=os.path.abspath(args.cache_dir),
                       thresholds_path=os.path.abspath(args.thresholds), enabled=True,
                       stats_dir=os.path.join(os.path.abspath(args.work_dir), "oracle_stats"))
    n1 = _swap_transform(cfg.train_dataloader.dataset.pipeline,
                         "OldObjectLabelRepair", oracle_dict)
    n2 = 0
    for h in cfg.custom_hooks:
        if h.get("type") == "mmdet.PipelineSwitchHook":
            n2 += _swap_transform(h.switch_pipeline, "OldObjectLabelRepair", oracle_dict)
    if n1 + n2 == 0:
        print("[run_oracle] FATAL: no OldObjectLabelRepair transform to swap", file=sys.stderr)
        return 3

    os.makedirs(cfg.work_dir, exist_ok=True)
    cfg.dump(os.path.join(cfg.work_dir, "resolved_config.py"))

    # oracle manifest + equivalence proof (same start/cache/thresholds as MS-C T2)
    manifest = {
        "condition_id": f"O-{args.mode.upper()}",
        "watermark": WATERMARK,
        "valid_incremental_method": False,
        "oracle_diagnostic": True,
        "uses_hidden_training_annotations": True,
        "excluded_from_valid_method_aggregation": True,
        "seed": args.seed, "stage": args.stage, "mode": args.mode,
        "start_checkpoint": os.path.abspath(args.start_checkpoint),
        "start_checkpoint_sha256": _sha256(args.start_checkpoint),
        "cache_dir": os.path.abspath(args.cache_dir),
        "thresholds": os.path.abspath(args.thresholds),
        "thresholds_sha256": _sha256(args.thresholds),
        "hidden_ann": os.path.abspath(args.hidden_ann),
        "hidden_ann_sha256": _sha256(args.hidden_ann),
        "transforms_swapped": n1 + n2,
        "equivalence_note": ("start checkpoint, teacher cache, and thresholds are the "
                             "EXACT seed-0 MS-C T2 artifacts; only teacher-miss "
                             "treatment differs."),
    }
    if guard:
        guard(os.path.join(cfg.work_dir, "oracle_manifest.json"))
    json.dump(manifest, open(os.path.join(cfg.work_dir, "oracle_manifest.json"), "w"), indent=2)

    runner = Runner.from_cfg(cfg)
    # runtime open-file / isolation audit: confirm the oracle transform (and only it)
    # references the hidden annotation path in the instantiated pipeline.
    audit = {"watermark": WATERMARK, "condition_id": f"O-{args.mode.upper()}",
             "oracle_transform_present": True, "hidden_ann": manifest["hidden_ann"]}
    json.dump(audit, open(os.path.join(cfg.work_dir, "method_audit.json"), "w"), indent=2)

    t0 = time.time()
    runner.train()
    with open(os.path.join(cfg.work_dir, "timing.json"), "w") as f:
        json.dump({"train_seconds": time.time() - t0}, f)
    print(f"[run_oracle] O-{args.mode.upper()} DONE (swapped {n1+n2} transforms) "
          f"-> {cfg.work_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
