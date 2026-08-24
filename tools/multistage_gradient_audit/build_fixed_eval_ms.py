#!/usr/bin/env python3
"""CLI: build + verify the immutable 3-stage fixed evaluation sets (Section 8).

    python tools/multistage_gradient_audit/build_fixed_eval_ms.py \
        --protocol configs/continual/protocols/loco_coco_40_20_20.yaml \
        --out data/continual_protocols/loco_coco_40_20_20/fixed_evaluation \
        [--verify-determinism-dir <tmp>]
"""
from __future__ import annotations

import argparse
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-determinism-dir", default=None)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    from src.multistage_gradient_audit.fixed_eval_ms import (
        build_fixed_eval_sets_ms, verify_determinism_ms)

    man = build_fixed_eval_sets_ms(args.protocol, args.out, seed=args.seed,
                                   write=True, guard=guard)
    print(f"[fixed_eval_ms] wrote {len(man['files'])} sets to {args.out}")
    for fname, meta in man["files"].items():
        print(f"  {fname}: role={meta['role']} imgs={meta['num_images']} "
              f"anns={meta['num_annotations']} sha256={meta['sha256'][:12]}")
    print(f"[fixed_eval_ms] image_set_checks: {man['image_set_checks']}")

    if args.verify_determinism_dir:
        ok, diffs = verify_determinism_ms(args.protocol, args.verify_determinism_dir,
                                          man, guard=guard)
        if ok:
            print("[fixed_eval_ms] DETERMINISM OK (regenerated content identical)")
        else:
            print("[fixed_eval_ms] DETERMINISM FAILED:", file=sys.stderr)
            for d in diffs:
                print("  " + d, file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
