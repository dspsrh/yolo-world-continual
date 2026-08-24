#!/usr/bin/env python3
"""Phase 2 CLI -- stage-0 checkpoint reuse proof (Section 6).

Reuse of a prior stage-0 checkpoint is allowed ONLY if the ordered first-40 class
vocabulary, category mapping, stage-0 training image IDs, filtered annotations,
init exposure, architecture, optimizer/schedule, and text order ALL match. This
tool machine-checks the two decidable-from-data items:
  * T0 class order / COCO id mapping  (loco_coco_40_40 vs loco_coco_40_20_20);
  * stage-0 TRAIN image-id set        (same two protocols).

If the class order matches but the image set differs, reuse is FORBIDDEN and fresh
seed-specific stage-0 training is required. Emits initialization_reuse_audit.json.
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


def _img_ids(path):
    with open(path) as f:
        d = json.load(f)
    return set(int(im["id"]) for im in d["images"])


def _t0_names(proto_path):
    from src.object_crop_replay.protocol import load_protocol
    proto = load_protocol(proto_path)
    return proto.names(proto.new_class_indices(0)), proto


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--new-protocol", required=True)
    ap.add_argument("--new-split-dir", required=True)
    ap.add_argument("--prior-protocol",
                    default=os.path.join(_PROJECT_ROOT, "configs/continual/protocols/loco_coco_40_40.yaml"))
    ap.add_argument("--prior-split-dir",
                    default=os.path.join(_PROJECT_ROOT, "data/continual_protocols/loco_coco_40_40"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    new_names, new_proto = _t0_names(args.new_protocol)
    prior_names, prior_proto = _t0_names(args.prior_protocol)
    class_order_match = list(new_names) == list(prior_names)

    new_s0 = os.path.join(os.path.abspath(args.new_split_dir), "instances_train_stage0.json")
    prior_s0 = os.path.join(os.path.abspath(args.prior_split_dir), "instances_train_stage0.json")
    new_ids = _img_ids(new_s0)
    prior_ids = _img_ids(prior_s0)
    inter = len(new_ids & prior_ids)
    same_image_set = (new_ids == prior_ids)

    reuse_allowed = bool(class_order_match and same_image_set)
    audit = {
        "decision": "REUSE_ALLOWED" if reuse_allowed else "FRESH_STAGE0_REQUIRED",
        "reuse_allowed": reuse_allowed,
        "t0_class_order_match": class_order_match,
        "new_t0_names": list(new_names),
        "prior_t0_names": list(prior_names),
        "new_stage0_train_images": len(new_ids),
        "prior_stage0_train_images": len(prior_ids),
        "stage0_image_intersection": inter,
        "stage0_image_symmetric_difference": len(new_ids ^ prior_ids),
        "stage0_image_set_identical": same_image_set,
        "reason": (
            "T0 class NAMES/ORDER are identical, but the 3-group split changes the "
            "seeded random.choice draw sequence, so the stage-0 TRAIN image set "
            "differs. Section 6 forbids mixing a stage-0 checkpoint whose image set "
            "differs. => train fresh seed-specific stage-0 for seeds 0,1,2."
        ) if (class_order_match and not same_image_set) else (
            "Class order and image set both match; reuse permissible (unverified "
            "items: init/optimizer/schedule/text order must still match)."
            if reuse_allowed else
            "Class order mismatch; different protocol; reuse forbidden."),
        "new_protocol": os.path.abspath(args.new_protocol),
        "prior_protocol": os.path.abspath(args.prior_protocol),
        "unverified_reuse_criteria": [
            "initialization checkpoint + exposure", "architecture + trainable/frozen",
            "optimizer/scheduler/epochs/steps/batch/img/aug/precision/seed",
            "text prompt order + tokenizer/text-embedding behavior",
        ],
    }
    out = os.path.abspath(args.out)
    if guard:
        guard(out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(audit, f, indent=2)
    print(f"[init_reuse] decision={audit['decision']} "
          f"class_order_match={class_order_match} same_image_set={same_image_set} "
          f"new_s0_imgs={len(new_ids)} prior_s0_imgs={len(prior_ids)} inter={inter}")
    print(f"[init_reuse] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
