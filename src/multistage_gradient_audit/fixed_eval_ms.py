"""Phase 4 -- immutable, deterministic 3-stage fixed evaluation sets (Section 8).

Builds one fixed image/annotation base per class subset for the LoCo COCO
40->60->80 protocol, so every checkpoint (after T0, T1, T2) is evaluated on the
SAME images for a given class subset. Reuses the validated helpers in
`src.old_label_repair.fixed_eval` (build_coco_subset, canonical_json_bytes,
category blocks, counts) so the 40+40 code path is untouched.

Outputs (under data/continual_protocols/loco_coco_40_20_20/fixed_evaluation/):
    val_task0_fixed.json          T0 classes only (age-2 at final)
    val_task1_fixed.json          T1 classes only (age-1 at final)
    val_task2_fixed.json          T2 classes only (age-0 at final)
    val_seen_after_t0_fixed.json  cumulative 40 (== T0)
    val_seen_after_t1_fixed.json  cumulative 60 (T0+T1)  <- old set for T2 calibration
    val_all80_fixed.json          all 80
    fixed_evaluation_manifest.json

Pure stdlib + the project Protocol; reads ONLY the source val annotations + the
protocol class split. No training / hidden-complete annotations are read.
"""
from __future__ import annotations

import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.protocol import load_protocol  # noqa: E402
from src.old_label_repair.fixed_eval import (  # noqa: E402
    build_coco_subset, canonical_json_bytes, _categories_block,
    _class_and_size_counts, _sha256_bytes, _sha256_file, SCHEMA_VERSION,
)


def _subset_specs(proto):
    """Return {filename: (contiguous_indices, semantic_role)} for all 6 sets."""
    ns = proto.num_stages
    specs = {}
    # per-task-group (new classes of each stage), for old-only / vocabulary
    # competition analysis and age-resolved retention.
    for s in range(ns):
        specs[f"val_task{s}_fixed.json"] = (proto.new_class_indices(s), f"task{s}")
    # cumulative "seen after stage s" for s < final: the old set at transition s+1
    for s in range(ns - 1):
        specs[f"val_seen_after_t{s}_fixed.json"] = (
            proto.cumulative_indices(s), f"seen_after_t{s}")
    # all classes (final cumulative)
    specs[f"val_all{proto.num_classes}_fixed.json"] = (
        proto.cumulative_indices(ns - 1), "all")
    return specs


def build_fixed_eval_sets_ms(protocol_path: str, out_dir: str,
                             *, seed: int = 0, write: bool = True,
                             guard=None) -> dict:
    proto = load_protocol(protocol_path)
    src_val_path = os.path.join(proto.data_root, proto.val_ann)
    with open(src_val_path) as f:
        source_val = json.load(f)
    n2i = proto._load_name2cocoid()  # noqa: SLF001

    specs = _subset_specs(proto)
    files_meta = {}
    payloads = {}
    image_ids = {}
    for fname, (idxs, role) in specs.items():
        cocoids = [int(n2i[proto.class_order[i]]) for i in idxs]
        cats = _categories_block(proto, idxs)
        coco = build_coco_subset(source_val, cocoids, cats)
        dropped = coco.pop("_dropped_degenerate", 0)
        per_class, sizes, per_class_size = _class_and_size_counts(coco, cocoids)
        payload = canonical_json_bytes(coco)
        payloads[fname] = payload
        image_ids[fname] = set(int(im["id"]) for im in coco["images"])
        files_meta[fname] = {
            "role": role,
            "num_images": len(coco["images"]),
            "num_annotations": len(coco["annotations"]),
            "category_coco_ids": cocoids,
            "category_contiguous_ids": [int(i) for i in idxs],
            "category_names": [proto.class_order[i] for i in idxs],
            "class_ages_at_final": [proto.num_stages - 1 - proto.stage_of_class(i)
                                    for i in idxs],
            "instances_per_class": {str(k): v for k, v in per_class.items()},
            "size_counts": sizes,
            "instances_per_class_size": {str(k): v for k, v in per_class_size.items()},
            "dropped_degenerate_boxes": int(dropped),
            "sha256": _sha256_bytes(payload),
            "num_bytes": len(payload),
        }

    # image-set relationships (semantic checks)
    all_key = f"val_all{proto.num_classes}_fixed.json"
    checks = {}
    for fname in specs:
        if fname == all_key:
            continue
        checks[f"{fname}_subset_of_all"] = image_ids[fname].issubset(image_ids[all_key])

    # prompt vocabularies for each checkpoint/eval mode
    prompt_modes = {}
    for s in range(proto.num_stages):
        prompt_modes[f"cumulative_after_stage{s}"] = {
            "class_text_path": f"coco_class_texts_stage{s}.json",
            "num_classes": proto.cumulative_count(s),
            "note": f"prompt with all {proto.cumulative_count(s)} classes seen through stage {s}",
        }
        prompt_modes[f"task{s}_only"] = {
            "class_text_path": f"coco_class_texts_task{s}.json (built on demand)",
            "num_classes": proto.stage_sizes[s],
            "note": f"prompt with only the {proto.stage_sizes[s]} task-{s} classes",
        }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_name": proto.name,
        "protocol_path": os.path.abspath(protocol_path),
        "protocol_config_sha256": _sha256_file(protocol_path),
        "source_val_ann": src_val_path,
        "source_val_sha256": _sha256_file(src_val_path),
        "num_stages": proto.num_stages,
        "seed": seed,
        "files": files_meta,
        "image_set_checks": checks,
        "prompt_modes": prompt_modes,
        "class_age_definition": "age(c,t)=t-stage_learned(c); final T2: T0=2,T1=1,T2=0",
        "leakage_statement": (
            "Set construction reads ONLY the source validation annotations and the "
            "fixed protocol class split. No training/hidden-complete annotations "
            "influenced selection. Original COCO category ids preserved; internal "
            "ids are protocol contiguous ids."),
    }

    if write:
        if guard is not None:
            guard(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        for fname, payload in payloads.items():
            path = os.path.join(out_dir, fname)
            if guard is not None:
                guard(path)
            with open(path, "wb") as f:
                f.write(payload)
        man_path = os.path.join(out_dir, "fixed_evaluation_manifest.json")
        if guard is not None:
            guard(man_path)
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=2)
        manifest["_written_to"] = os.path.abspath(out_dir)
    return manifest


def verify_determinism_ms(protocol_path, tmp_dir, reference, *, guard=None):
    regen = build_fixed_eval_sets_ms(protocol_path, tmp_dir, write=True, guard=guard)
    diffs = []
    for fname, meta in reference["files"].items():
        rmeta = regen["files"].get(fname, {})
        if meta["sha256"] != rmeta.get("sha256"):
            diffs.append(f"sha256 mismatch: {fname}")
        if meta["num_annotations"] != rmeta.get("num_annotations"):
            diffs.append(f"num_annotations mismatch: {fname}")
    return (len(diffs) == 0, diffs)
