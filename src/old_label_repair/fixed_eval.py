"""Phase 1 -- immutable, deterministic publication-controlled evaluation sets.

The completed OCR run evaluated the stage-0 checkpoint on the base-40 validation
images (`instances_val_stage0.json`) but the stage-1 finals on the cumulative-80
validation images (`instances_val_stage1.json`). The OLD-class image set therefore
differed between the stage-0 and final measurements, so `F_fixed` was not measured
on an identical old set. This module freezes a single fixed old/new/all evaluation
set, built ONLY from the source validation annotations and the fixed protocol
class split -- no training data and no hidden training annotation are read.

Outputs (under data/continual_protocols/loco_coco_40_40/fixed_evaluation/):
    val_old_fixed.json        fixed val images+anns for the 40 old classes
    val_new_fixed.json        fixed val images+anns for the 40 new classes
    val_all_fixed.json        fixed cumulative val images+anns for all 80 classes
    fixed_evaluation_manifest.json

Determinism: images and annotations are sorted by id; category order follows the
protocol contiguous id; the JSON payload is emitted with a canonical serializer.
Re-running yields byte-identical files (validated by regenerating into a second
project-local temp dir and comparing content + sha256).

This module is pure stdlib + the project `Protocol`; it imports no torch/mmyolo.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from typing import Optional

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.protocol import Protocol, load_protocol  # noqa: E402

# COCO area thresholds (identical to COCOeval areaRng and replay_memory).
COCO_SMALL_MAX = 32 * 32
COCO_MEDIUM_MAX = 96 * 96
SCHEMA_VERSION = 1


def size_category(area: float) -> str:
    if area < COCO_SMALL_MAX:
        return "small"
    if area < COCO_MEDIUM_MAX:
        return "medium"
    return "large"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json_bytes(obj) -> bytes:
    """Deterministic JSON serialization: sorted keys, compact, stable floats."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _ann_area(a: dict) -> float:
    area = a.get("area")
    if area is None:
        _, _, w, h = a["bbox"]
        area = float(w) * float(h)
    return float(area)


def build_coco_subset(source_val: dict, keep_cat_ids, categories_block) -> dict:
    """Assemble a COCO dict: images that contain >=1 kept-category valid box,
    keep only kept-category valid annotations, cumulative-ordered categories.

    Deterministic: images/annotations sorted by id.
    """
    keep = set(int(c) for c in keep_cat_ids)
    imgs_by_id = {im["id"]: im for im in source_val["images"]}
    img_has = set()
    anns_by_img: dict = {}
    dropped_degenerate = 0
    for a in source_val["annotations"]:
        cid = int(a["category_id"])
        if cid not in keep:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            dropped_degenerate += 1
            continue
        img_has.add(a["image_id"])
        anns_by_img.setdefault(a["image_id"], []).append(a)

    images = [imgs_by_id[i] for i in sorted(img_has) if i in imgs_by_id]
    annotations = []
    for i in sorted(img_has):
        annotations.extend(sorted(anns_by_img.get(i, []), key=lambda a: a["id"]))
    annotations.sort(key=lambda a: a["id"])

    return {
        "info": source_val.get("info", {}),
        "licenses": source_val.get("licenses", []),
        "categories": categories_block,
        "images": images,
        "annotations": annotations,
        "_dropped_degenerate": dropped_degenerate,
    }


def _class_and_size_counts(coco: dict, cat_ids):
    per_class = {int(c): 0 for c in cat_ids}
    sizes = {"small": 0, "medium": 0, "large": 0}
    per_class_size = {int(c): {"small": 0, "medium": 0, "large": 0} for c in cat_ids}
    for a in coco["annotations"]:
        cid = int(a["category_id"])
        if cid in per_class:
            per_class[cid] += 1
        sc = size_category(_ann_area(a))
        sizes[sc] += 1
        if cid in per_class_size:
            per_class_size[cid][sc] += 1
    return per_class, sizes, per_class_size


def _categories_block(proto: Protocol, indices) -> list:
    """COCO category dicts (original id + name), ordered by contiguous id."""
    n2i = proto._load_name2cocoid()  # noqa: SLF001 - intentional reuse
    out = []
    for idx in indices:
        name = proto.class_order[idx]
        out.append({"id": int(n2i[name]), "name": name,
                    "supercategory": name, "contiguous_id": int(idx)})
    return out


def build_fixed_eval_sets(protocol_path: str, out_dir: str,
                          *, stage: int = 1, seed: int = 0,
                          write: bool = True,
                          guard=None) -> dict:
    """Build the three fixed eval JSONs + manifest.

    Args:
        protocol_path: protocol YAML.
        out_dir: output dir (must pass the path guard when writing).
        stage: final stage that defines the cumulative set (2-stage -> 1).
        seed: recorded for provenance (construction is deterministic, no RNG).
        write: if False, only compute in-memory (used for determinism re-check).
        guard: optional callable(path) enforcing the write boundary.
    Returns the manifest dict.
    """
    proto = load_protocol(protocol_path)
    src_val_path = os.path.join(proto.data_root, proto.val_ann)
    with open(src_val_path) as f:
        source_val = json.load(f)

    n2i = proto._load_name2cocoid()  # noqa: SLF001
    old_idx = proto.old_class_indices(stage) or proto.new_class_indices(0)
    # For a 2-stage protocol at stage 1: old = 0..39, new = 40..79.
    if not proto.old_class_indices(stage):
        # stage 0 has no "old"; define old as stage-0 classes explicitly.
        old_idx = list(range(0, proto.stage_sizes[0]))
    new_idx = [i for i in proto.cumulative_indices(stage) if i not in set(old_idx)]
    all_idx = proto.cumulative_indices(stage)

    old_cocoids = [int(n2i[proto.class_order[i]]) for i in old_idx]
    new_cocoids = [int(n2i[proto.class_order[i]]) for i in new_idx]
    all_cocoids = [int(n2i[proto.class_order[i]]) for i in all_idx]

    cats_old = _categories_block(proto, old_idx)
    cats_new = _categories_block(proto, new_idx)
    cats_all = _categories_block(proto, all_idx)

    val_old = build_coco_subset(source_val, old_cocoids, cats_old)
    val_new = build_coco_subset(source_val, new_cocoids, cats_new)
    val_all = build_coco_subset(source_val, all_cocoids, cats_all)

    subsets = {
        "val_old_fixed.json": (val_old, old_cocoids, old_idx),
        "val_new_fixed.json": (val_new, new_cocoids, new_idx),
        "val_all_fixed.json": (val_all, all_cocoids, all_idx),
    }

    files_meta = {}
    payloads = {}
    for fname, (coco, cat_ids, idxs) in subsets.items():
        dropped = coco.pop("_dropped_degenerate", 0)
        per_class, sizes, per_class_size = _class_and_size_counts(coco, cat_ids)
        payload = canonical_json_bytes(coco)
        payloads[fname] = payload
        files_meta[fname] = {
            "num_images": len(coco["images"]),
            "num_annotations": len(coco["annotations"]),
            "image_ids": [int(im["id"]) for im in coco["images"]],
            "category_coco_ids": [int(c) for c in cat_ids],
            "category_contiguous_ids": [int(i) for i in idxs],
            "category_names": [proto.class_order[i] for i in idxs],
            "instances_per_class": {str(k): v for k, v in per_class.items()},
            "size_counts": sizes,
            "instances_per_class_size": {str(k): v for k, v in per_class_size.items()},
            "dropped_degenerate_boxes": int(dropped),
            "sha256": _sha256_bytes(payload),
            "num_bytes": len(payload),
        }

    # overlap relationships among the three image sets
    ids_old = set(files_meta["val_old_fixed.json"]["image_ids"])
    ids_new = set(files_meta["val_new_fixed.json"]["image_ids"])
    ids_all = set(files_meta["val_all_fixed.json"]["image_ids"])
    overlaps = {
        "old_count": len(ids_old), "new_count": len(ids_new), "all_count": len(ids_all),
        "old_and_new": len(ids_old & ids_new),
        "old_subset_of_all": ids_old.issubset(ids_all),
        "new_subset_of_all": ids_new.issubset(ids_all),
        "all_equals_old_union_new": ids_all == (ids_old | ids_new),
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "protocol_name": proto.name,
        "protocol_path": os.path.abspath(protocol_path),
        "protocol_config_sha256": _sha256_file(protocol_path),
        "source_val_ann": src_val_path,
        "source_val_sha256": _sha256_file(src_val_path),
        "stage": stage,
        "seed": seed,
        "generation_command": "python -m src.old_label_repair.fixed_eval "
                              f"--protocol {os.path.abspath(protocol_path)} "
                              f"--out {os.path.abspath(out_dir)}",
        "class_lists": {
            "old": {"contiguous_ids": [int(i) for i in old_idx],
                    "coco_ids": old_cocoids,
                    "names": [proto.class_order[i] for i in old_idx]},
            "new": {"contiguous_ids": [int(i) for i in new_idx],
                    "coco_ids": new_cocoids,
                    "names": [proto.class_order[i] for i in new_idx]},
            "all": {"contiguous_ids": [int(i) for i in all_idx],
                    "coco_ids": all_cocoids,
                    "names": [proto.class_order[i] for i in all_idx]},
        },
        "files": files_meta,
        "image_set_overlaps": overlaps,
        "prompt_modes": {
            "old_only": {"class_text_path": "coco_class_texts_stage0.json",
                "note": "prompt with the 40 old classes only; eval val_old_fixed.json"},
            "cumulative": {"class_text_path": "coco_class_texts_stage1.json",
                "note": "prompt with all 80 classes; eval old/new/all fixed sets"},
        },
        "leakage_statement": (
            "Set construction reads ONLY the source validation annotations "
            f"({src_val_path}) and the fixed protocol class split. No training "
            "images, no training annotations, and no hidden-complete annotations "
            "influenced image selection or filtering. Original COCO category ids "
            "are preserved; internal ids are the protocol contiguous ids."),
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


def verify_determinism(protocol_path: str, tmp_dir: str, reference: dict,
                       *, stage: int = 1, guard=None) -> tuple[bool, list]:
    """Regenerate into tmp_dir and compare semantic content + sha256 to reference."""
    regen = build_fixed_eval_sets(protocol_path, tmp_dir, stage=stage,
                                  write=True, guard=guard)
    diffs = []
    for fname, meta in reference["files"].items():
        rmeta = regen["files"].get(fname, {})
        if meta["sha256"] != rmeta.get("sha256"):
            diffs.append(f"sha256 mismatch: {fname}")
        if meta["image_ids"] != rmeta.get("image_ids"):
            diffs.append(f"image_ids mismatch: {fname}")
        if meta["num_annotations"] != rmeta.get("num_annotations"):
            diffs.append(f"num_annotations mismatch: {fname}")
    return (len(diffs) == 0, diffs)


def _main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify-determinism-dir", default=None,
                    help="regenerate here and compare (proves determinism)")
    args = ap.parse_args()

    # path guard (best-effort import; shell wrapper also enforces)
    guard = None
    try:
        sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"))
        from path_guard import assert_safe_write_path as guard  # type: ignore
    except Exception:
        pass

    man = build_fixed_eval_sets(args.protocol, args.out, stage=args.stage,
                                seed=args.seed, write=True, guard=guard)
    print(f"[fixed_eval] wrote {len(man['files'])} sets to {args.out}")
    for fname, meta in man["files"].items():
        print(f"  {fname}: imgs={meta['num_images']} anns={meta['num_annotations']} "
              f"sha256={meta['sha256'][:12]}")
    print(f"[fixed_eval] overlaps: {man['image_set_overlaps']}")

    if args.verify_determinism_dir:
        ok, diffs = verify_determinism(args.protocol, args.verify_determinism_dir,
                                       man, stage=args.stage, guard=guard)
        if ok:
            print("[fixed_eval] DETERMINISM OK (regenerated content identical)")
        else:
            print("[fixed_eval] DETERMINISM FAILED:", file=sys.stderr)
            for d in diffs:
                print("  " + d, file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
