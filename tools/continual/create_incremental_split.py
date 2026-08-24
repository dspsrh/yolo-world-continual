#!/usr/bin/env python3
"""Deterministic class-incremental stage generation (Section 9.1).

Reads the source COCO train/val annotations (READ-ONLY) and the protocol
YAML, and writes per-stage annotation JSONs + cumulative class-text JSONs
+ manifests under PROJECT_ROOT/data/continual_protocols/<name>/.

Policy (recovered from yolo_iod/YOLO-IOD/script/coco2017_split.py):
  * TRAIN stage t: images that contain >=1 NEW-stage object; keep ONLY
    new-stage-class annotations (old objects unlabelled -> no pseudo
    labels); categories = CUMULATIVE (so the contiguous label space is
    cumulative and old-class ids stay stable).
  * VAL stage t: images that contain >=1 CUMULATIVE-class object; keep
    cumulative-class annotations; categories = CUMULATIVE.

Never modifies the source annotations.  Deterministic: a fixed source +
protocol yields identical outputs (validated with --validate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict

# make src importable regardless of CWD
_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.protocol import load_protocol  # noqa: E402
from src.object_crop_replay.replay_memory import size_category  # noqa: E402

# path guard (best-effort import; enforced by shell wrappers too)
sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"))
try:
    from path_guard import assert_safe_write_path
except Exception:  # pragma: no cover
    def assert_safe_write_path(p):
        return p


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _bbox_xywh_to_xyxy(b):
    x, y, w, h = b
    return [x, y, x + w, y + h]


def _stats_for(annotations, cat_ids_order):
    """Per-class instance counts + size counts over an annotation list."""
    per_class = {c: 0 for c in cat_ids_order}
    sizes = {"small": 0, "medium": 0, "large": 0}
    for a in annotations:
        cid = a["category_id"]
        if cid in per_class:
            per_class[cid] += 1
        area = a.get("area")
        if area is None:
            _, _, w, h = a["bbox"]
            area = w * h
        sizes[size_category(area)] += 1
    return per_class, sizes


def build_stage(source, cats_cumulative, keep_ids, image_pred_ids, keep_ann_ids):
    """Assemble a COCO dict for one stage.

    keep_ids: category ids whose annotations are KEPT.
    image_pred_ids: an image is INCLUDED if it has an annotation in these ids.
    """
    keep_ids = set(keep_ids)
    image_pred_ids = set(image_pred_ids)

    imgs_by_id = {im["id"]: im for im in source["images"]}
    # which images qualify + collect kept annotations
    img_has_pred = set()
    kept_anns_by_img: dict[int, list] = {}
    dropped_degenerate = 0
    for a in source["annotations"]:
        cid = a["category_id"]
        x, y, w, h = a["bbox"]
        degenerate = (w <= 0 or h <= 0)
        # an image qualifies only via a VALID new/cumulative-class box
        if cid in image_pred_ids and not degenerate:
            img_has_pred.add(a["image_id"])
        if cid in keep_ids:
            if degenerate:
                dropped_degenerate += 1
                continue
            kept_anns_by_img.setdefault(a["image_id"], []).append(a)

    images = []
    annotations = []
    for img_id in img_has_pred:
        if img_id not in imgs_by_id:
            continue
        images.append(imgs_by_id[img_id])
        annotations.extend(kept_anns_by_img.get(img_id, []))

    # stable ordering for determinism
    images.sort(key=lambda im: im["id"])
    annotations.sort(key=lambda a: a["id"])

    return {
        "info": source.get("info", {}),
        "licenses": source.get("licenses", []),
        "categories": cats_cumulative,
        "images": images,
        "annotations": annotations,
        "_dropped_degenerate": dropped_degenerate,
    }


def assign_images_mutually_exclusive(source, cocoid_to_stage, split_seed):
    """LoCo-style: assign each image with objects to EXACTLY ONE stage
    (faithful reproduction of yolo_iod/script/loco_coco_split.py: seeded
    random.choice over the set of stages present, in source image order).
    Returns {image_id: stage} and cross/single-group stats.
    """
    image_groups = defaultdict(set)
    for a in source["annotations"]:
        cid = a["category_id"]
        x, y, w, h = a["bbox"]
        if cid in cocoid_to_stage and w > 0 and h > 0:
            image_groups[a["image_id"]].add(cocoid_to_stage[cid])
    random.seed(int(split_seed))
    assigned = {}
    n_single = defaultdict(int)
    n_cross = 0
    for im in source["images"]:                 # source json order (as in LoCo)
        groups = sorted(image_groups.get(im["id"], []))   # list(set{0,1}) == [0,1]
        if not groups:
            continue
        if len(groups) > 1:
            n_cross += 1
        else:
            n_single[groups[0]] += 1
        assigned[im["id"]] = int(random.choice(groups))   # consumes 1 draw / image
    return assigned, dict(n_single), n_cross


def build_train_mutually_exclusive(source, cats_cumulative, assigned, stage, keep_ids):
    """Train COCO for a stage under mutual-exclusion: images assigned to this
    stage; keep ONLY this stage's new-class annotations; cumulative categories."""
    keep_ids = set(keep_ids)
    imgs_by_id = {im["id"]: im for im in source["images"]}
    stage_img_ids = [iid for iid, g in assigned.items() if g == stage]
    anns_by_img = defaultdict(list)
    dropped_degenerate = 0
    for a in source["annotations"]:
        if assigned.get(a["image_id"]) != stage:
            continue
        if a["category_id"] not in keep_ids:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            dropped_degenerate += 1
            continue
        anns_by_img[a["image_id"]].append(a)
    images = [imgs_by_id[i] for i in stage_img_ids if i in imgs_by_id]
    annotations = []
    for i in stage_img_ids:
        annotations.extend(anns_by_img.get(i, []))
    images.sort(key=lambda im: im["id"])
    annotations.sort(key=lambda a: a["id"])
    return {"info": source.get("info", {}), "licenses": source.get("licenses", []),
            "categories": cats_cumulative, "images": images,
            "annotations": annotations, "_dropped_degenerate": dropped_degenerate}


def validate_stage(coco, cumulative_ids, new_ids, is_train, protocol, stage):
    problems = []
    img_ids = {im["id"] for im in coco["images"]}
    cat_ids = {c["id"] for c in coco["categories"]}
    for a in coco["annotations"]:
        if a["image_id"] not in img_ids:
            problems.append(f"annotation {a['id']} references missing image")
            break
    for a in coco["annotations"]:
        if a["category_id"] not in cat_ids:
            problems.append(f"annotation {a['id']} has category not in categories")
            break
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            problems.append(f"annotation {a['id']} has non-positive box area")
            break
    # no future-class targets
    allowed = set(new_ids) if is_train else set(cumulative_ids)
    for a in coco["annotations"]:
        if a["category_id"] not in allowed:
            problems.append(
                f"{'train' if is_train else 'val'} stage {stage} has "
                f"disallowed category {a['category_id']}")
            break
    return problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True, help="protocol YAML")
    ap.add_argument("--out", required=True, help="output dir (under PROJECT_ROOT)")
    ap.add_argument("--stage", type=int, default=None,
                    help="only generate this stage (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="recorded for provenance (no randomness here)")
    ap.add_argument("--dry-run", action="store_true", help="report plan, write nothing")
    ap.add_argument("--validate", action="store_true",
                    help="regenerate in memory and check determinism/validity vs existing outputs")
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    out_dir = os.path.abspath(args.out)
    assert_safe_write_path(out_dir)

    src_train_path = os.path.join(proto.data_root, proto.train_ann)
    src_val_path = os.path.join(proto.data_root, proto.val_ann)
    proto_sha = sha256_file(args.protocol)
    print(f"[split] protocol={proto.name} stages={proto.num_stages} "
          f"classes={proto.num_classes}")
    print(f"[split] source train={src_train_path}")
    print(f"[split] source val  ={src_val_path}")

    if not args.dry_run:
        os.makedirs(out_dir, exist_ok=True)

    # load sources once (large but read-only)
    with open(src_train_path) as f:
        src_train = json.load(f)
    with open(src_val_path) as f:
        src_val = json.load(f)

    name2cocoid = {c["name"]: c["id"] for c in src_val["categories"]}

    # LoCo-style mutually-exclusive image assignment (Section 9: recovered
    # from yolo_iod/script/loco_coco_split.py)
    train_policy = proto.cfg.get("train_policy", {})
    mutually_exclusive = bool(train_policy.get("mutually_exclusive_images", False))
    split_seed = int(proto.cfg.get("split_seed", args.seed))
    assigned = None
    assign_stats = {}
    if mutually_exclusive:
        cocoid_to_stage = {}
        for i in range(proto.num_classes):
            cocoid_to_stage[name2cocoid[proto.class_order[i]]] = proto.stage_of_class(i)
        assigned, n_single, n_cross = assign_images_mutually_exclusive(
            src_train, cocoid_to_stage, split_seed)
        assign_stats = {"mutually_exclusive": True, "split_seed": split_seed,
                        "single_group": n_single, "cross_group": n_cross,
                        "assigned_images": len(assigned)}
        print(f"[split] mutually-exclusive assignment (seed {split_seed}): "
              f"{len(assigned)} imgs, single={n_single}, cross={n_cross}")

    stages = [args.stage] if args.stage is not None else list(range(proto.num_stages))
    manifest = {
        "protocol_name": proto.name,
        "protocol_config_sha256": proto_sha,
        "source_train_ann": src_train_path,
        "source_val_ann": src_val_path,
        "source_train_sha256": sha256_file(src_train_path),
        "source_val_sha256": sha256_file(src_val_path),
        "generation_command": "python " + " ".join(sys.argv),
        "seed": args.seed,
        "mutually_exclusive_assignment": assign_stats,
        "stages": {},
    }

    for stage in stages:
        cum_idx = proto.cumulative_indices(stage)
        new_idx = proto.new_class_indices(stage)
        cats_cumulative = proto.cumulative_category_dicts(stage)
        cum_ids = [name2cocoid[proto.class_order[i]] for i in cum_idx]
        new_ids = [name2cocoid[proto.class_order[i]] for i in new_idx]

        # ---- TRAIN: new-class objects only ----
        if mutually_exclusive:
            train_coco = build_train_mutually_exclusive(
                src_train, cats_cumulative, assigned, stage, keep_ids=new_ids)
        else:
            train_coco = build_stage(
                src_train, cats_cumulative,
                keep_ids=new_ids, image_pred_ids=new_ids, keep_ann_ids=new_ids)
        # ---- VAL: cumulative objects, images with cumulative objects ---
        val_coco = build_stage(
            src_val, cats_cumulative,
            keep_ids=cum_ids, image_pred_ids=cum_ids, keep_ann_ids=cum_ids)

        train_dropped = train_coco.pop("_dropped_degenerate", 0)
        val_dropped = val_coco.pop("_dropped_degenerate", 0)

        # validity checks
        problems = []
        problems += validate_stage(train_coco, cum_ids, new_ids, True, proto, stage)
        problems += validate_stage(val_coco, cum_ids, cum_ids, False, proto, stage)
        if problems:
            print(f"[split] STAGE {stage} VALIDATION PROBLEMS:", file=sys.stderr)
            for p in problems:
                print("   " + p, file=sys.stderr)
            return 2

        tr_per_class, tr_sizes = _stats_for(train_coco["annotations"], new_ids)
        va_per_class, va_sizes = _stats_for(val_coco["annotations"], cum_ids)

        stage_info = {
            "stage": stage,
            "new_class_indices": new_idx,
            "new_class_names": proto.names(new_idx),
            "new_class_coco_ids": new_ids,
            "cumulative_indices": cum_idx,
            "cumulative_names": proto.names(cum_idx),
            "cumulative_coco_ids": cum_ids,
            "train_images": len(train_coco["images"]),
            "train_annotations": len(train_coco["annotations"]),
            "train_instances_per_class": {str(k): v for k, v in tr_per_class.items()},
            "train_size_counts": tr_sizes,
            "val_images": len(val_coco["images"]),
            "val_annotations": len(val_coco["annotations"]),
            "val_instances_per_class": {str(k): v for k, v in va_per_class.items()},
            "val_size_counts": va_sizes,
            "train_dropped_degenerate_boxes": train_dropped,
            "val_dropped_degenerate_boxes": val_dropped,
        }

        train_out = os.path.join(out_dir, f"instances_train_stage{stage}.json")
        val_out = os.path.join(out_dir, f"instances_val_stage{stage}.json")
        text_out = os.path.join(out_dir, f"coco_class_texts_stage{stage}.json")

        if args.validate:
            # determinism/validity: compare against existing files if present
            for path, data in ((train_out, train_coco), (val_out, val_coco)):
                if os.path.exists(path):
                    existing = sha256_file(path)
                    tmp = json.dumps(data)
                    regen = hashlib.sha256(tmp.encode()).hexdigest()
                    # NOTE: on-disk json uses indent? we write compact -> compare via reload
                    with open(path) as f:
                        same = (json.load(f) == data)
                    stage_info[f"determinism_{os.path.basename(path)}"] = bool(same)
                    if not same:
                        print(f"[split] NON-DETERMINISTIC output for {path}", file=sys.stderr)
                        return 3
            print(f"[split] stage {stage} validate OK "
                  f"(train imgs={stage_info['train_images']}, val imgs={stage_info['val_images']})")
        elif args.dry_run:
            print(f"[split] DRY-RUN stage {stage}: "
                  f"train_imgs={stage_info['train_images']} "
                  f"train_anns={stage_info['train_annotations']} | "
                  f"val_imgs={stage_info['val_images']} "
                  f"val_anns={stage_info['val_annotations']} | "
                  f"new={len(new_idx)} cum={len(cum_idx)}")
        else:
            assert_safe_write_path(train_out)
            assert_safe_write_path(val_out)
            assert_safe_write_path(text_out)
            with open(train_out, "w") as f:
                json.dump(train_coco, f)
            with open(val_out, "w") as f:
                json.dump(val_coco, f)
            with open(text_out, "w") as f:
                json.dump(proto.cumulative_class_texts(stage), f)
            stage_info["files"] = {
                "train": train_out, "val": val_out, "class_texts": text_out,
                "train_sha256": sha256_file(train_out),
                "val_sha256": sha256_file(val_out),
                "class_texts_sha256": sha256_file(text_out),
            }
            print(f"[split] wrote stage {stage}: "
                  f"train_imgs={stage_info['train_images']} "
                  f"val_imgs={stage_info['val_images']}")

        manifest["stages"][str(stage)] = stage_info

    if not args.dry_run and not args.validate:
        # shared-images-across-stages diagnostic
        manifest["shared_train_images_stage0_stage1"] = _shared_images(manifest, out_dir)
        man_path = os.path.join(out_dir, "protocol_manifest.json")
        assert_safe_write_path(man_path)
        with open(man_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[split] manifest -> {man_path}")

    return 0


def _shared_images(manifest, out_dir):
    try:
        s0 = json.load(open(os.path.join(out_dir, "instances_train_stage0.json")))
        s1 = json.load(open(os.path.join(out_dir, "instances_train_stage1.json")))
        a = {im["id"] for im in s0["images"]}
        b = {im["id"] for im in s1["images"]}
        return {"stage0_imgs": len(a), "stage1_imgs": len(b),
                "shared": len(a & b)}
    except Exception:
        return {}


if __name__ == "__main__":
    raise SystemExit(main())
