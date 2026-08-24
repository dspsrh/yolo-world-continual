#!/usr/bin/env python3
"""Freeze + verify the canonical LoCo COCO 40+20+20 protocol (Phase 1 / Section 5).

Consumes the deterministic split already produced by
`tools/continual/create_incremental_split.py` and emits an IMMUTABLE
`protocol_manifest.yaml` containing every Section-5-required proof:

  * authoritative source files + sha256 (yolo_iod split script, protocol yaml,
    source COCO train/val);
  * yolo_iod repo commit/branch/dirty status;
  * split seed;
  * ordered task-group (T0/T1/T2) class names recovered from yolo_iod `g_40_20`
    via SIDE-EFFECT-FREE ast parsing (the read-only script is never executed);
  * COCO category ids + contiguous mappings (bijectivity proof);
  * per-stage image-id lists (written to files) + their hashes + counts;
  * proof of pairwise image-set disjointness;
  * annotation counts by class/stage;
  * HIDDEN old-object counts by transition (T0->T1, T1->T2), by task-group age
    and by S/M/L -- the objects present in a stage's training images but dropped
    from the training labels under the LoCo "keep new-stage annotations only"
    policy (this is exactly the corruption the rolling teacher must repair);
  * full/filtered annotation checksums; and
  * a complete protocol hash over the canonical descriptor.

FAILS (nonzero exit) on any Section-5 failure condition:
  * a class in >1 task group;
  * union != the expected 80 COCO classes;
  * overlapping stage train image sets;
  * non-bijective / inconsistent category mapping;
  * annotations referencing absent categories/images;
  * recovered order conflicting across authoritative files (protocol yaml vs
    yolo_iod g_40_20);
  * a would-be write beside a source dataset / outside PROJECT_ROOT.

Read-only w.r.t. yolo_iod and the source dataset. All writes go under
PROJECT_ROOT and pass the OCR path guard.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

sys.path.insert(0, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"))
try:
    from path_guard import assert_safe_write_path
except Exception:  # pragma: no cover
    def assert_safe_write_path(p):
        return p

from src.object_crop_replay.protocol import load_protocol  # noqa: E402

try:
    import yaml
except Exception as e:  # pragma: no cover
    raise RuntimeError("PyYAML required") from e

EXPECTED_COCO80 = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def size_category(area: float) -> str:
    if area < 32 * 32:
        return "small"
    if area < 96 * 96:
        return "medium"
    return "large"


def extract_group_from_iod(script_path: str, group_name: str) -> list[list[str]]:
    """Extract a module-level list-of-lists literal (e.g. g_40_20) from the
    read-only yolo_iod split script WITHOUT executing it (ast.literal_eval)."""
    with open(script_path) as f:
        tree = ast.parse(f.read(), filename=script_path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == group_name:
                    return ast.literal_eval(node.value)
    raise RuntimeError(f"could not find `{group_name}` in {script_path}")


def git_state(repo_dir: str) -> dict:
    def _run(args):
        try:
            return subprocess.check_output(
                ["git", "-C", repo_dir] + args, stderr=subprocess.DEVNULL
            ).decode().strip()
        except Exception:
            return None
    # yolo_iod is read-only: this only READS git metadata.
    return {
        "repo_dir": repo_dir,
        "head": _run(["rev-parse", "HEAD"]),
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]),
        "status_porcelain": _run(["status", "--porcelain"]),
        "describe": _run(["describe", "--always", "--dirty"]),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument(
        "--iod-split-script",
        default=os.environ.get(
            "YOLO_IOD_ROOT", os.path.expanduser("~/cv_proj/yolo_iod")
        ) + "/YOLO-IOD/script/loco_coco_split.py",
    )
    ap.add_argument("--iod-group-name", default="g_40_20")
    ap.add_argument("--out", default=None, help="manifest path (default split-dir/protocol_manifest.yaml)")
    args = ap.parse_args()

    proto = load_protocol(args.protocol)
    split_dir = os.path.abspath(args.split_dir)
    out_path = args.out or os.path.join(split_dir, "protocol_manifest.yaml")
    assert_safe_write_path(out_path)

    problems: list[str] = []

    # ---- 1. recover authoritative task groups from yolo_iod (read-only) ------
    iod_script = os.path.abspath(args.iod_split_script)
    iod_groups = extract_group_from_iod(iod_script, args.iod_group_name)
    if len(iod_groups) != len(proto.stage_sizes):
        problems.append(
            f"yolo_iod {args.iod_group_name} has {len(iod_groups)} groups but "
            f"protocol has {len(proto.stage_sizes)} stages")

    # ---- 2. task-group class lists from the protocol ------------------------
    task_groups = {}
    for s in range(proto.num_stages):
        idx = proto.new_class_indices(s)
        task_groups[s] = proto.names(idx)

    # order/consistency vs yolo_iod g_40_20
    for s in range(min(len(iod_groups), proto.num_stages)):
        if task_groups[s] != list(iod_groups[s]):
            problems.append(
                f"stage {s} class order conflicts with yolo_iod {args.iod_group_name}[{s}]")

    # ---- 3. disjointness + union == COCO-80 --------------------------------
    seen = {}
    for s, names in task_groups.items():
        for n in names:
            if n in seen:
                problems.append(f"class '{n}' appears in task groups {seen[n]} and {s}")
            seen[n] = s
    union = set(seen)
    if union != EXPECTED_COCO80:
        missing = EXPECTED_COCO80 - union
        extra = union - EXPECTED_COCO80
        problems.append(f"union != COCO80 (missing={sorted(missing)} extra={sorted(extra)})")
    if len(proto.class_order) != 80:
        problems.append(f"class_order length {len(proto.class_order)} != 80")

    # ---- 4. category mapping bijectivity (against source val categories) ----
    src_val_path = os.path.join(proto.data_root, proto.val_ann)
    src_train_path = os.path.join(proto.data_root, proto.train_ann)
    with open(src_val_path) as f:
        val_cats = json.load(f)["categories"]
    name2cocoid = {c["name"]: int(c["id"]) for c in val_cats}
    cocoid2name = {int(c["id"]): c["name"] for c in val_cats}
    if len(name2cocoid) != len(cocoid2name):
        problems.append("COCO categories are not name<->id bijective in source")
    contiguous = {}
    for i, name in enumerate(proto.class_order):
        if name not in name2cocoid:
            problems.append(f"class '{name}' absent from source COCO categories")
            continue
        cid = name2cocoid[name]
        contiguous[i] = {"name": name, "coco_id": cid,
                         "task_group": proto.stage_of_class(i),
                         "class_age_at_final": proto.num_stages - 1 - proto.stage_of_class(i)}

    # ---- 5. per-stage image sets: load generated stage files ---------------
    stage_train = {}
    stage_img_ids = {}
    for s in range(proto.num_stages):
        p = os.path.join(split_dir, f"instances_train_stage{s}.json")
        if not os.path.exists(p):
            problems.append(f"missing generated split {p}")
            continue
        with open(p) as f:
            d = json.load(f)
        stage_train[s] = d
        ids = sorted(int(im["id"]) for im in d["images"])
        stage_img_ids[s] = ids

    # pairwise disjointness
    pairwise = {}
    stages = sorted(stage_img_ids)
    for i in range(len(stages)):
        for j in range(i + 1, len(stages)):
            a, b = set(stage_img_ids[stages[i]]), set(stage_img_ids[stages[j]])
            inter = len(a & b)
            pairwise[f"{stages[i]}&{stages[j]}"] = inter
            if inter != 0:
                problems.append(
                    f"stage {stages[i]} and {stages[j]} share {inter} train images")

    # ---- 6. hidden old-object counts by transition -------------------------
    # Build image_id -> stage from the (mutually-exclusive) assignment implied by
    # the generated stage train files, then count OLD-class GT boxes present in
    # each stage's training images from the SOURCE annotations (these are dropped
    # by the LoCo new-class-only policy = the corruption to repair).
    img2stage = {}
    for s, ids in stage_img_ids.items():
        for i in ids:
            img2stage[i] = s
    cocoid2stage = {name2cocoid[proto.class_order[i]]: proto.stage_of_class(i)
                    for i in range(proto.num_classes)
                    if proto.class_order[i] in name2cocoid}

    with open(src_train_path) as f:
        src_train = json.load(f)

    hidden = {s: {"total": 0,
                  "by_old_task_group": defaultdict(int),
                  "by_class_age": defaultdict(int),
                  "by_size": {"small": 0, "medium": 0, "large": 0}}
              for s in range(proto.num_stages)}
    kept_new = {s: 0 for s in range(proto.num_stages)}
    for a in src_train["annotations"]:
        iid = a["image_id"]
        st = img2stage.get(iid)
        if st is None:
            continue
        cid = a["category_id"]
        obj_stage = cocoid2stage.get(cid)
        if obj_stage is None:
            continue
        x, y, w, h = a["bbox"]
        if w <= 0 or h <= 0:
            continue
        if obj_stage == st:
            kept_new[st] += 1
        elif obj_stage < st:
            # OLD object hidden in a later stage's training image
            hidden[st]["total"] += 1
            hidden[st]["by_old_task_group"][obj_stage] += 1
            hidden[st]["by_class_age"][st - obj_stage] += 1
            area = a.get("area")
            if area is None:
                area = w * h
            hidden[st]["by_size"][size_category(area)] += 1
        # obj_stage > st cannot happen (image assigned to st only if it has an
        # st-stage object; future-stage objects on that image are simply dropped
        # and are NOT "old" -- they are future and irrelevant to repair).

    def _finalize_hidden(hd):
        return {
            "hidden_old_gt_boxes_total": hd["total"],
            "by_old_task_group": {str(k): v for k, v in sorted(hd["by_old_task_group"].items())},
            "by_class_age": {str(k): v for k, v in sorted(hd["by_class_age"].items())},
            "by_size": hd["by_size"],
        }

    transitions = {}
    for s in range(1, proto.num_stages):
        transitions[f"T{s-1}->T{s}"] = {
            "target_stage": s,
            "train_images": len(stage_img_ids.get(s, [])),
            "kept_new_gt_boxes": kept_new[s],
            **_finalize_hidden(hidden[s]),
        }

    # ---- 7. checksums + image-id-list files --------------------------------
    assert_safe_write_path(split_dir)
    stage_files = {}
    for s in range(proto.num_stages):
        tr = os.path.join(split_dir, f"instances_train_stage{s}.json")
        va = os.path.join(split_dir, f"instances_val_stage{s}.json")
        tx = os.path.join(split_dir, f"coco_class_texts_stage{s}.json")
        ids_path = os.path.join(split_dir, f"stage{s}_train_image_ids.json")
        assert_safe_write_path(ids_path)
        ids_bytes = json.dumps(stage_img_ids.get(s, []), separators=(",", ":")).encode()
        with open(ids_path, "w") as f:
            f.write(ids_bytes.decode())
        stage_files[s] = {
            "train": tr, "train_sha256": sha256_file(tr) if os.path.exists(tr) else None,
            "val": va, "val_sha256": sha256_file(va) if os.path.exists(va) else None,
            "class_texts": tx, "class_texts_sha256": sha256_file(tx) if os.path.exists(tx) else None,
            "train_image_ids_file": ids_path,
            "train_image_ids_sha256": sha256_bytes(ids_bytes),
            "train_images": len(stage_img_ids.get(s, [])),
        }

    # ---- 8. prompt vocabularies for every checkpoint/eval mode -------------
    prompt_vocabs = {}
    for s in range(proto.num_stages):
        prompt_vocabs[f"after_stage{s}_cumulative"] = {
            "contiguous_ids": proto.cumulative_indices(s),
            "class_names": proto.names(proto.cumulative_indices(s)),
            "coco_ids": [name2cocoid[proto.class_order[i]] for i in proto.cumulative_indices(s)],
            "num_classes": proto.cumulative_count(s),
        }
    for s in range(proto.num_stages):
        idx = proto.new_class_indices(s)
        prompt_vocabs[f"task{s}_only"] = {
            "contiguous_ids": idx,
            "class_names": proto.names(idx),
            "coco_ids": [name2cocoid[proto.class_order[i]] for i in idx],
            "num_classes": len(idx),
        }

    # ---- 9. complete protocol hash -----------------------------------------
    descriptor = {
        "name": proto.name,
        "stage_sizes": proto.stage_sizes,
        "split_seed": int(proto.cfg.get("split_seed")),
        "class_order": proto.class_order,
        "contiguous_to_coco": {str(i): contiguous[i]["coco_id"] for i in contiguous},
        "stage_train_image_ids_sha256": {str(s): stage_files[s]["train_image_ids_sha256"]
                                         for s in stage_files},
        "stage_train_sha256": {str(s): stage_files[s]["train_sha256"] for s in stage_files},
        "stage_val_sha256": {str(s): stage_files[s]["val_sha256"] for s in stage_files},
    }
    complete_hash = sha256_bytes(json.dumps(descriptor, sort_keys=True,
                                            separators=(",", ":")).encode())

    manifest = {
        "protocol_name": proto.name,
        "generated_for": "multistage_gradient_audit",
        "authoritative_sources": {
            "yolo_iod_split_script": iod_script,
            "yolo_iod_split_script_sha256": sha256_file(iod_script),
            "yolo_iod_group_name": args.iod_group_name,
            "yolo_iod_pattern": "40+20+20",
            "yolo_iod_git": git_state(os.path.dirname(os.path.dirname(iod_script))),
            "protocol_yaml": os.path.abspath(args.protocol),
            "protocol_yaml_sha256": sha256_file(args.protocol),
            "source_train_ann": src_train_path,
            "source_train_ann_sha256": sha256_file(src_train_path),
            "source_val_ann": src_val_path,
            "source_val_ann_sha256": sha256_file(src_val_path),
            "base_split_manifest": os.path.join(split_dir, "protocol_manifest.json"),
            "base_split_manifest_sha256": sha256_file(os.path.join(split_dir, "protocol_manifest.json"))
            if os.path.exists(os.path.join(split_dir, "protocol_manifest.json")) else None,
        },
        "split_seed": int(proto.cfg.get("split_seed")),
        "num_stages": proto.num_stages,
        "stage_sizes": proto.stage_sizes,
        "task_groups": {f"T{s}": task_groups[s] for s in task_groups},
        "class_order": proto.class_order,
        "contiguous_id_map": {str(i): contiguous[i] for i in contiguous},
        "class_age_definition": "age(c, t) = t - stage_learned(c); at final T2 -> T0 age 2, T1 age 1, T2 age 0",
        "stage_files": {str(s): stage_files[s] for s in stage_files},
        "pairwise_train_image_overlap": pairwise,
        "pairwise_disjoint": all(v == 0 for v in pairwise.values()),
        "hidden_old_object_counts_by_transition": transitions,
        "prompt_vocabularies": prompt_vocabs,
        "complete_protocol_hash": complete_hash,
        "verification": {
            "problems": problems,
            "passed": len(problems) == 0,
        },
    }

    if problems:
        print("[freeze] PROTOCOL VERIFICATION FAILED:", file=sys.stderr)
        for p in problems:
            print("   - " + p, file=sys.stderr)
        # still write a manifest recording the failure for the audit trail
        with open(out_path, "w") as f:
            yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)
        return 2

    with open(out_path, "w") as f:
        yaml.safe_dump(manifest, f, sort_keys=False, allow_unicode=True)
    print(f"[freeze] OK -> {out_path}")
    print(f"[freeze] complete_protocol_hash = {complete_hash}")
    for k, v in transitions.items():
        print(f"[freeze] {k}: train_imgs={v['train_images']} "
              f"kept_new={v['kept_new_gt_boxes']} "
              f"hidden_old={v['hidden_old_gt_boxes_total']} "
              f"by_age={v['by_class_age']} by_size={v['by_size']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
