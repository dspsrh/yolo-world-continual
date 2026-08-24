"""Evaluation metrics: per-category AP, AP_old/new/all, forgetting
(Sections 15, 16).

Per-category AP is extracted directly from COCOeval's precision tensor so
that AP_old / AP_new are computed from EXACT class sets (never inferred
from rounded aggregate mAP).  Original COCO category ids are preserved.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np


def coco_per_category_ap(gt_json: str, dt_json: str) -> dict:
    """Return {coco_cat_id: {AP, AP50, AP75, AP_s, AP_m, AP_l, name}}.

    Uses pycocotools COCOeval with the standard COCO settings.
    """
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(gt_json)
    cat_id_to_name = {c["id"]: c["name"] for c in coco_gt.dataset["categories"]}

    try:
        with open(dt_json) as f:
            dets = json.load(f)
    except Exception:
        dets = []

    if len(dets) == 0:
        # no detections -> AP 0 for every GT category
        return {cid: {"AP": 0.0, "AP50": 0.0, "AP75": 0.0,
                      "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0,
                      "name": cat_id_to_name[cid]}
                for cid in coco_gt.getCatIds()}

    coco_dt = coco_gt.loadRes(dets)
    E = COCOeval(coco_gt, coco_dt, "bbox")
    E.evaluate()
    E.accumulate()

    precision = E.eval["precision"]  # [T, R, K, A, M]
    cat_ids = list(E.params.catIds)

    def _ap(k, iou_slice, area_idx, maxdet_idx=2):
        p = precision[iou_slice, :, k, area_idx, maxdet_idx]
        p = p[p > -1]
        return float(p.mean()) if p.size else 0.0

    # IoU thresholds: params.iouThrs = 0.50:0.05:0.95 (10 values)
    iou_all = slice(0, 10)
    iou50 = slice(0, 1)
    iou75 = slice(5, 6)

    out = {}
    for k, cid in enumerate(cat_ids):
        out[cid] = {
            "AP": _ap(k, iou_all, 0),
            "AP50": _ap(k, iou50, 0),
            "AP75": _ap(k, iou75, 0),
            "AP_s": _ap(k, iou_all, 1),
            "AP_m": _ap(k, iou_all, 2),
            "AP_l": _ap(k, iou_all, 3),
            "name": cat_id_to_name.get(cid, str(cid)),
        }
    # GT categories with no eval entry (shouldn't happen) -> 0
    for cid in coco_gt.getCatIds():
        out.setdefault(cid, {"AP": 0.0, "AP50": 0.0, "AP75": 0.0,
                             "AP_s": 0.0, "AP_m": 0.0, "AP_l": 0.0,
                             "name": cat_id_to_name[cid]})
    return out


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else 0.0


def summarize_stage(per_cat: dict, old_cocoids: list[int], new_cocoids: list[int],
                    contiguous_of_cocoid: Optional[dict] = None,
                    names_of_cocoid: Optional[dict] = None) -> dict:
    """Aggregate per-category AP into AP_old / AP_new / AP_all + sizes."""
    old = set(old_cocoids)
    new = set(new_cocoids)
    all_ids = list(old) + list(new)

    def col(key, ids):
        return _mean([per_cat[c][key] for c in ids if c in per_cat])

    per_class_table = []
    for cid in all_ids:
        if cid not in per_cat:
            continue
        row = {"coco_id": cid, "name": per_cat[cid].get("name")}
        if contiguous_of_cocoid is not None:
            row["contiguous_id"] = contiguous_of_cocoid.get(cid)
        row["membership"] = "old" if cid in old else "new"
        row.update({k: per_cat[cid][k] for k in
                    ("AP", "AP50", "AP75", "AP_s", "AP_m", "AP_l")})
        per_class_table.append(row)

    return {
        "AP_old": col("AP", list(old)),
        "AP_new": col("AP", list(new)),
        "AP_all": col("AP", all_ids),
        "AP50": col("AP50", all_ids),
        "AP75": col("AP75", all_ids),
        "AP_small": col("AP_s", all_ids),
        "AP_medium": col("AP_m", all_ids),
        "AP_large": col("AP_l", all_ids),
        "num_old_classes": len(old),
        "num_new_classes": len(new),
        "num_cumulative_classes": len(all_ids),
        "per_class_ap": {str(c): per_cat[c]["AP"] for c in all_ids if c in per_cat},
        "per_class_table": per_class_table,
    }


def compute_forgetting(ap_at_introduction: dict, ap_at_final: dict,
                       old_class_ids: list) -> dict:
    """forgetting[c] = AP_c(right after c was learned) - AP_c(final stage).

    Keys of the two AP dicts must be the same id space (e.g. coco ids).
    Returns per-class forgetting and the mean over old classes (Section 16).
    """
    per_class = {}
    for c in old_class_ids:
        a0 = ap_at_introduction.get(c)
        a1 = ap_at_final.get(c)
        if a0 is None or a1 is None:
            continue
        per_class[c] = float(a0 - a1)
    mean_forget = float(np.mean(list(per_class.values()))) if per_class else 0.0
    return {"per_class_forgetting": {str(k): v for k, v in per_class.items()},
            "mean_forgetting": mean_forget,
            "num_old_classes": len(per_class)}
