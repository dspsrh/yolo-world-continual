"""Oracle residual-gap attribution -- teacher-miss definition + target construction
(Phase 5 / Section 9). Model-free, deterministic, unit-testable geometry.

A hidden old GT box is a TEACHER-MISS iff ALL hold (fixed BEFORE inspecting oracle
AP results):
  * it is a complete hidden GT box for a class learned before the current stage
    (an "old" class) in a current-stage TRAIN image;
  * it is NOT current-stage permitted GT;
  * it is NOT matched class-aware at IoU >= 0.50 by a retained high-confidence
    pseudo-POSITIVE (the same pseudo-positives MS-C uses);
  * it is NOT covered (IoU >= 0.50, class-aware) by a medium-confidence IGNORE
    region.

O-IGNORE adds every teacher-miss region to the IGNORE mask (masks contradictory
negative classification only; never a cls/box/DFL positive).
O-POSITIVE adds every teacher-miss box as a WEIGHT-1 POSITIVE (native cls/box/DFL);
exact hidden GT has precedence over an overlapping ignore region.

This module ONLY computes the target decisions; the (isolated, oracle-flagged)
transform consumes them. It must never be imported by valid MS-A/MS-C training.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

Box = Sequence[float]  # xyxy


def iou_xyxy(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ab = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = aa + ab - inter
    return inter / denom if denom > 0 else 0.0


def _matches_any(box: Box, cand_boxes: Sequence[Box], iou_thr: float) -> bool:
    return any(iou_xyxy(box, cb) >= iou_thr for cb in cand_boxes)


def compute_teacher_miss(
    hidden_old_gt: List[dict],
    pseudo_pos: List[dict],
    ignore_regions: List[dict],
    current_gt: List[dict],
    *,
    iou_pos: float = 0.50,
    iou_ignore: float = 0.50,
    iou_current_gt: float = 0.50,
) -> dict:
    """Classify each hidden old GT box.

    Each dict has keys: 'box' (xyxy) and 'class' (contiguous id).
    Returns {'miss': [...], 'covered_pos': [...], 'covered_ignore': [...],
             'is_current_gt': [...]} lists of the original hidden-GT dicts, and
    per-class / total counts.
    """
    # index candidates by class for class-aware matching
    def by_class(items):
        d: Dict[int, List[Box]] = {}
        for it in items:
            d.setdefault(int(it["class"]), []).append(it["box"])
        return d

    pseudo_c = by_class(pseudo_pos)
    ignore_c = by_class(ignore_regions)
    curgt_c = by_class(current_gt)

    out = {"miss": [], "covered_pos": [], "covered_ignore": [], "is_current_gt": []}
    per_class_miss: Dict[int, int] = {}
    for g in hidden_old_gt:
        c = int(g["class"])
        box = g["box"]
        # current-stage GT precedence: if the hidden box coincides with permitted
        # current GT it is not an "old miss" (defensive; old != current by class).
        if _matches_any(box, curgt_c.get(c, []), iou_current_gt):
            out["is_current_gt"].append(g)
            continue
        if _matches_any(box, pseudo_c.get(c, []), iou_pos):
            out["covered_pos"].append(g)
            continue
        if _matches_any(box, ignore_c.get(c, []), iou_ignore):
            out["covered_ignore"].append(g)
            continue
        out["miss"].append(g)
        per_class_miss[c] = per_class_miss.get(c, 0) + 1

    out["counts"] = {
        "hidden_old_gt": len(hidden_old_gt),
        "covered_pos": len(out["covered_pos"]),
        "covered_ignore": len(out["covered_ignore"]),
        "is_current_gt": len(out["is_current_gt"]),
        "miss": len(out["miss"]),
        "per_class_miss": per_class_miss,
    }
    return out


def build_oracle_ignore_targets(base_pseudo_pos, base_ignore, teacher_miss) -> dict:
    """O-IGNORE: keep MS-C's pseudo-positives and ignore regions unchanged; ADD every
    teacher-miss region to the ignore set (negative-classification masking only)."""
    added = [dict(box=g["box"], class_=int(g["class"]), source="oracle_ignore_miss")
             for g in teacher_miss["miss"]]
    return {
        "pseudo_pos": list(base_pseudo_pos),
        "ignore": list(base_ignore) + [{"box": a["box"], "class": a["class_"]} for a in added],
        "added_positives": [],
        "added_ignore_count": len(added),
        "treatment": "ignore_only",
    }


def build_oracle_positive_targets(base_pseudo_pos, base_ignore, teacher_miss) -> dict:
    """O-POSITIVE: keep MS-C's pseudo-positives + ignore regions; ADD every
    teacher-miss box as a weight-1 POSITIVE (cls/box/DFL). Exact hidden GT has
    precedence over an overlapping ignore region: any ignore region matched by an
    added positive (IoU>=0.5, same class) is removed so it cannot mask the positive.
    """
    added = [{"box": g["box"], "class": int(g["class"]), "weight": 1.0,
              "source": "oracle_positive_miss"} for g in teacher_miss["miss"]]
    kept_ignore = []
    for ig in base_ignore:
        c = int(ig["class"])
        if any(int(a["class"]) == c and iou_xyxy(ig["box"], a["box"]) >= 0.50
               for a in added):
            continue  # hidden GT positive takes precedence over this ignore
        kept_ignore.append(ig)
    return {
        "pseudo_pos": list(base_pseudo_pos) + added,
        "ignore": kept_ignore,
        "added_positives": added,
        "added_positive_count": len(added),
        "removed_ignore_for_precedence": len(base_ignore) - len(kept_ignore),
        "treatment": "positive_gt",
    }
