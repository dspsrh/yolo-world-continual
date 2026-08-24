"""Phase 3 -- frozen-teacher threshold calibration WITHOUT leakage (pure logic).

Thresholds are calibrated using ONLY the fixed stage-0 validation data and
old-class ground truth (the same fixed old set frozen in Phase 1). Stage-1 hidden
old annotations, stage-1 new annotations, test data, final AP, and C/D results are
never read here.

For each old class c, using class-aware one-to-one matching at match_iou = 0.50:

    tau_pos[c]    = lowest score threshold whose empirical precision >= 0.90
    tau_ignore[c] = lowest score threshold whose empirical precision >= 0.50

subject to the strict requirement
    candidate_floor <= tau_ignore[c] < tau_pos[c] <= 1.0

A class threshold is "sufficiently supported" only when >= 20 retained validation
predictions contribute at that threshold. Under-supported classes fall back to a
pooled old-class global pair calibrated by the SAME rules. No epsilon fudge is
introduced: if the class-specific values fail, the validated global pair is used;
if the global pair also fails the precision/support/ordering requirements, C/D
launch is BLOCKED (calibrate() returns ok=False with the reason).
"""
from __future__ import annotations

import os
import sys

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.geometry import iou_xyxy  # noqa: E402

DEFAULT_MATCH_IOU = 0.50
DEFAULT_POS_PRECISION = 0.90
DEFAULT_IGNORE_PRECISION = 0.50
DEFAULT_MIN_SUPPORT = 20
DEFAULT_CANDIDATE_FLOOR = 0.05


def match_one_to_one(pred_boxes, pred_scores, gt_boxes, iou_thresh=DEFAULT_MATCH_IOU):
    """Greedy class-aware one-to-one matching for ONE (image, class).

    Preds are sorted by descending score; each is matched to the unmatched GT with
    highest IoU >= iou_thresh (that GT is then consumed). Returns
    (scores_desc, is_tp_desc, num_gt).
    """
    pb = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    ps = np.asarray(pred_scores, dtype=np.float64).reshape(-1)
    gb = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    order = np.argsort(-ps, kind="stable")
    ps = ps[order]
    pb = pb[order]
    matched = np.zeros(gb.shape[0], dtype=bool)
    is_tp = np.zeros(pb.shape[0], dtype=bool)
    for i in range(pb.shape[0]):
        best_j = -1
        best_iou = iou_thresh
        for j in range(gb.shape[0]):
            if matched[j]:
                continue
            iou = iou_xyxy(pb[i], gb[j])
            if iou >= best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0:
            matched[best_j] = True
            is_tp[i] = True
    return ps, is_tp, int(gb.shape[0])


def aggregate_matches(per_image_class):
    """Collect (score, is_tp) across images for ONE class + total GT count.

    per_image_class: list of (pred_boxes, pred_scores, gt_boxes) tuples.
    Returns (scores, is_tp, num_gt).
    """
    all_scores = []
    all_tp = []
    num_gt = 0
    for pb, ps, gb in per_image_class:
        s, tp, n = match_one_to_one(pb, ps, gb)
        all_scores.append(s)
        all_tp.append(tp)
        num_gt += n
    if all_scores:
        scores = np.concatenate(all_scores) if len(all_scores) else np.zeros(0)
        is_tp = np.concatenate(all_tp) if len(all_tp) else np.zeros(0, dtype=bool)
    else:
        scores = np.zeros(0)
        is_tp = np.zeros(0, dtype=bool)
    return scores, is_tp, num_gt


def precision_recall_curve(scores, is_tp, num_gt, candidate_floor=DEFAULT_CANDIDATE_FLOOR):
    """Sweep unique thresholds (>= candidate_floor). At threshold t, only preds with
    score >= t are retained. Returns a list of dicts sorted by ascending threshold.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    is_tp = np.asarray(is_tp, dtype=bool).reshape(-1)
    keep = scores >= candidate_floor
    scores = scores[keep]
    is_tp = is_tp[keep]
    if scores.size == 0:
        return []
    thr = np.unique(scores)  # ascending unique observed confidences
    order = np.argsort(-scores, kind="stable")
    s_sorted = scores[order]
    tp_sorted = is_tp[order].astype(np.int64)
    curve = []
    for t in thr:
        sel = s_sorted >= t
        n_pred = int(sel.sum())
        tp = int(tp_sorted[sel].sum())
        fp = n_pred - tp
        precision = (tp / n_pred) if n_pred > 0 else 0.0
        recall = (tp / num_gt) if num_gt > 0 else 0.0
        curve.append({"threshold": float(t), "n_pred": n_pred, "tp": tp,
                      "fp": fp, "precision": precision, "recall": recall})
    return curve


def _lowest_threshold_for_precision(curve, target_precision, min_support):
    """Lowest threshold whose precision >= target AND n_pred >= min_support.

    Returns (threshold, entry) or (None, None). Curve is ascending by threshold;
    'lowest threshold' with precision>=target is the first (smallest t) entry that
    satisfies it while retaining enough support.
    """
    best = None
    for e in curve:  # ascending threshold
        if e["n_pred"] >= min_support and e["precision"] >= target_precision:
            return e["threshold"], e
    return None, best


def select_thresholds_for_curve(curve, *, pos_precision=DEFAULT_POS_PRECISION,
                                ignore_precision=DEFAULT_IGNORE_PRECISION,
                                candidate_floor=DEFAULT_CANDIDATE_FLOOR,
                                min_support=DEFAULT_MIN_SUPPORT):
    """Return dict(tau_pos, tau_ignore, ...) or ok=False with a reason.

    Enforces candidate_floor <= tau_ignore < tau_pos <= 1.0 with NO epsilon fudge.
    """
    if not curve:
        return {"ok": False, "reason": "empty_curve"}
    tp_thr, tp_e = _lowest_threshold_for_precision(curve, pos_precision, min_support)
    ti_thr, ti_e = _lowest_threshold_for_precision(curve, ignore_precision, min_support)
    out = {"ok": False, "tau_pos": tp_thr, "tau_ignore": ti_thr,
           "pos_support": (tp_e or {}).get("n_pred"),
           "ignore_support": (ti_e or {}).get("n_pred"),
           "pos_precision": (tp_e or {}).get("precision"),
           "ignore_precision": (ti_e or {}).get("precision"),
           "pos_recall": (tp_e or {}).get("recall"),
           "ignore_recall": (ti_e or {}).get("recall")}
    if tp_thr is None:
        out["reason"] = "no_threshold_meets_pos_precision_with_support"
        return out
    if ti_thr is None:
        out["reason"] = "no_threshold_meets_ignore_precision_with_support"
        return out
    if not (candidate_floor <= ti_thr < tp_thr <= 1.0):
        out["reason"] = (f"strict_ordering_failed: floor={candidate_floor} "
                         f"<= tau_ignore={ti_thr} < tau_pos={tp_thr} <= 1.0")
        return out
    out["ok"] = True
    return out


def calibrate(per_class_matches, *, pos_precision=DEFAULT_POS_PRECISION,
              ignore_precision=DEFAULT_IGNORE_PRECISION,
              candidate_floor=DEFAULT_CANDIDATE_FLOOR,
              min_support=DEFAULT_MIN_SUPPORT):
    """Full calibration over all old classes + pooled global fallback.

    per_class_matches: {class_id: (scores, is_tp, num_gt)} already aggregated.
    Returns a threshold-file dict:
        {ok, tau_pos{cid}, tau_ignore{cid}, global_tau_pos, global_tau_ignore,
         per_class{cid:{...}}, fallbacks[cid...], reason?}
    ok=False means C/D launch must be blocked.
    """
    # pooled global curve first (used as fallback for under-supported classes)
    pooled_scores = []
    pooled_tp = []
    pooled_gt = 0
    for cid, (scores, is_tp, num_gt) in per_class_matches.items():
        pooled_scores.append(np.asarray(scores, dtype=np.float64).reshape(-1))
        pooled_tp.append(np.asarray(is_tp, dtype=bool).reshape(-1))
        pooled_gt += int(num_gt)
    pooled_scores = np.concatenate(pooled_scores) if pooled_scores else np.zeros(0)
    pooled_tp = np.concatenate(pooled_tp) if pooled_tp else np.zeros(0, dtype=bool)
    global_curve = precision_recall_curve(pooled_scores, pooled_tp, pooled_gt,
                                          candidate_floor)
    global_sel = select_thresholds_for_curve(
        global_curve, pos_precision=pos_precision, ignore_precision=ignore_precision,
        candidate_floor=candidate_floor, min_support=min_support)

    result = {
        "ok": True,
        "match_iou": DEFAULT_MATCH_IOU,
        "candidate_floor": candidate_floor,
        "pos_precision_target": pos_precision,
        "ignore_precision_target": ignore_precision,
        "min_support": min_support,
        "tau_pos": {}, "tau_ignore": {},
        "global_tau_pos": global_sel.get("tau_pos") if global_sel["ok"] else None,
        "global_tau_ignore": global_sel.get("tau_ignore") if global_sel["ok"] else None,
        "global": global_sel,
        "per_class": {}, "fallbacks": [], "reason": None,
    }

    for cid in sorted(per_class_matches.keys()):
        scores, is_tp, num_gt = per_class_matches[cid]
        curve = precision_recall_curve(scores, is_tp, num_gt, candidate_floor)
        sel = select_thresholds_for_curve(
            curve, pos_precision=pos_precision, ignore_precision=ignore_precision,
            candidate_floor=candidate_floor, min_support=min_support)
        result["per_class"][str(cid)] = {"num_gt": int(num_gt), "selection": sel,
                                         "n_curve_points": len(curve)}
        if sel["ok"]:
            result["tau_pos"][str(cid)] = sel["tau_pos"]
            result["tau_ignore"][str(cid)] = sel["tau_ignore"]
        else:
            # under-supported / failed -> pooled global fallback
            if global_sel["ok"]:
                result["tau_pos"][str(cid)] = global_sel["tau_pos"]
                result["tau_ignore"][str(cid)] = global_sel["tau_ignore"]
                result["fallbacks"].append(int(cid))
            else:
                result["ok"] = False
                result["reason"] = (
                    f"class {cid} calibration failed ({sel.get('reason')}) and "
                    f"global fallback also failed ({global_sel.get('reason')})")
    if not global_sel["ok"] and result["fallbacks"]:
        result["ok"] = False
        result["reason"] = (result["reason"] or
                            f"global fallback required but failed: {global_sel.get('reason')}")
    return result
