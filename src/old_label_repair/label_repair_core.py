"""Phase 4 -- three-way old-object label repair (pure logic, no torch/mmyolo).

Given cached frozen-teacher old-class candidates for one image and the frozen
per-class thresholds, classify every candidate into:

    pseudo-positive   s >= tau_pos[c]              -> normal positive target, w=1.0
    ignore            tau_ignore[c] <= s < tau_pos[c] -> mask negative cls only
    background        s < tau_ignore[c]            -> ordinary background (dropped)

with current-stage ground truth ALWAYS taking precedence: a pseudo/ignore
candidate that overlaps a current-stage GT box at IoU >= 0.50 is suppressed so it
cannot compete with the authoritative new-class target. Boxes are clipped to the
image and rejected when non-finite, zero-area, out-of-bounds after clipping, or
below the native minimum size.

Source ids travel with every training target so the loss/diagnostics can attribute
each element:  NEW_GT / PSEUDO_OLD / REPLAY_OLD.

This module is deliberately free of torch/mmyolo so it is fully unit-testable and
reused verbatim by the mmyolo transform wrapper.
"""
from __future__ import annotations

import sys
import os
from dataclasses import dataclass, field

import numpy as np

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.geometry import iou_xyxy, max_iou_against, box_area  # noqa: E402

# ---- target source ids (survive geometry + assignment) --------------------
SOURCE_NEW_GT = 0
SOURCE_PSEUDO_OLD = 1
SOURCE_REPLAY_OLD = 2
SOURCE_NAMES = {SOURCE_NEW_GT: "new_gt", SOURCE_PSEUDO_OLD: "pseudo_old",
                SOURCE_REPLAY_OLD: "replay_old"}

# kinds produced by three-way assignment
KIND_PSEUDO = "pseudo_positive"
KIND_IGNORE = "ignore"
KIND_BACKGROUND = "background"

CURRENT_GT_IOU = 0.50


@dataclass
class RepairResult:
    """Boxes are xyxy float64 in raw-image pixel coordinates."""
    pseudo_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    pseudo_labels: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    pseudo_scores: np.ndarray = field(default_factory=lambda: np.zeros((0,)))
    ignore_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 4)))
    ignore_labels: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int64))
    ignore_scores: np.ndarray = field(default_factory=lambda: np.zeros((0,)))
    counts: dict = field(default_factory=dict)
    rejections: dict = field(default_factory=dict)
    suppressions: dict = field(default_factory=dict)


def _note(d: dict, key: str, n: int = 1):
    d[key] = d.get(key, 0) + n


def clip_and_validate_box(box, W: int, H: int, min_wh: float, min_area: float):
    """Clip an xyxy box to the image and validate. Returns (clipped_box|None, reason|None)."""
    x1, y1, x2, y2 = [float(v) for v in box]
    if not all(np.isfinite([x1, y1, x2, y2])):
        return None, "non_finite"
    # order coords defensively
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    # reject if entirely outside the image before clipping
    if x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
        return None, "out_of_bounds"
    cx1 = float(np.clip(x1, 0, W))
    cy1 = float(np.clip(y1, 0, H))
    cx2 = float(np.clip(x2, 0, W))
    cy2 = float(np.clip(y2, 0, H))
    bw = cx2 - cx1
    bh = cy2 - cy1
    if bw <= 0 or bh <= 0:
        return None, "zero_area_after_clip"
    if bw < min_wh or bh < min_wh:
        return None, "below_min_size"
    if bw * bh < min_area:
        return None, "below_min_area"
    return np.array([cx1, cy1, cx2, cy2], dtype=np.float64), None


def classify_candidate(score: float, cid: int, tau_pos: dict, tau_ignore: dict,
                       candidate_floor: float,
                       global_tau_pos: float | None = None,
                       global_tau_ignore: float | None = None) -> str:
    """Three-way classification for a single candidate (Section 8)."""
    tp = tau_pos.get(cid, tau_pos.get(str(cid), global_tau_pos))
    ti = tau_ignore.get(cid, tau_ignore.get(str(cid), global_tau_ignore))
    if tp is None or ti is None:
        # no threshold for this class -> treat as background (no special handling)
        return KIND_BACKGROUND
    if score < candidate_floor:
        return KIND_BACKGROUND
    if score >= tp:
        return KIND_PSEUDO
    if score >= ti:
        return KIND_IGNORE
    return KIND_BACKGROUND


def repair_image(candidates, current_gt_boxes, image_wh, thresholds,
                 *, candidate_floor=0.05, min_wh=4.0, min_area=16.0,
                 current_gt_iou=CURRENT_GT_IOU) -> RepairResult:
    """Apply three-way label repair for ONE image.

    Args:
        candidates: list of dicts each with keys
            'contiguous_id' (int old class), 'score' (float),
            'box_xyxy' (raw-image xyxy).
        current_gt_boxes: (M,4) xyxy of current-stage GT (raw-image coords).
        image_wh: (W, H).
        thresholds: dict with 'tau_pos'{cid:val}, 'tau_ignore'{cid:val},
            optional 'global_tau_pos','global_tau_ignore'.
    Returns RepairResult with pseudo/ignore boxes+labels+scores + bookkeeping.
    """
    W, H = int(image_wh[0]), int(image_wh[1])
    tau_pos = thresholds.get("tau_pos", {})
    tau_ignore = thresholds.get("tau_ignore", {})
    g_tp = thresholds.get("global_tau_pos")
    g_ti = thresholds.get("global_tau_ignore")

    cur = np.asarray(current_gt_boxes, dtype=np.float64).reshape(-1, 4)

    res = RepairResult()
    rej = res.rejections
    sup = res.suppressions
    pboxes, plabels, pscores = [], [], []
    iboxes, ilabels, iscores = [], [], []

    # deterministic order: by descending score, then class id, then box
    def _key(c):
        return (-float(c["score"]), int(c["contiguous_id"]),
                float(c["box_xyxy"][0]), float(c["box_xyxy"][1]))
    cand_sorted = sorted(candidates, key=_key)

    kept_boxes = []  # for dedup among accepted pseudo/ignore

    for c in cand_sorted:
        cid = int(c["contiguous_id"])
        score = float(c["score"])
        kind = classify_candidate(score, cid, tau_pos, tau_ignore,
                                  candidate_floor, g_tp, g_ti)
        if kind == KIND_BACKGROUND:
            _note(res.counts, "background")
            continue

        cbox, reason = clip_and_validate_box(c["box_xyxy"], W, H, min_wh, min_area)
        if cbox is None:
            _note(rej, reason)
            continue

        # current-stage GT precedence: suppress if overlaps current GT >= 0.50
        if cur.shape[0] and max_iou_against(cbox, cur) >= current_gt_iou:
            _note(sup, f"{kind}_overlaps_current_gt")
            continue

        # dedup: drop near-duplicate of an already-accepted box (post-NMS safety)
        if kept_boxes and max_iou_against(cbox, np.array(kept_boxes)) >= 0.95:
            _note(rej, "duplicate")
            continue

        if kind == KIND_PSEUDO:
            pboxes.append(cbox); plabels.append(cid); pscores.append(score)
            kept_boxes.append(cbox)
            _note(res.counts, "pseudo_positive")
        else:  # KIND_IGNORE
            iboxes.append(cbox); ilabels.append(cid); iscores.append(score)
            kept_boxes.append(cbox)
            _note(res.counts, "ignore")

    if pboxes:
        res.pseudo_boxes = np.asarray(pboxes, dtype=np.float64).reshape(-1, 4)
        res.pseudo_labels = np.asarray(plabels, dtype=np.int64)
        res.pseudo_scores = np.asarray(pscores, dtype=np.float64)
    if iboxes:
        res.ignore_boxes = np.asarray(iboxes, dtype=np.float64).reshape(-1, 4)
        res.ignore_labels = np.asarray(ilabels, dtype=np.int64)
        res.ignore_scores = np.asarray(iscores, dtype=np.float64)

    res.counts.setdefault("pseudo_positive", 0)
    res.counts.setdefault("ignore", 0)
    res.counts.setdefault("background", 0)
    return res


def ignore_mask_for_priors(prior_xy, ignore_boxes) -> np.ndarray:
    """Boolean mask over prior points (N,2) that fall inside any ignore box.

    Used by the ignore-aware loss to remove NEGATIVE classification supervision at
    covered locations. Positive priors (assigned to a GT / pseudo / replay target)
    are handled by the caller: positive supervision always wins over ignore.
    """
    pts = np.asarray(prior_xy, dtype=np.float64).reshape(-1, 2)
    ig = np.asarray(ignore_boxes, dtype=np.float64).reshape(-1, 4)
    mask = np.zeros(pts.shape[0], dtype=bool)
    if ig.shape[0] == 0 or pts.shape[0] == 0:
        return mask
    for b in ig:
        inside = ((pts[:, 0] >= b[0]) & (pts[:, 0] < b[2]) &
                  (pts[:, 1] >= b[1]) & (pts[:, 1] < b[3]))
        mask |= inside
    return mask
