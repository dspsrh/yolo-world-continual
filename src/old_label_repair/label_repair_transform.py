"""mmyolo transform for frozen-teacher old-object label repair (Section 9).

Inserted EARLY -- right after ``LoadAnnotations`` and BEFORE the geometric
transforms (Mosaic -> CopyPaste -> RandomAffine -> MixUp -> ... -> RandomLoadText)
-- because pseudo/ignore boxes are teacher detections on the EXISTING raw image and
must undergo the SAME geometry as the current-stage GT. Placing it inside
``pre_transform`` means it also applies to every Mosaic/MixUp sub-image (Section 9
step 4).

At call time (raw-image frame):
  * ``results['img']``            HWC uint8 BGR;
  * ``results['gt_bboxes']``      HorizontalBoxes / ndarray, pixel xyxy;
  * ``results['gt_bboxes_labels']`` contiguous cumulative-vocab ids;
  * ``results['gt_ignore_flags']`` bool ndarray.

Behaviour (delegated to the unit-tested ``label_repair_core``):
  * pseudo-positives (score >= tau_pos[c]) -> appended as NORMAL gt boxes
    (ignore_flag=False) with the old-class contiguous id -> RandomLoadText includes
    them as positives, the head trains them with weight 1.0;
  * ignore regions (tau_ignore[c] <= score < tau_pos[c]) -> appended with
    ignore_flag=True -> mmdet ``PackDetInputs`` routes them to ``ignored_instances``;
    the label-repair collate + head consume them to mask ONLY negative
    classification at covered locations (never a regression target);
  * current-stage GT always wins: pseudo/ignore overlapping current GT at IoU>=0.50
    are suppressed;
  * boxes are clipped to the image and invalid ones rejected.

Enabling label repair does NOT change ordinary augmentation RNG (it only adds
boxes). A/B are unaffected (transform absent). Deterministic given the frozen
cache + thresholds.
"""
from __future__ import annotations

import json
import os
import threading

import numpy as np

from mmyolo.registry import TRANSFORMS

from .label_repair_core import repair_image
from .teacher import TeacherCache


@TRANSFORMS.register_module()
class OldObjectLabelRepair:
    """Attach frozen-teacher pseudo-positive + ignore boxes to a raw image."""

    def __init__(self,
                 cache_dir: str | None = None,
                 thresholds_path: str | None = None,
                 enabled: bool = True,
                 candidate_floor: float = 0.05,
                 min_wh: float = 4.0,
                 min_area: float = 16.0,
                 current_gt_iou: float = 0.50,
                 stats_dir: str | None = None,
                 stats_flush_every: int = 200):
        self.cache_dir = cache_dir
        self.thresholds_path = thresholds_path
        self.enabled = bool(enabled)
        self.candidate_floor = float(candidate_floor)
        self.min_wh = float(min_wh)
        self.min_area = float(min_area)
        self.current_gt_iou = float(current_gt_iou)
        self.stats_dir = stats_dir or os.environ.get("OLR_STATS_DIR")
        self.stats_flush_every = int(stats_flush_every)

        self._cache = None
        self._thresholds = None
        self._loaded = False
        self._lock = threading.Lock()
        self._agg = {"applied": 0, "pseudo": 0, "ignore": 0, "background": 0,
                     "rejections": {}, "suppressions": {}}
        self._n = 0

    # ---- lazy per-worker load -----------------------------------------
    def _ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if self.enabled and self.cache_dir and os.path.isdir(self.cache_dir):
                try:
                    self._cache = TeacherCache(self.cache_dir)
                    if not self._cache.content_ok:
                        raise RuntimeError("teacher cache content hash mismatch")
                except Exception as e:
                    raise RuntimeError(
                        f"[OldObjectLabelRepair] failed to load cache "
                        f"{self.cache_dir}: {e}")
            if self.enabled and self.thresholds_path and os.path.isfile(self.thresholds_path):
                with open(self.thresholds_path) as f:
                    tf = json.load(f)
                if not tf.get("ok", False):
                    raise RuntimeError(
                        f"[OldObjectLabelRepair] threshold file not ok "
                        f"(blocked): {tf.get('block_reason')}")
                self._thresholds = {
                    "tau_pos": {int(k): v for k, v in tf.get("tau_pos", {}).items()},
                    "tau_ignore": {int(k): v for k, v in tf.get("tau_ignore", {}).items()},
                    "global_tau_pos": tf.get("global_tau_pos"),
                    "global_tau_ignore": tf.get("global_tau_ignore"),
                    "locked_sha256": tf.get("locked_sha256"),
                }
            self._loaded = True

    @staticmethod
    def _boxes_to_np(gt_bboxes):
        if hasattr(gt_bboxes, "tensor"):
            return gt_bboxes.tensor.detach().cpu().numpy().astype(np.float64).reshape(-1, 4)
        return np.asarray(gt_bboxes, dtype=np.float64).reshape(-1, 4)

    @staticmethod
    def _append_rect_masks(results, added_boxes):
        """Append a rectangle mask per added box so gt_masks stays aligned with
        gt_bboxes under mask-refine augmentation (no-op if the pipeline has no masks)."""
        gm = results.get("gt_masks")
        if gm is None:
            return
        try:
            from mmdet.structures.mask import PolygonMasks, BitmapMasks
        except Exception:
            return
        boxes = np.asarray(added_boxes, dtype=np.float64).reshape(-1, 4)
        if isinstance(gm, PolygonMasks):
            new = list(gm.masks)
            for x1, y1, x2, y2 in boxes:
                new.append([np.array([x1, y1, x2, y1, x2, y2, x1, y2],
                                     dtype=np.float64)])
            results["gt_masks"] = PolygonMasks(new, gm.height, gm.width)
        elif isinstance(gm, BitmapMasks):
            masks = [m for m in gm.masks]
            for x1, y1, x2, y2 in boxes:
                m = np.zeros((gm.height, gm.width), dtype=np.uint8)
                xi1, yi1 = max(0, int(round(x1))), max(0, int(round(y1)))
                xi2, yi2 = int(round(x2)), int(round(y2))
                m[yi1:yi2, xi1:xi2] = 1
                masks.append(m)
            results["gt_masks"] = BitmapMasks(masks, gm.height, gm.width)

    @staticmethod
    def _np_to_boxes_like(arr, template):
        arr = np.asarray(arr, dtype=np.float32).reshape(-1, 4)
        if hasattr(template, "tensor"):
            import torch
            return type(template)(torch.from_numpy(arr))
        return arr.astype(np.float64)

    def __call__(self, results: dict):
        if not self.enabled:
            return results
        self._ensure_loaded()
        if self._cache is None or self._thresholds is None:
            return results
        img = results.get("img")
        if img is None or "gt_bboxes" not in results:
            return results
        img_id = int(results.get("img_id", -1))
        cands = self._cache.candidates_for(img_id)
        if not cands:
            return results

        H, W = img.shape[:2]
        gt_bboxes = results["gt_bboxes"]
        labels = results.get("gt_bboxes_labels")
        if labels is None:
            return results
        cur_boxes = self._boxes_to_np(gt_bboxes)
        labels_np = np.asarray(labels).reshape(-1)
        ignore = results.get("gt_ignore_flags")
        ignore_np = (np.asarray(ignore).reshape(-1).astype(bool)
                     if ignore is not None else np.zeros(len(labels_np), bool))

        # candidates -> label_repair_core schema
        cand_list = [{"contiguous_id": int(c["cumulative_id"]),
                      "score": float(c["score"]),
                      "box_xyxy": c["box_xyxy"]} for c in cands]
        res = repair_image(cand_list, cur_boxes, (W, H), self._thresholds,
                           candidate_floor=self.candidate_floor,
                           min_wh=self.min_wh, min_area=self.min_area,
                           current_gt_iou=self.current_gt_iou)

        add_boxes = []
        add_labels = []
        add_ignore = []
        if res.pseudo_boxes.shape[0]:
            add_boxes.append(res.pseudo_boxes)
            add_labels.append(res.pseudo_labels)
            add_ignore.append(np.zeros(res.pseudo_boxes.shape[0], bool))
        if res.ignore_boxes.shape[0]:
            add_boxes.append(res.ignore_boxes)
            add_labels.append(res.ignore_labels)
            add_ignore.append(np.ones(res.ignore_boxes.shape[0], bool))

        if add_boxes:
            added = np.concatenate(add_boxes, axis=0)          # pseudo then ignore
            new_boxes = np.concatenate([cur_boxes, added], axis=0)
            new_labels = np.concatenate([labels_np] + add_labels, axis=0).astype(labels_np.dtype)
            new_ignore = np.concatenate([ignore_np] + add_ignore, axis=0)
            results["gt_bboxes"] = self._np_to_boxes_like(new_boxes, gt_bboxes)
            results["gt_bboxes_labels"] = new_labels
            results["gt_ignore_flags"] = new_ignore
            # keep gt_masks aligned when the baseline uses mask-refine: pseudo/
            # ignore boxes are box-level -> represent each as a rectangle mask
            # (refines back to the same box under geometric transforms).
            self._append_rect_masks(results, added)

        if os.environ.get("OLR_DEBUG"):
            print(f"[OLR-DEBUG] img {img_id}: cur_gt={cur_boxes.shape[0]} "
                  f"pseudo={res.pseudo_boxes.shape[0]} ignore={res.ignore_boxes.shape[0]} "
                  f"-> total_gt_bboxes={results['gt_bboxes'].shape[0] if hasattr(results['gt_bboxes'],'shape') else len(results['gt_bboxes'])} "
                  f"ignore_flags_true={int(np.asarray(results.get('gt_ignore_flags',[])).sum())}",
                  flush=True)
        self._accumulate(res)
        return results

    def _accumulate(self, res):
        a = self._agg
        a["applied"] += 1
        a["pseudo"] += res.counts.get("pseudo_positive", 0)
        a["ignore"] += res.counts.get("ignore", 0)
        a["background"] += res.counts.get("background", 0)
        for k, v in res.rejections.items():
            a["rejections"][k] = a["rejections"].get(k, 0) + v
        for k, v in res.suppressions.items():
            a["suppressions"][k] = a["suppressions"].get(k, 0) + v
        self._n += 1
        if self.stats_dir and self._n % self.stats_flush_every == 0:
            self._flush()

    def _flush(self):
        if not self.stats_dir:
            return
        try:
            os.makedirs(self.stats_dir, exist_ok=True)
            try:
                import torch.utils.data as tud
                info = tud.get_worker_info()
                wid = int(info.id) if info is not None else 0
            except Exception:
                wid = 0
            path = os.path.join(self.stats_dir, f"worker_{wid}.json")
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self._agg, f)
            os.replace(tmp, path)
        except Exception:
            pass

    def __del__(self):
        try:
            self._flush()
        except Exception:
            pass
