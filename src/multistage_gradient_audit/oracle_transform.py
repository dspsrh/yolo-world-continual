"""ORACLE-ONLY mmyolo transform (Section 9). NOT A VALID IOD METHOD.

Extends the validated frozen-teacher label repair with an oracle treatment of
TEACHER-MISSED hidden old GT, for the seed-0 final-transition residual-gap
attribution. It is architecturally isolated:

  * it MUST be constructed with ``allow_oracle_diagnostic=True`` (else it refuses);
  * it opens the hidden-complete old-GT annotation file ONLY here, behind that flag;
  * it is registered under a distinct type name and is referenced ONLY by the
    diagnostics/oracle configs -- the valid MS-A/MS-C configs reject oracle keys
    (checks_ms) and never import this module;
  * removing/renaming the hidden file does NOT affect valid MS-C (which uses
    OldObjectLabelRepair, a different class that never opens the hidden file).

Treatment (teacher-miss = hidden old GT not covered by a retained pseudo-positive
or a medium-confidence ignore region, and not current-stage GT):
  * ``ignore``   (O-IGNORE):   add every teacher-miss region to the IGNORE set only
    (masks contradictory negative classification; never a cls/box/DFL positive);
  * ``positive`` (O-POSITIVE): add every teacher-miss box as a WEIGHT-1 POSITIVE GT
    (native cls/box/DFL); exact hidden GT takes precedence over an overlapping
    ignore region (that ignore is removed).

Normal pseudo-positive + ignore targets are IDENTICAL to seed-0 MS-C at T2; the ONLY
difference vs MS-C is the treatment of teacher-missed hidden old GT.
"""
from __future__ import annotations

import json
import os

import numpy as np

from mmyolo.registry import TRANSFORMS

from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
from src.old_label_repair.label_repair_core import repair_image
from src.multistage_gradient_audit.oracle_targets import (
    compute_teacher_miss, build_oracle_ignore_targets, build_oracle_positive_targets,
)

WATERMARK = "ORACLE DIAGNOSTIC - NOT A VALID IOD METHOD"


@TRANSFORMS.register_module()
class OracleTeacherMissTargets(OldObjectLabelRepair):
    def __init__(self, *args, mode: str = "ignore", hidden_ann_path: str | None = None,
                 allow_oracle_diagnostic: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        if not allow_oracle_diagnostic:
            raise RuntimeError(
                "OracleTeacherMissTargets requires allow_oracle_diagnostic=True "
                "(this injects hidden-GT oracle targets and is NOT a valid IOD method).")
        if mode not in ("ignore", "positive"):
            raise ValueError(f"oracle mode must be ignore|positive, got {mode!r}")
        self.mode = mode
        self.hidden_ann_path = hidden_ann_path
        self.allow_oracle_diagnostic = True
        self._hidden = None          # {image_id: [{'box':xyxy,'class':contig}]}
        self._hidden_loaded = False
        self._opened_hidden = False  # runtime open-file audit flag
        self._oracle_agg = {"images": 0, "teacher_miss": 0, "added_ignore": 0,
                            "added_positive": 0, "removed_ignore_precedence": 0}

    def _ensure_hidden(self):
        if self._hidden_loaded:
            return
        self._hidden = {}
        if self.hidden_ann_path and os.path.isfile(self.hidden_ann_path):
            with open(self.hidden_ann_path) as f:
                coco = json.load(f)
            self._opened_hidden = True
            cocoid2contig = {int(c["id"]): int(c["contiguous_id"])
                             for c in coco["categories"]}
            for a in coco["annotations"]:
                x, y, w, h = a["bbox"]
                if w <= 0 or h <= 0:
                    continue
                cid = cocoid2contig.get(int(a["category_id"]))
                if cid is None:
                    continue
                self._hidden.setdefault(int(a["image_id"]), []).append(
                    {"box": [x, y, x + w, y + h], "class": cid})
        self._hidden_loaded = True

    def __call__(self, results: dict):
        if not self.enabled:
            return results
        self._ensure_loaded()
        self._ensure_hidden()
        if self._cache is None or self._thresholds is None:
            return results
        img = results.get("img")
        if img is None or "gt_bboxes" not in results:
            return results
        img_id = int(results.get("img_id", -1))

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

        cands = self._cache.candidates_for(img_id)
        cand_list = [{"contiguous_id": int(c["cumulative_id"]), "score": float(c["score"]),
                      "box_xyxy": c["box_xyxy"]} for c in cands]
        res = repair_image(cand_list, cur_boxes, (W, H), self._thresholds,
                           candidate_floor=self.candidate_floor,
                           min_wh=self.min_wh, min_area=self.min_area,
                           current_gt_iou=self.current_gt_iou)

        pseudo = [{"box": list(map(float, b)), "class": int(l)}
                  for b, l in zip(res.pseudo_boxes.reshape(-1, 4), res.pseudo_labels)]
        ign = [{"box": list(map(float, b)), "class": int(l)}
               for b, l in zip(res.ignore_boxes.reshape(-1, 4), res.ignore_labels)]
        cur = [{"box": list(map(float, b)), "class": int(l)}
               for b, l in zip(cur_boxes.reshape(-1, 4), labels_np)]

        hidden = self._hidden.get(img_id, [])
        tm = compute_teacher_miss(hidden, pseudo, ign, cur)
        if self.mode == "ignore":
            tgt = build_oracle_ignore_targets(pseudo, ign, tm)
        else:
            tgt = build_oracle_positive_targets(pseudo, ign, tm)

        # assemble added boxes: positives (ignore_flag False) then ignore (True)
        add_boxes, add_labels, add_ignore = [], [], []
        # positives beyond current GT = pseudo (base) + oracle-added positives
        pos = tgt["pseudo_pos"]
        for p in pos:
            add_boxes.append(p["box"]); add_labels.append(int(p["class"])); add_ignore.append(False)
        for ig in tgt["ignore"]:
            add_boxes.append(ig["box"]); add_labels.append(int(ig["class"])); add_ignore.append(True)

        self._oracle_agg["images"] += 1
        self._oracle_agg["teacher_miss"] += tm["counts"]["miss"]
        self._oracle_agg["added_ignore"] += int(tgt.get("added_ignore_count", 0))
        self._oracle_agg["added_positive"] += int(tgt.get("added_positive_count", 0))
        self._oracle_agg["removed_ignore_precedence"] += int(
            tgt.get("removed_ignore_for_precedence", 0))

        if add_boxes:
            added = np.asarray(add_boxes, dtype=np.float64).reshape(-1, 4)
            new_boxes = np.concatenate([cur_boxes, added], axis=0)
            new_labels = np.concatenate(
                [labels_np, np.asarray(add_labels, dtype=labels_np.dtype)], axis=0)
            new_ignore = np.concatenate(
                [ignore_np, np.asarray(add_ignore, dtype=bool)], axis=0)
            results["gt_bboxes"] = self._np_to_boxes_like(new_boxes, gt_bboxes)
            results["gt_bboxes_labels"] = new_labels
            results["gt_ignore_flags"] = new_ignore
            self._append_rect_masks(results, added)
        return results

    def audit(self) -> dict:
        return {"watermark": WATERMARK, "mode": self.mode,
                "opened_hidden_annotation_file": self._opened_hidden,
                "hidden_ann_path": self.hidden_ann_path,
                "valid_incremental_method": False,
                "uses_hidden_training_annotations": True,
                "stats": dict(self._oracle_agg)}
