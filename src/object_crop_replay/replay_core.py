"""Minimal ABR-inspired low-overlap object-crop copy-paste (Section 12.6).

Pure logic (cv2 + numpy), independent of mmyolo, so it is unit-testable
and reused verbatim by the mmyolo transform wrapper.

Design invariants:
  * uses a DEDICATED numpy Generator (never the global RNG) so replay
    cannot perturb normal augmentation decisions (Section 12.7);
  * pastes the FULL rectangular crop but uses the transformed OBJECT box
    (not the padded rectangle) as the training target (Section 12.4);
  * never adds images / batches / optimizer steps -- it only edits the
    current sample in place;
  * on `enabled=False` or `probability`->reject it returns the inputs
    byte-for-byte unchanged (baseline-preserving).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import cv2
import numpy as np

from .geometry import iou_xyxy, max_iou_against, resize_box_in_crop, box_area


@dataclass
class ReplayConfig:
    enabled: bool = False
    probability: float = 0.5
    max_objects_per_image: int = 2
    memory_budget_mb: float = 100.0
    context_padding: float = 0.05
    min_scale: float = 0.5
    max_scale: float = 1.5
    max_placement_attempts: int = 50
    max_iou_with_existing_boxes: float = 0.30
    max_iou_between_replay_boxes: float = 0.30
    minimum_box_width: float = 4.0
    minimum_box_height: float = 4.0
    minimum_box_area: float = 16.0
    class_balanced_sampling: bool = True
    seed: int = 0
    debug_visualization: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "ReplayConfig":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in (d or {}).items() if k in fields})

    def to_dict(self) -> dict:
        return asdict(self)


def _empty_stats() -> dict:
    return dict(
        applied=False,
        sampled=0,
        inserted=0,
        placement_attempts=0,
        rejections={},
        per_class_inserted={},
        per_size_inserted={"small": 0, "medium": 0, "large": 0},
        resize_scales=[],
        object_areas=[],
        overlaps_existing=[],
        overlaps_replay=[],
        insertions=[],   # detailed records for preview/debug
    )


def _note(stats: dict, reason: str):
    stats["rejections"][reason] = stats["rejections"].get(reason, 0) + 1


def apply_object_crop_replay(img_bgr, boxes_xyxy, labels, memory, rng, cfg: ReplayConfig):
    """Insert old-class crops into a current-stage image.

    Args:
        img_bgr: HWC uint8 BGR image (modified copy returned).
        boxes_xyxy: (N,4) float array of existing GT boxes (pixel xyxy).
        labels: (N,) int array of existing GT contiguous labels.
        memory: ReplayMemory (immutable snapshot) or None.
        rng: dedicated numpy Generator (separate from global RNG).
        cfg: ReplayConfig.
    Returns:
        (img_bgr, boxes_xyxy, labels, stats)  -- unchanged when not applied.
    """
    stats = _empty_stats()
    boxes_xyxy = np.asarray(boxes_xyxy, dtype=np.float64).reshape(-1, 4)
    labels = np.asarray(labels).reshape(-1).astype(np.int64)

    if not cfg.enabled or memory is None or len(memory) == 0:
        return img_bgr, boxes_xyxy, labels, stats

    # Bernoulli gate on the DEDICATED rng (does not touch global RNG).
    if rng.random() >= cfg.probability:
        return img_bgr, boxes_xyxy, labels, stats

    stats["applied"] = True
    H, W = img_bgr.shape[:2]

    n_to_sample = int(cfg.max_objects_per_image)
    items = memory.sample(rng, n_to_sample, class_balanced=cfg.class_balanced_sampling)
    stats["sampled"] = len(items)

    # work on a copy so a rejected sample leaves the original untouched
    out_img = img_bgr.copy()
    existing = boxes_xyxy.copy()
    new_boxes = []
    new_labels = []
    replay_obj_boxes = []  # transformed object boxes of already-pasted crops

    for item in items:
        crop = memory.load_crop_bgr(item)
        if crop is None:
            _note(stats, "corrupt_crop")
            continue
        ch, cw = crop.shape[:2]
        if ch < 2 or cw < 2:
            _note(stats, "crop_too_small")
            continue

        obj_in_crop = np.asarray(item["object_box_in_crop_xyxy"], dtype=np.float64)

        placed = False
        for _attempt in range(int(cfg.max_placement_attempts)):
            stats["placement_attempts"] += 1
            # sample an isotropic scale within range
            scale = float(rng.uniform(cfg.min_scale, cfg.max_scale))
            new_cw = max(1, int(round(cw * scale)))
            new_ch = max(1, int(round(ch * scale)))
            if new_cw >= W or new_ch >= H:
                _note(stats, "scaled_crop_larger_than_image")
                continue
            sx = new_cw / cw
            sy = new_ch / ch

            # transformed object box for the candidate placement
            max_ox = W - new_cw
            max_oy = H - new_ch
            if max_ox < 0 or max_oy < 0:
                _note(stats, "no_room_for_crop")
                continue
            ox = int(rng.integers(0, max_ox + 1))
            oy = int(rng.integers(0, max_oy + 1))

            obj_box = resize_box_in_crop(obj_in_crop, sx, sy, ox, oy)
            # clip object box to image
            obj_box[0] = np.clip(obj_box[0], 0, W)
            obj_box[1] = np.clip(obj_box[1], 0, H)
            obj_box[2] = np.clip(obj_box[2], 0, W)
            obj_box[3] = np.clip(obj_box[3], 0, H)
            bw = obj_box[2] - obj_box[0]
            bh = obj_box[3] - obj_box[1]
            if bw < cfg.minimum_box_width or bh < cfg.minimum_box_height:
                _note(stats, "object_box_too_small")
                continue
            if box_area(obj_box) < cfg.minimum_box_area:
                _note(stats, "object_area_too_small")
                continue

            # overlap checks (Section 12.6 step 5)
            iou_existing = max_iou_against(obj_box, existing) if existing.shape[0] else 0.0
            if iou_existing > cfg.max_iou_with_existing_boxes:
                _note(stats, "overlap_existing")
                continue
            iou_replay = max_iou_against(obj_box, np.array(replay_obj_boxes)) \
                if replay_obj_boxes else 0.0
            if iou_replay > cfg.max_iou_between_replay_boxes:
                _note(stats, "overlap_replay")
                continue

            # ---- paste the FULL rectangular crop directly --------------
            resized = cv2.resize(crop, (new_cw, new_ch), interpolation=cv2.INTER_LINEAR)
            out_img[oy:oy + new_ch, ox:ox + new_cw] = resized

            cid = int(item["contiguous_class_id"])
            new_boxes.append(obj_box.astype(np.float64))
            new_labels.append(cid)
            replay_obj_boxes.append(obj_box.astype(np.float64))

            # bookkeeping
            stats["inserted"] += 1
            stats["per_class_inserted"][cid] = stats["per_class_inserted"].get(cid, 0) + 1
            csize = item.get("coco_size", "medium")
            if csize in stats["per_size_inserted"]:
                stats["per_size_inserted"][csize] += 1
            stats["resize_scales"].append(scale)
            stats["object_areas"].append(float(box_area(obj_box)))
            stats["overlaps_existing"].append(float(iou_existing))
            stats["overlaps_replay"].append(float(iou_replay))
            stats["insertions"].append(dict(
                item_id=item["item_id"],
                contiguous_class_id=cid,
                original_category_id=int(item["original_category_id"]),
                class_name=item.get("class_name", str(cid)),
                scale=scale, sx=sx, sy=sy,
                paste_xyxy=[float(ox), float(oy), float(ox + new_cw), float(oy + new_ch)],
                object_box_xyxy=[float(v) for v in obj_box],
                attempts=_attempt + 1,
                iou_existing=float(iou_existing),
                iou_replay=float(iou_replay),
                coco_size=csize,
            ))
            placed = True
            break

        if not placed:
            _note(stats, "placement_failed")

    if new_boxes:
        boxes_out = np.concatenate([boxes_xyxy, np.array(new_boxes, dtype=np.float64)], axis=0)
        labels_out = np.concatenate([labels, np.array(new_labels, dtype=np.int64)], axis=0)
        return out_img, boxes_out, labels_out, stats

    # nothing inserted -> return originals unchanged (baseline-preserving)
    return img_bgr, boxes_xyxy, labels, stats


def derive_replay_seed(base_seed: int, stage: int, worker_id: int, epoch: int = 0) -> int:
    """Deterministic seed derivation (Section 12.7).

    seed = hash(base_seed, stage, epoch, worker_id) folded into 63 bits.
    """
    import hashlib
    key = f"{int(base_seed)}|{int(stage)}|{int(epoch)}|{int(worker_id)}".encode()
    h = hashlib.sha256(key).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)
