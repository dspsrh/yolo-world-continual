"""Pure-numpy geometry helpers for object-crop replay.

Deliberately free of mmyolo / torch imports so the bulk of the replay
logic can be unit-tested without the heavy detection stack.

Box convention: xyxy = [x1, y1, x2, y2] in absolute pixel coordinates,
x2 > x1, y2 > y1.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "clip_box_xyxy",
    "box_area",
    "iou_xyxy",
    "max_iou_against",
    "resize_box_in_crop",
]


def clip_box_xyxy(box, w: int, h: int):
    """Clip an xyxy box to the [0, w] x [0, h] image rectangle."""
    x1, y1, x2, y2 = box
    x1 = float(np.clip(x1, 0, w))
    y1 = float(np.clip(y1, 0, h))
    x2 = float(np.clip(x2, 0, w))
    y2 = float(np.clip(y2, 0, h))
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def box_area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def iou_xyxy(a, b) -> float:
    """IoU of two single xyxy boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def max_iou_against(box, others) -> float:
    """Maximum IoU of `box` against an iterable/ndarray of xyxy boxes.

    Returns 0.0 when there are no other boxes.
    """
    if others is None:
        return 0.0
    others = np.asarray(others, dtype=np.float64).reshape(-1, 4)
    if others.shape[0] == 0:
        return 0.0
    return max(iou_xyxy(box, o) for o in others)


def resize_box_in_crop(obj_box_in_crop, sx: float, sy: float, offset_x: float,
                       offset_y: float):
    """Transform the object box that lives *inside* a crop.

    Steps (Section 12.4):
      1. the crop image is resized by (sx, sy);
      2. the object box (given in the ORIGINAL crop's pixel frame) is
         scaled by the same (sx, sy);
      3. it is then offset by the paste location (offset_x, offset_y).

    Returns the transformed xyxy box in the destination-image frame.
    """
    x1, y1, x2, y2 = obj_box_in_crop
    nx1 = x1 * sx + offset_x
    ny1 = y1 * sy + offset_y
    nx2 = x2 * sx + offset_x
    ny2 = y2 * sy + offset_y
    return np.array([nx1, ny1, nx2, ny2], dtype=np.float64)
