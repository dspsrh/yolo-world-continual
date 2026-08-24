"""Label-repair data-pipeline glue: collate + data preprocessor that thread the
IGNORE boxes (teacher medium-confidence regions) to the head loss.

Pseudo-positive boxes flow through the NORMAL path (they are ordinary gt with
ignore_flag=False -> `gt_instances` -> `bboxes_labels`). Ignore boxes have
ignore_flag=True, so mmdet ``PackDetInputs`` routes them to ``ignored_instances``;
we collect them into ``ignore_bboxes_labels`` [M,6] = [batch_idx, label, x1,y1,x2,y2]
(augmented-image pixel xyxy, same frame as ``bboxes_labels``) and forward them so
the ignore-aware head can mask ONLY negative classification at covered priors.

Both are drop-in supersets of the OCR ``yolow_collate`` / ``YOLOWDetDataPreprocessor``:
with no ignore boxes present they behave identically, so A/B/C/D stay comparable.
"""
from __future__ import annotations

from typing import Sequence

import torch
from mmengine.dataset import COLLATE_FUNCTIONS
from mmyolo.registry import MODELS

from yolo_world.datasets.utils import yolow_collate
from yolo_world.models.data_preprocessors.data_preprocessor import (
    YOLOWDetDataPreprocessor,
)


@COLLATE_FUNCTIONS.register_module()
def label_repair_collate(data_batch: Sequence, use_ms_training: bool = False) -> dict:
    """yolow_collate + an ``ignore_bboxes_labels`` tensor from ignored_instances."""
    collated = yolow_collate(data_batch, use_ms_training=use_ms_training)

    ignore_rows = []
    for i in range(len(data_batch)):
        ds = data_batch[i]["data_samples"]
        ign = getattr(ds, "ignored_instances", None)
        if ign is None or len(ign) == 0:
            continue
        bboxes = ign.bboxes
        bboxes = bboxes.tensor if hasattr(bboxes, "tensor") else bboxes
        if bboxes.numel() == 0:
            continue
        labels = getattr(ign, "labels", None)
        if labels is None:
            labels = bboxes.new_zeros((bboxes.shape[0],), dtype=torch.long)
        batch_idx = labels.new_full((len(labels), 1), i)
        ignore_rows.append(
            torch.cat((batch_idx, labels[:, None], bboxes), dim=1))

    if ignore_rows:
        collated["data_samples"]["ignore_bboxes_labels"] = torch.cat(ignore_rows, 0)
    else:
        collated["data_samples"]["ignore_bboxes_labels"] = \
            torch.zeros((0, 6), dtype=torch.float32)
    return collated


@MODELS.register_module()
class YOLOWDetDataPreprocessorLR(YOLOWDetDataPreprocessor):
    """YOLOWDetDataPreprocessor that also forwards ``ignore_bboxes_labels``."""

    def forward(self, data: dict, training: bool = False) -> dict:
        out = super().forward(data, training)
        if training and isinstance(data.get("data_samples"), dict):
            ign = data["data_samples"].get("ignore_bboxes_labels")
            if ign is not None:
                out["data_samples"]["ignore_bboxes_labels"] = ign
        return out
