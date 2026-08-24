# Implementation

## Module map (`src/object_crop_replay/`)
- `geometry.py` — pure box math (clip, IoU, resize-in-crop). No mmyolo/torch.
- `replay_memory.py` — crop extraction, byte-budget class-balanced selection,
  deterministic ids, manifest/metadata, `ReplayMemory` reader. No mmyolo.
- `replay_core.py` — the pure copy-paste logic + `ReplayConfig`. No mmyolo.
- `replay_transform.py` — mmyolo `ObjectCropReplay` transform + `ReplayEpochHook`
  + `ReplayStatsLoggerHook` (thin wrappers around the pure logic).
- `protocol.py` — protocol/stage/vocabulary logic + COCO category mapping.
- `metrics.py` — per-category AP (COCOeval) → AP_old/new/all + forgetting.
- `method_audit.py` — static + runtime audit for forbidden mechanisms.

## Replay-memory format (`replay_memory/`)
```
metadata.json          budget, payload/metadata/total bytes, per-class/stage/size
                       counts, allocation, rejections, crop-size stats, lineage
manifest.jsonl         one CropItem per line
crops/class_<id>/<item-id>.png
```
Each `CropItem` records: serialized crop path; original COCO category id;
contiguous class id; class name; introduction stage; source image id;
source annotation id; original object box; source image w/h; full crop w/h;
**object box inside the crop**; context padding; boundary-clip info; object
area; COCO size category; serialized crop byte size; deterministic item id
(`sha1(img|ann|cat)`); crop sha256.

## Byte budget (Section 12.3)
- Budget = **serialized crop-image payload bytes only** (PNG payload). Metadata
  (manifest + metadata.json) reported **separately**. `metadata.json` reports
  payload_bytes, metadata_bytes, total_on_disk_bytes, counts and crop-size
  statistics.
- **Random class-balanced** round-robin selection under the byte budget; when
  capacity cannot divide evenly, remaining capacity is filled deterministically
  using the replay seed; final allocation recorded. A fixed dataset + seed
  yields an identical snapshot (test 17).
- No prototype/herding/uncertainty/hard-example/feature/gradient selection.

## Padded-crop geometry (Section 12.4)
- Store **both** the full crop rectangle and the **object box inside the crop**.
- On paste: resize the full crop by (sx,sy); scale `object_box_in_crop` by the
  same factors; offset by the paste location; use the **transformed object
  box** (not the padded rectangle) as the target. Placement safety considers
  the transformed object box and the full paste rectangle. This is
  **rectangular crop replay**, not segmentation-mask copy-paste.

## Crop extraction (Section 12.5)
- Default `context_padding=0.05`; clip to image bounds; reject invalid/zero-
  area boxes and corrupt images; record every rejection reason; no silent
  skips; BGR channel order preserved; no normalization before serialization.

## Copy-paste replay (Section 12.6)
Procedure per current-stage image (stage t>1):
1. Bernoulli gate on `probability` (dedicated RNG).
2. Sample up to `max_objects_per_image` crops (class-balanced).
3. Resize within `[min_scale, max_scale]`; reject if larger than the image.
4. Random paste location; compute transformed object box.
5. Reject if IoU(object box, existing GT) > `max_iou_with_existing_boxes`, or
   IoU(object box, prior replay boxes) > `max_iou_between_replay_boxes`, or box
   < `minimum_box_width/height/area`; retry up to `max_placement_attempts`.
6. Paste the rectangular crop; append the transformed old-class box + label in
   the **exact YOLO format**; clip safely.
- Never adds images/batches/optimizer steps → **equal epoch/batch/step count**
  in both conditions.

## Separate replay RNG (Section 12.7)
- A **dedicated** `numpy.random.Generator` is created per `__call__` from
  `sha256(experiment_seed | stage | epoch | worker_id | img_id)`; the global
  `random`/`np.random` state is never touched (test 36), so normal augmentation
  decisions are identical to the no-replay baseline (test 37).
- Epoch is published to workers via `OCR_REPLAY_EPOCH` by `ReplayEpochHook`
  (with `persistent_workers=False`, workers respawn per epoch and read it).

## Transform insertion point (Section 12.8)
- File/function: `run_stage.py:build_cfg` inserts `ObjectCropReplay` into
  `train_dataloader.dataset.pipeline` (and the close-mosaic
  `PipelineSwitchHook.switch_pipeline`) **immediately before `RandomLoadText`**,
  i.e. after Mosaic → CopyPaste → RandomAffine → MixUp → Albu → HSV →
  RandomFlip, and before `PackDetInputs`.
- Coordinate format there: `img` HWC uint8 BGR; `gt_bboxes` pixel xyxy
  (HorizontalBoxes or ndarray — both handled); `gt_bboxes_labels` contiguous
  cumulative ids. Replay appends old-class boxes/labels in the same format;
  `RandomLoadText` then includes them as positives. Compatible with Mosaic,
  random resize, flip, letterbox, normalization (downstream), YOLO assignment.

## Vocabulary handling (Section 10)
- The head is **text-conditioned** (`BNContrastiveHead`); `cls_out_channels =
  max(256, num_classes)`, so for ≤256 classes the head shape is **identical**
  across stages → checkpoints load across a vocabulary expansion with no
  resizing. "Vocabulary expansion" = larger cumulative text-prompt list.
- Per stage, `coco_class_texts_stage{t}.json` = cumulative captions
  (index-aligned with contiguous ids). Old prompts/parameters are never reset.
- Verified: previous-stage checkpoints load; ordering correct; old-class
  contiguous ids preserved; cumulative prediction set; eval uses the same
  ordering/category mapping (tests 5,6,7,8).

## Experiment configs (Section 13)
- `configs/continual/yolov12s_world_no_replay.yaml` and
  `configs/continual/yolov12s_world_object_replay.yaml` are identical except
  the `replay` block. `configs/continual/protocols/coco_40_40.yaml` holds the
  protocol. Resolved replay values are the documented Section-12.6 fallbacks.
- `method_audit.py` verifies at runtime: model=`YOLOWorldDetector`,
  head=`YOLOWorldHead`, frozen CLIP, **no** KD/CPR/IKS/ERD/GDA/teacher/
  pseudo-labels/unknown head; reports trainable/frozen param groups.
