# Repository & Checkpoint Audit

## yolo_world_test (MAIN development repo — PROJECT_ROOT)
- **Framework:** OpenMMLab — mmengine 0.10.6, mmcv 2.1.0 (local wheel),
  mmdet 3.3.0, mmyolo 0.6.0 fork (`third_party/mmyolo`, base configs +
  registry), YOLO-World package vendored/patched in `yw_src/`.
- **Model:** `YOLOWorldDetector` with `MultiModalYOLOBackbone` =
  `UltralyticsYOLOBackbone(arch='yolo12s', checkpoint=data/weights/yolo12s.pt)`
  + frozen `HuggingCLIPLanguageBackbone` (CLIP ViT-B/32), neck
  `YOLOWorldPAFPN`, head `YOLOWorldHead`/`YOLOWorldHeadModule` (contrastive,
  text-conditioned).
- **Config:** `configs/yoloworld_s_yolo12s_coco.py` (num_classes 80, 640px,
  AdamW lr 2e-4 wd 0.05 via `YOLOWv5OptimizerConstructor`, EMA, mask-refine
  mosaic + copy-paste + mixup + `RandomLoadText`, close-mosaic last 10).
- **Training entry:** `scripts/train.py` (mmengine `Runner`). **Eval:**
  `mmdet.CocoMetric`.
- **Dataset loader:** `MultiModalDataset` wrapping `YOLOv5CocoDataset`;
  `class_text_path` (list-of-lists of captions, index == contiguous label).
- **Augmentation pipeline:** `pre_transform` → `MultiModalMosaic` →
  `YOLOv5CopyPaste` → `YOLOv5RandomAffine` → `YOLOv5MultiModalMixUp` →
  `RemoveDataElement`/`Albu`/`YOLOv5HSVRandomAug`/`RandomFlip` →
  `RandomLoadText` → `PackDetInputs`.
- **Existing checkpoints (full-COCO 80-class):**
  `work_dirs/yolo12s/best_coco_bbox_mAP_epoch_71.pth` (best mAP 0.470),
  `epoch_75.pth`, `epoch_80.pth`. Trained on all 80 COCO classes.
- **Data present:** COCO 2017 train+val + annotations; CLIP encoder;
  Ultralytics `.pt` backbone weights; COCO class texts.
- **Frozen/trainable:** CLIP text encoder frozen (`frozen_modules=['all']`);
  backbone.text_model lr_mult 0.01; everything else trainable.

## yolo_iod (READ-ONLY reference)
- Location: `~/cv_proj/yolo_iod` (contains git repo `YOLO-IOD` @ `7fc06dd`).
- Recovered: **LoCo COCO 40+40** protocol — the one proven by existing code AND
  logs (`work_dirs/yolo_iod_loco_coco_40_40_{task0,stage1,task1}`, incl. a
  `_y12` yolo12 variant; on-disk clean split in
  `data/coco/loco_annotations/40+40(order)/`). Custom class order `g_40_40`
  and **mutually-exclusive** stage images (seed 42) from
  `script/loco_coco_split.py`; category mappings; 20-epoch schedule;
  `CocoMetric(classwise=True)` eval. See `incremental_protocol.md`.
  (A traditional COCO 40+40 also exists under `configs/40_40/`, but its split
  generation is commented out and it has no logs, so it was NOT chosen.)
- **NOT used:** `YOLOIODDetector`, `kd_cfg` (KDQualityFocalLoss/IoU KD),
  `YOLOWorldUnHead`/`YOLOWorldUnHeadModule`, `RandomLoadTextUnknown`,
  `HuggingCacheCLIPCLSPSLanguageBackbone` (unknown cluster centres),
  `EpochBasedTrainGPSLoop` + IKS importance, unknown pseudo-classes.
- **Integrity:** baseline snapshot at
  `artifacts/yolo_iod_integrity/baseline.json` (172,924 files, ~91 GB, nested
  git `YOLO-IOD`@`7fc06dd`); verified UNCHANGED before/after each phase
  (`iod_integrity.py verify`, fast stat + relevant-file hash).

## Checkpoint provenance & leakage (Section 8.3)
Checksums in `artifacts/checkpoint_checksums.json`.
| checkpoint | role | classification |
|---|---|---|
| `data/weights/yolo12s.pt` (Ultralytics DetectionModel, 80 names) | **stage-0 backbone init** | *generic COCO-detection pretraining*; used identically in A & B; documented leakage caveat for absolute AP, does not confound A-vs-B |
| `work_dirs/yolo12s/best_coco_bbox_mAP_epoch_71.pth` | proof recipe works | **full target-dataset checkpoint — UNSAFE as incremental init**; NOT used |
| `work_dirs/yolo12s/epoch_80.pth` | provenance | full target-dataset; NOT used |

- **Pretraining vs future-class leakage:** the backbone's COCO-detection
  pretraining is generic/benchmark-adjacent exposure (documented), NOT invalid
  target future-stage supervision. We do **not** fine-tune on future-stage
  target annotations, do **not** start from a full-target checkpoint, and do
  **not** use future-stage annotations for replay/model-selection/thresholds.
- Stage-0 initialization checkpoint checksum is recorded per run manifest.

## Git safety
- PROJECT_ROOT git repo; work branch `exp/minimal-object-crop-replay` created
  from `main`@`43714ad` (no history rewritten, no user changes discarded).
- YOLO_IOD_ROOT not modified (verified via integrity snapshots).
