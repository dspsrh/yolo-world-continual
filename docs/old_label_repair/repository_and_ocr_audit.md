# Repository & completed-OCR audit (Phase 0)

Old-object label-repair × object-crop-replay factorial experiment.
This document is the Phase-0 audit required before any scientific code is edited.
It records what already exists in `yolo_world_test`, what the completed Object
Crop Replay (OCR) experiment produced, and the exact architecture / protocol /
evaluation facts the next experiment must reuse to stay directly comparable.

All facts below were verified by direct inspection on 2026-07-23.

--------------------------------------------------------------------------------
## 1. Resolved roots (Section 0 / 1.1)

| Name | Path | Notes |
|---|---|---|
| `HOME_REAL` | `/home/huanghai` | `realpath "$HOME"` |
| `PROJECT_ROOT` | `/home/huanghai/yolo_world_test` | main dev repo (writable) |
| `YOLO_IOD_ROOT` | `/home/huanghai/cv_proj/yolo_iod` | **strictly read-only** reference |

Boundary checks (all PASS): `PROJECT_ROOT` and `YOLO_IOD_ROOT` are both inside
`HOME_REAL`; they are distinct; neither is nested inside the other. The reference
repo's actual code lives under `YOLO_IOD_ROOT/YOLO-IOD/` (a nested git repo);
`YOLO_IOD_ROOT` itself is a plain directory (not a git repo).

--------------------------------------------------------------------------------
## 2. Git state of PROJECT_ROOT (Section 1.4)

- Branch at task start: `exp/minimal-object-crop-replay`
- HEAD commit: `43714ad9728b8e867fbc3d3dfa3923daee6e8728`
- Other branches: `main`, `remotes/origin/main`
- Dirty tree: `README.md` is modified (tracked). The entire OCR deliverable is
  **untracked** (not committed): `.cache/`, `.local_runtime/`,
  `.venv-object-crop-replay/`, `artifacts/`, `configs/continual/`, `docs/`,
  `results/object_crop_replay/`, `runs/`, `scripts/object_crop_replay/`, `src/`,
  `tests/object_crop_replay/`, `tools/`, `requirements-object-crop-replay*.txt`.

Policy for this task: **preserve all user work; do not commit** (no clear
repository workflow authorizes commits here). New label-repair work is added as
new files/dirs under `PROJECT_ROOT`; the completed OCR run directory and its
results are never overwritten. `AGENTS.md`: none found in the repo.

--------------------------------------------------------------------------------
## 3. Completed OCR master run (Section 0 / 4)

Path: `runs/object_crop_replay/master_20260721_034448/`

`master_status.json` completion markers:
- `overall_status: completed`, `exit_code: 0`, `current_phase: 10`
- `home_boundary_valid: true`, `yolo_iod_unchanged: true`
- last completed: seed 2, stage 1, condition replay; `free_disk_gb: 545.1`
- `SAFE_TO_CLOSE_CURSOR.txt` present (tmux session `object-replay-20260721_034448`)

An earlier run `master_20260721_032055` used the *traditional* COCO 40+40 split
and was superseded; `_selftest`, `_smoke`, `_smoke_loco` are orchestration
self-tests. **The authoritative completed run is `master_20260721_034448`.**

Per-seed / per-condition training outputs (each with `resolved_config.py`,
`run_manifest.json/.yaml`, `method_audit.json`, `eval_stage*/metrics.json`,
`epoch_{10,15,20}.pth`, `timing.json`, `gpu_peak.json`):

```
runs/object_crop_replay/master_20260721_034448/runs/
  stage0_seed{0,1,2}/            # shared base (A/B/C/D init) AND the C/D teacher
  no_replay_seed{0,1,2}_stage1/  # condition A finals
  replay_seed{0,1,2}_stage1/     # condition B finals
  replay_seed{0,1,2}_stage1/replay_memory/   # 100 MB immutable OCR memory (B)
```

Final checkpoint per run: `epoch_20.pth`. Checksums: see
`checkpoint_exposure_manifest.md` (recomputed by SHA-256).

### Headline-number verification (report vs machine-readable metrics.json)

Recomputed from `eval_stage*/metrics.json` (authoritative), seed 0 shown:

| run | AP_all | AP_old | AP_new |
|---|---|---|---|
| `stage0_seed0` (base, val_stage0) | 0.4804 | 0.0000 | 0.4804 |
| `no_replay_seed0_stage1` (A) | 0.2136 | 0.0002 | 0.4270 |
| `replay_seed0_stage1` (B) | 0.2406 | 0.0562 | 0.4250 |

The three-seed means in the report (`AP_old` A=0.0003, B=0.0552; `AP_new`
A=0.4274, B=0.4251; `AP_all` A=0.2139, B=0.2402) are consistent with per-seed
`metrics.json`. **These numbers are context/consistency checks only and are not
hard-coded into any new result file; the new pipeline recomputes all metrics.**

### Known evaluation flaw to fix in Phase 1
`stage0` was evaluated on `instances_val_stage0.json` (base-40 val images) while
the stage-1 finals were evaluated on `instances_val_stage1.json` (cumulative-80
val images). The old-class image set therefore differs between the stage-0 and
final measurements, so `F_fixed` is not measured on an identical old set. Phase 1
freezes a single fixed old/new/all eval set used for **both** stage-0 and every
final checkpoint.

--------------------------------------------------------------------------------
## 4. LoCo COCO 40+40 protocol (Sections 0, 5, 9)

Config: `configs/continual/protocols/loco_coco_40_40.yaml`
(`src/object_crop_replay/protocol.py` = `Protocol` loader). Verified against the
read-only reference `yolo_iod/YOLO-IOD/script/loco_coco_split.py`
(`g_40_40`, `random.seed(42)`, mutual-exclusion, cumulative val).

- Contiguous id == index in `class_order` (base 0–39, novel 40–79). Old-class ids
  stay stable across stages (new classes appended).
- **Original COCO category ids are preserved** (mapped from
  `instances_val2017.json` `categories`). This differs from yolo_iod, which
  remaps to contiguous 1..80. Because AP_old / AP_new are **set-based means** over
  the old/new coco-id sets and the teacher is prompted with the fixed old-40 set,
  the novel-class ordering nuance (yolo_iod places `toaster` before `sink`; this
  project follows the literal `g_40_40` order with `toaster` last) **does not
  affect** old/new membership or any metric. The project protocol is
  self-consistent and is exactly what A/B used → C/D reuse it verbatim.

Old 40 (stage 0, "old/base"): person, bicycle, car, motorcycle, airplane, bus,
train, truck, boat, traffic light, fire hydrant, stop sign, parking meter, bench,
bird, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, umbrella,
handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, kite, baseball bat,
baseball glove, skateboard, surfboard, tennis racket, hair drier, toothbrush.

New 40 (stage 1, "new/novel"): cat, bottle, wine glass, cup, fork, knife, spoon,
bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut,
cake, chair, couch, potted plant, bed, dining table, toilet, tv, laptop, mouse,
remote, keyboard, cell phone, microwave, oven, sink, refrigerator, book, clock,
vase, scissors, teddy bear, toaster.

Schedule (shared by all conditions): 20 epochs/stage, close_mosaic at epoch 10,
batch 16, AdamW base_lr 2e-4, weight_decay 0.05, img 640×640, precision
`amp_fp16`. Seeds 0/1/2. split_seed 42.

### Exact stage annotation files (generated, reused verbatim)
`data/continual_protocols/loco_coco_40_40/`
- `instances_train_stage0.json`  (base-40 train, mutual-exclusive images)
- `instances_train_stage1.json`  (novel-40 train — **teacher inference input for C/D**)
- `instances_val_stage0.json`    (base-40 cumulative val)
- `instances_val_stage1.json`    (80-class cumulative val)
- `coco_class_texts_stage0.json` (40 old prompts — **teacher prompt for C/D**)
- `coco_class_texts_stage1.json` (80 cumulative prompts)
- `protocol_manifest.json`       (source sha256s, mutual-exclusion stats)

Source (read-only): `data/coco/annotations/instances_train2017.json`,
`instances_val2017.json`.

--------------------------------------------------------------------------------
## 5. Architecture (Sections 4, 8, 12) — verified in code

Model built by mmengine `Runner.from_cfg` from
`configs/yoloworld_s_yolo12s_coco.py` (base `_base_` = mmyolo
`yolov8_s_mask-refine_syncbn_fast_8xb16-500e_coco.py`). Import order puts
`yw_src` first, so **`yw_src` shadows** the upstream `cv_proj/.../YOLO-World`.

- Detector `YOLOWorldDetector` — `yw_src/yolo_world/models/detectors/yolo_world.py`.
  `loss()` → `extract_feat` → `bbox_head.loss(img_feats, txt_feats, txt_masks, batch_data_samples)`.
- Backbone `MultiModalYOLOBackbone` = image `UltralyticsYOLOBackbone(arch=yolo12s,
  ckpt=data/weights/yolo12s.pt)` (`adapters/ultralytics_backbone.py`) + text
  `HuggingCLIPLanguageBackbone(clip-vit-base-patch32, frozen_modules=['all'])`.
  Backbone P3/P4/P5 taps: `backbone.image_model.backbone_layers.{4,6,8}` (strides 8/16/32).
- Neck `YOLOWorldPAFPN` — `yw_src/yolo_world/models/necks/yolo_world_pafpn.py`
  (text-guided; a shared bidirectional graph — per-stride P3/P4/P5 param isolation
  is only approximate; documented in `gradient_diagnostics.md`).
- Head `YOLOWorldHead` / `YOLOWorldHeadModule` —
  `yw_src/yolo_world/models/dense_heads/yolo_world_head.py`.
  - **No separate objectness branch** (confirmed: `forward_single` returns only
    `cls_logit, bbox_preds, bbox_dist_preds`; base `YOLOv8Head.loss_obj=None`).
    → the label-repair implementation must NOT invent an objectness group.
  - Classification: `cls_preds.{0,1,2}` (embed conv) + `cls_contrasts.{0,1,2}`
    (`BNContrastiveHead`, region-text similarity → K logits, K = #prompts).
  - Box regression + DFL: `reg_preds.{0,1,2}` (final conv = `4*reg_max`,
    `reg_max=16`). **DFL has no separate submodule**; it is the distribution on
    the `reg_preds` output (buffer `proj`).
- Losses (resolved from base): `loss_cls = mmdet.CrossEntropyLoss(use_sigmoid=True,
  reduction='none')` weight **0.5**; `loss_bbox = IoULoss(ciou)` weight **7.5**;
  `loss_dfl = mmdet.DistributionFocalLoss` weight **0.375**.
- Assigner: `BatchTaskAlignedAssigner` (TAL/TOOD; topk=10, alpha=0.5, beta=6.0),
  `third_party/mmyolo/.../batch_task_aligned_assigner.py`. Returns
  `assigned_labels`, `assigned_bboxes`, `assigned_scores` (soft), `fg_mask_pre_prior`.
  Classification loss is over **all** priors with soft `assigned_scores` targets
  (negatives → target 0), normalized by `assigned_scores_sum`; box/DFL only on
  `fg_mask_pre_prior` positives. `assigned_gt_idxs` is computed internally but not
  exposed to `loss_by_feat` → the source-decomposed loss must re-run the assigner
  to map positive priors → GT → source.

### Target representation / data flow
Pipeline `DetDataSample.gt_instances.bboxes` (xyxy px) + `.labels` → `yolow_collate`
(`yw_src/yolo_world/datasets/utils.py`) → training batch **dict** with
`bboxes_labels [N,6] = [batch_idx, label, x1,y1,x2,y2]` (pixel xyxy), `texts`,
`img_metas`. `YOLOWDetDataPreprocessor` (train) passes this dict through; it does
**not** build `gt_instances`. `gt_instances_preprocess` in `loss_by_feat` reshapes
to `[B, max_gt, 5]`.

### Trainable / frozen (from stage0 run_manifest)
Total params 80,479,064; trainable 11,602,840; text encoder fully frozen
(method audit enforces `text_model` has 0 trainable params).

--------------------------------------------------------------------------------
## 6. Augmentation pipeline & OCR insertion point (Section 9)

`configs/yoloworld_s_yolo12s_coco.py` train pipeline (stage-1 / mosaic phase):
`pre_transform (LoadImageFromFile, LoadAnnotations)` → `MultiModalMosaic` →
`YOLOv5CopyPaste` → `YOLOv5RandomAffine` → `YOLOv5MultiModalMixUp` →
`last_transform[:-1]` (Albu, YOLOv5HSVRandomAug, RandomFlip) →
**`RandomLoadText`** → `PackDetInputs`. Close-mosaic (epoch 10) switches to
`train_pipeline_stage2` (no mosaic/mixup) via `mmdet.PipelineSwitchHook`.

OCR insertion (`tools/continual/run_stage.py::_insert_replay`): the
`ObjectCropReplay` transform is inserted **immediately before `RandomLoadText`**
in both the main and the stage-2 switch pipelines, so pasted old-class boxes are
included as positives by `RandomLoadText`. It operates on `results['img']`
(HWC uint8 BGR), `results['gt_bboxes']` (HorizontalBoxes/ndarray px xyxy),
`results['gt_bboxes_labels']` (contiguous ids), `results['gt_ignore_flags']`.

**Implication for label repair (Section 9):** OCR pastes *foreign* crops AFTER
geometry (correct for replay). Pseudo/ignore boxes are teacher detections on the
*existing* raw image, so they must be attached in **raw-image coordinates before
the geometric transforms** and undergo the same geometry as current GT. The
label-repair attach step therefore runs early (right after `LoadAnnotations`),
distinct from the OCR insertion point.

--------------------------------------------------------------------------------
## 7. Evaluation & prompt construction (Sections 4, 5)

`tools/continual/run_stage.py::do_eval`: builds cfg, sets
`test_evaluator = mmdet.CocoMetric(proposal_nums=(100,1,10), metric='bbox',
classwise=True, outfile_prefix=dets)`, runs `runner.test()`, dumps
`dets.bbox.json`, then `src/object_crop_replay/metrics.py::coco_per_category_ap`
(reads COCOeval `precision` tensor per category, original coco ids preserved) and
`summarize_stage` → AP_old/AP_new/AP_all + AP50/AP75 + S/M/L. Prompts come from
`class_text_path` (cumulative) via `LoadText`; at inference `predict()` sets
`num_classes = len(text_prompts)`, so **old-only (40) vs cumulative (80) prompting
is selected purely by the class-text file** — this is how Phase 1's two prompt
modes are realized without touching thresholds/NMS/img size.

--------------------------------------------------------------------------------
## 8. OCR replay memory (Section 4)

`runs/object_crop_replay/master_20260721_034448/runs/replay_seed{s}_stage1/replay_memory/`
each has `metadata.json` + `manifest.jsonl` + `crops/class_<id>/*.png`. The byte
budget (100 MB) is enforced over the PNG payload only
(`src/object_crop_replay/replay_memory.py`; `budget_bytes = 100*1024*1024`).
These are **immutable** and reused by conditions B and D unchanged; the new
pipeline validates their `metadata.json` payload_bytes ≤ budget and checksums but
never rebuilds or edits them.

--------------------------------------------------------------------------------
## 9. Checkpoint pretraining sources / target-COCO exposure (Section 4)

See `checkpoint_exposure_manifest.md` for the full component-level manifest and
the initialization-setting classification. Summary: the yolo12s image backbone
(`data/weights/yolo12s.pt`) is Ultralytics COCO-detection pretrained across
COCO-80 → the A/B/C/D/J setting is a **COCO-pretrained continual-adaptation
pilot**, not a leakage-free standard CIOD main result. Exposure is identical
across A/B/C/D → their controlled causal comparison remains valid; only absolute
claims are limited.

--------------------------------------------------------------------------------
## 10. Reusable existing assets (Section 0)

Safe to reuse (validated):
- Env / safety: `scripts/object_crop_replay/project_env.sh`, `path_guard.sh`,
  `path_guard.py`, `iod_integrity.py`, `gpu_smoke_test.py`, `gpu_status.py`,
  `status_util.py`, `validate_environment.sh`.
- Venv: `.venv-object-crop-replay` (Python 3.10.12, torch 2.1.0+cu121, cuDNN 8902).
- Protocol / data: `src/object_crop_replay/protocol.py`,
  `tools/continual/create_incremental_split.py`, the generated split under
  `data/continual_protocols/loco_coco_40_40/`.
- Metrics: `src/object_crop_replay/metrics.py` (`coco_per_category_ap`,
  `summarize_stage`).
- Training driver: `tools/continual/run_stage.py` (extended, not overwritten, for
  conditions C/D/J).
- Geometry / replay: `src/object_crop_replay/geometry.py`, `replay_core.py`,
  `replay_memory.py`, `replay_transform.py` (B/D reuse verbatim).
- Method audit: `src/object_crop_replay/method_audit.py` (extended for the
  frozen cached teacher; online teacher/KD remain forbidden).

New code lives under `src/old_label_repair/`, `tools/old_label_repair/`,
`scripts/old_label_repair/`, `configs/continual/*label_repair*.yaml` /
`*joint_upper_bound.yaml`, `data/old_label_repair/`,
`data/continual_protocols/loco_coco_40_40/fixed_evaluation/`, and
`results/old_label_repair/` — never modifying completed OCR outputs.
