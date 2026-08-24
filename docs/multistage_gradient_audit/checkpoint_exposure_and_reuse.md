# Checkpoint exposure & stage-0 reuse decision (Phase 2 pre-analysis)

## Stage-0 reuse decision: NOT reusable — fresh seed-specific stage-0 required

Section 6 allows reusing an existing stage-0 checkpoint only if **all** of a strict
list matches exactly. It fails on the very first item for the completed 40+40 stage-0:

| Reuse criterion | 40+40 stage-0 vs 40+20+20 T0 | Verdict |
|---|---|---|
| Ordered first-40 class vocabulary | identical (`g_40_40[0]` == `g_40_20[0]`) | ✔ matches |
| **Stage-0 training image IDs** | **DIFFER** — the 3-group split changes cross-group membership and thus the seed-42 `random.choice` draw sequence; T0 gets 75,025 imgs here vs the 40+40 stage-0 image set | ✘ **mismatch** |
| Stage-0 filtered annotations | differ (follow from different image set) | ✘ |
| optimizer/seed/schedule/init exposure | same policy | (moot) |

Because stage-0 **images** differ, a 40+40 stage-0 checkpoint must **not** be mixed
into the 40+20+20 protocol (explicitly forbidden by Section 6). **Decision: train fresh
seed-specific stage-0 checkpoints for seeds 0,1,2** on `instances_train_stage0.json` of
`loco_coco_40_20_20`, using the identical architecture / init exposure / optimizer /
schedule as the completed stage-0 runs. For each seed, all matched conditions
(`MS-A`, `MS-C`; and `MS-J`'s init policy) share that seed's exact fresh stage-0
checkpoint checksum.

Proof to be recorded at training time in `initialization_reuse_audit.json` per run.

## Initialization exposure (carried forward, identical across conditions)

- Vision backbone: `data/weights/yolo12s.pt` — Ultralytics **COCO-80 detection**
  pretraining (sha256 `e915c2c4…f58`). ⇒ controlled COCO-pretrained continual
  adaptation, not leakage-free CIOD. Identical for MS-A/MS-C/MS-J.
- CLIP text: `data/weights/clip-vit-base-patch32` (frozen).

## Trainable/frozen modules (VERIFIED from completed configs — preserve exactly)

From `runs/old_label_repair/master_20260723_220743/runs/C_seed0_stage1/`
(`method_audit.json` + `resolved_config.py`):

- `total_params = 80,479,064`; `trainable_params = 11,602,840`;
  `text_model_trainable_params = 0`.
- **CLIP text encoder frozen** (`frozen_modules=['all']`), `lr_mult=0.01` via
  `paramwise_cfg`.
- **YOLOv12s vision backbone is NOT frozen** — no `freeze_stages` set (default −1).
  It is trainable together with the neck and head.

⇒ The prompt's "backbone frozen after stage 0" belief is **not** what the completed
experiment does. Per Section 2 ("verify from machine-readable configs and preserve it
across all matched new conditions"; "do not silently change any control"), the new
conditions **preserve the actual setting**: vision backbone trainable, CLIP text
frozen (`lr_mult=0.01`). No backbone-freeze is introduced.

## Rolling teacher provenance (Phase 3 preview)

- `T1` teacher = seed-specific **fresh stage-0** MS-C checkpoint (40-class prompt = T0).
- `T2` teacher = seed-specific **MS-C post-T1** checkpoint (60-class prompt = T0+T1),
  an immutable frozen copy — NOT the stage-0 teacher.
- Teacher checksum, source run, seed, learned-class set, prompt order, and stage will
  be asserted at runtime before each cache is used.

## Completed checkpoint checksums (immutable)

Consolidated machine-readable record:
`artifacts/multistage_gradient_audit/completed_checkpoint_checksums.json`
(9 OCR stage0/A/B entries + 9 OLR C/D/J entries). Tabulated in
`completed_experiment_audit.md §2.1`.
