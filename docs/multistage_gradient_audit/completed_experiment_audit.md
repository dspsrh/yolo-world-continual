# Completed-experiment audit (Phase 0 / Section 4)

Read-only audit of the two completed experiments that this task builds on:
**Object Crop Replay (OCR)** and **old-label-repair (OLR)**. Nothing in the
completed run trees is modified, renamed, moved, deleted, compressed, or
retrained. All new outputs go under the new `multistage_gradient_audit`
namespace.

Audit performed: 2026-08-21. Auditor: Cursor agent (multistage-gradient-audit task).

--------------------------------------------------------------------------------
## 0. Resolved roots and boundaries

| Name | Path | Notes |
|---|---|---|
| `HOME_REAL` | `/home/huanghai` | `realpath($HOME)` |
| `PROJECT_ROOT` | `/home/huanghai/yolo_world_test` | main dev repo; all writes here |
| `YOLO_IOD_ROOT` | `/home/huanghai/cv_proj/yolo_iod` | **strictly read-only** reference |

Boundary checks (all pass): `PROJECT_ROOT` and `YOLO_IOD_ROOT` are both inside
`HOME_REAL`, are different directories, and neither is nested inside the other.
The validated guards `scripts/object_crop_replay/project_env.sh` and
`scripts/object_crop_replay/path_guard.py` enforce this at runtime.

--------------------------------------------------------------------------------
## 1. Repository / Git / license / dependency state

- `PROJECT_ROOT` git branch: `exp/minimal-object-crop-replay`
- HEAD commit: `43714ad9728b8e867fbc3d3dfa3923daee6e8728`
  (`43714ad Remove HTML export file`, prior `8e33aaf YOLO-World-S backbone-swap benchmark`).
- Working tree: `README.md` modified; **all completed experiment work is present but
  UNTRACKED** (`.venv-object-crop-replay/`, `artifacts/`, `configs/continual/`,
  `docs/`, `results/{object_crop_replay,old_label_repair}/`, `runs/`,
  `scripts/{object_crop_replay,old_label_repair}/`, `src/`, `tests/`, `tools/`).
  This user work is preserved; no `git add`/`commit`/`clean`/`reset` is performed.
- License: **GPL-3.0** (`LICENSE`, "GNU GENERAL PUBLIC LICENSE Version 3").
- Dependency lock: `requirements-object-crop-replay.lock.txt` (addict, albumentations,
  torch stack, ...). No `AGENTS.md` present anywhere in `PROJECT_ROOT`.

## 1.1 Environment

- venv: `PROJECT_ROOT/.venv-object-crop-replay` (verified `realpath(sys.prefix)`).
- Python 3.10; **torch 2.1.0+cu121** (bundled CUDA runtime 12.1).
- GPU: **NVIDIA A100 80GB PCIe**, driver 570.211.01, host CUDA 12.8. Idle at audit
  time (13 MiB used, 0% util; only `Xorg` present). This is the required single A100.
- Note: `torch.cuda.is_available()` returns **False when run inside the Cursor
  command sandbox** (sandbox blocks the CUDA device call: "Error 304"). Real GPU
  checks must be run outside the sandbox. `nvidia-smi` confirms the device is healthy.

--------------------------------------------------------------------------------
## 2. Completed master runs (immutable inputs)

Both prompt-referenced master runs exist at the expected relative paths and are
treated as immutable:

| Experiment | Master run dir | Status |
|---|---|---|
| Object Crop Replay | `runs/object_crop_replay/master_20260721_034448/` | `SAFE_TO_CLOSE_CURSOR.txt` present; complete |
| old-label-repair | `runs/old_label_repair/master_20260723_220743/` | `master_status.json overall_status=completed, exit_code=0, seeds 0/1/2, home_boundary_valid=true, yolo_iod_unchanged=true` |

Condition -> run-directory mapping (verified):

| Cond | Meaning | Run directory root |
|---|---|---|
| A | no replay (IOD baseline) | `.../object_crop_replay/master_20260721_034448/runs/no_replay_seed{0,1,2}_stage1` |
| B | crop replay | `.../object_crop_replay/master_20260721_034448/runs/replay_seed{0,1,2}_stage1` |
| stage0 | 40-class base | `.../object_crop_replay/master_20260721_034448/runs/stage0_seed{0,1,2}` |
| C | frozen-teacher label repair | `.../old_label_repair/master_20260723_220743/runs/C_seed{0,1,2}_stage1` |
| D | replay + label repair | `.../old_label_repair/master_20260723_220743/runs/D_seed{0,1,2}_stage1` |
| J | matched joint upper bound | `.../old_label_repair/master_20260723_220743/runs/J_seed{0,1,2}` |

## 2.1 Checkpoint checksums (immutability baseline)

Stage-0 / A / B checksums are already recorded in
`docs/old_label_repair/_ocr_ckpt_checksums.json` and
`docs/old_label_repair/checkpoint_exposure_manifest.md` (recomputed 2026-07-23).
The consolidated machine-readable record for this task (adding C/D/J, recomputed
2026-08-21) is written to
`artifacts/multistage_gradient_audit/completed_checkpoint_checksums.json`.

Stage-0 (shared init AND frozen teacher for C/D, per seed):

| Seed | sha256 | bytes |
|---|---|---|
| 0 | `56b3e166daea50c9af8c8a1074d0c7921e4d86da2dae2cf5c6d9e6215b41b433` | 753,260,381 |
| 1 | `6b65878a8116488bbdf2e97e9d62d593756db2ae8c2890754053676ec160886a` | 753,243,677 |
| 2 | `80f9c11e31a059b27afd552be680120487821d096e4d3f61d4c960020ba6a60b` | 753,257,565 |

C finals (`C_seed{S}_stage1/epoch_20.pth`, computed 2026-08-21):

| Seed | sha256 |
|---|---|
| 0 | `9a88a94f6317080c6fd226dde47b7206b853049affc0d57adae1ce153ac040ea` |
| 1 | `2bec03c62f8abf4c2ab1b35d060a1355f83c8bcb4697f73c65da7a1534a19c40` |
| 2 | `cd842149eddaf94072b04a8c74a1ca857cba92b5e22c9ba5a36d610917bb0fae` |

D finals (`D_seed{S}_stage1/epoch_20.pth`):

| Seed | sha256 |
|---|---|
| 0 | `b829e749fc6a112a1c56dfdf53a90169d34d972af559800b2335c94a63577481` |
| 1 | `56a13bd2a62aa0b9b8b4ee0b75580b212fefc6d69602d6263f7f5c24f9eb913c` |
| 2 | `a7fd596abc0d752180cef036e033c7a72805c0866a3ed9eee7dc33c6e981c09b` |

J finals (`J_seed{S}/iter_146620.pth`, iter-based loop):

| Seed | sha256 |
|---|---|
| 0 | `2301690955fc7607fb9c48737671defb55d8006f6ec3a510e36e21ae64bddfe9` |
| 1 | `0c6234d53e053f11711adcb18c53d6c1c64fc042eeda0e8a49bea6d9a55b9819` |
| 2 | (recomputed; see `artifacts/multistage_gradient_audit/completed_checkpoint_checksums.json`) |

--------------------------------------------------------------------------------
## 3. Completed 40+40 fixed-evaluation results (consistency check)

`results/old_label_repair/summary.csv` reproduces the prompt's stated `[0,1]` AP
values within rounding (three seeds):

| Cond | AP_old_cum | AP_new_cum | AP_all_cum | AP_old_S | AP_old_M | AP_old_L | F_fixed |
|---|---|---|---|---|---|---|---|
| A | 0.0003 | 0.4305 | 0.2139 | 0.0000 | 0.0000 | 0.0006 | 0.4815 |
| B | 0.0573 | 0.4276 | 0.2402 | 0.0117 | 0.0391 | 0.1591 | 0.4246 |
| C | 0.4366 | 0.4241 | 0.4280 | 0.2787 | 0.5051 | 0.5949 | 0.0452 |
| D | 0.4260 | 0.4236 | 0.4227 | 0.2525 | 0.4889 | 0.5955 | 0.0558 |
| J | 0.4829 | 0.4152 | 0.4477 | 0.3300 | 0.5471 | 0.6508 | -0.0010 |

Confirms: C recovers ~90% of joint old AP; D ≈ C (replay redundant after repair);
small-object residual gap to J is the largest. These are context only; every new
metric is recomputed from checkpoints/evaluators.

--------------------------------------------------------------------------------
## 4. Implementation to reuse (mapped read-only)

`src/old_label_repair/` (all reused; extended for rolling teacher without breaking
40+40 behavior):

| Module | Role | Key constants |
|---|---|---|
| `teacher.py` | frozen-teacher cfg build + offline inference + `candidates.jsonl`/`manifest.json`; `TeacherCache` w/ content hash | `CANDIDATE_FLOOR=0.05`, `NMS_IOU=0.60`, prompts **40 old classes only** |
| `calibration.py` | per-class `tau_pos`/`tau_ignore`; global pooled fallback | match IoU 0.50, pos-prec 0.90, ign-prec 0.50, min-support 20, strict `floor<=tau_ignore<tau_pos` (no epsilon) |
| `label_repair_core.py` | per-image repair; three-way classify; GT precedence | `CURRENT_GT_IOU=0.50`, dedup IoU 0.95 |
| `label_repair_head.py` | `YOLOWorldHeadLabelRepair`: masks **negative** cls loss at ignore priors only; box/DFL unchanged; byte-identical to base when no ignore boxes | flags `online_teacher=False`, `confidence_weighted_loss=False` |
| `label_repair_transform.py` | `OldObjectLabelRepair` transform inserted after `LoadAnnotations`, before geometry | pseudo→GT (`ignore_flag=False`), ignore→GT (`ignore_flag=True`) |
| `data_pipeline.py` | `label_repair_collate` + `YOLOWDetDataPreprocessorLR` forward `ignore_bboxes_labels` | |
| `fixed_eval.py` | build immutable `val_old/new/all_fixed.json` + manifest; determinism verify | COCO S/M/L thresholds |
| `gradient_diagnostics.py` | **v1** source-decomposed loss + `torch.autograd.grad` probes; param groups `neck_p3/p4/p5`, `cls_head`, `box_dfl_head`, ...; `_ModeGuard` (no optimizer step, RNG restore) | reconstruction check vs head total |
| `method_audit_ext.py` | config+runtime audit; forbids KD/teacher/distill/CPR/... ; head must be `YOLOWorldHead[LabelRepair]`; CLIP text 0 trainable | |
| `checks.py` | placeholder scan; label-repair invariants | |

Training driver: `tools/old_label_repair/run_stage_lr.py` (C/D via **mmengine
`Runner.from_cfg` + `EpochBasedTrainLoop`**), `tools/old_label_repair/run_joint.py`
(J via `IterBasedTrainLoop`). Orchestrated by
`scripts/old_label_repair/master_pipeline.sh`. Base model config
`configs/yoloworld_s_yolo12s_coco.py` (auto-generated by `scripts/gen_configs.py`).

Evaluation: mmengine `Runner.test()` + `mmdet.CocoMetric` for detections, then
`src/object_crop_replay/metrics.py` (pycocotools `COCOeval`) for per-category AP /
AP50/75 / S-M-L.

Reusable safety/pipeline utilities (OCR): `project_env.sh`, `path_guard.{py,sh}`,
`setup_venv.sh`, `gpu_smoke_test.py`, `gpu_status.py`, `iod_integrity.py`,
`one_batch_smoke.py`, `status_util.py`, and the detached launcher family
(`master_pipeline.sh`, `launch_detached.sh`, `status.sh`, `stop.sh`,
`tail_logs.sh`, `resume_detached.sh`).

--------------------------------------------------------------------------------
## 5. MATERIAL FINDING — backbone is NOT frozen after stage 0

The prompt states (Section 2) that "the previous report states that the YOLOv12s
backbone is frozen after stage 0" and instructs to **verify from machine-readable
configs and preserve it across all matched new conditions.**

Verification (machine-readable, completed C run):

- `runs/old_label_repair/master_20260723_220743/runs/C_seed0_stage1/method_audit.json`:
  `total_params=80,479,064`, `trainable_params=11,602,840`, `text_model_trainable_params=0`.
- `.../C_seed0_stage1/resolved_config.py`: the vision backbone
  (`UltralyticsYOLOBackbone`) has **no `freeze_stages`** set (default `-1` = nothing
  frozen; see `adapters/ultralytics_backbone.py::_freeze_stages`). Only the CLIP
  text encoder is frozen (`frozen_modules=['all']`) and given `lr_mult=0.01` via
  `paramwise_cfg`.

**Conclusion:** in the completed 40+40 experiment the YOLOv12s **vision backbone is
trainable** (its ~M params are part of the 11.6M trainable set alongside neck+head);
only the **CLIP text encoder** is frozen. The "backbone frozen after stage 0" belief
in the prompt is **not** what the completed configs do.

**Resolution (no user question needed — the prompt itself dictates it):** "verify …
and preserve it across all matched new conditions" + "Do not silently change any
control." Therefore the new `MS-A/MS-C/MS-J` conditions will **preserve the actual
completed setting** (vision backbone trainable, CLIP text frozen, `lr_mult=0.01` on
text), identical across all matched conditions. Introducing backbone freezing would
be an unauthorized control change and would break comparability with the completed
40+40 C/D/J. This discrepancy is recorded here and in
`checkpoint_exposure_and_reuse.md`; the gradient-diagnostics `late_backbone` group is
an attribution label, not a freeze policy.

--------------------------------------------------------------------------------
## 6. Initialization exposure (carried forward)

Per `docs/old_label_repair/checkpoint_exposure_manifest.md`: the YOLOv12s image
backbone is initialized from `data/weights/yolo12s.pt` (Ultralytics **COCO-80
detection** pretraining; sha256 `e915c2c4…f58`, 19,006,455 B). CLIP text encoder from
`data/weights/clip-vit-base-patch32` (WIT, frozen). Neck + head random-init then
stage-0 trained.

=> This experiment is a **controlled COCO-pretrained continual-adaptation** study,
NOT leakage-free standard CIOD. Exposure is identical across all matched new
conditions. No alternative (no-COCO-detection) init is available offline; none is
fabricated.

--------------------------------------------------------------------------------
## 7. Non-modification guarantees

- No file inside either completed master run tree is written, renamed, moved, or
  deleted. New parsing/checksums only read.
- `YOLO_IOD_ROOT` pre-task integrity snapshot: `artifacts/multistage_gradient_audit/iod_baseline.json`
  (via `scripts/object_crop_replay/iod_integrity.py snapshot`). yolo_iod nested git:
  repo `YOLO-IOD`, branch `master`, HEAD `7fc06dd06f3d719fe05e517e7fcfdb6c19719a20`,
  with a **pre-existing** dirty file (`M yolo_world/models/detectors/yolo_iod.py`) that
  predates this task and is left untouched. Post-task verification will re-run
  `iod_integrity.py verify` against this baseline.
- The 40+40 behavior remains unchanged: new multi-stage work uses a new protocol name
  (`loco_coco_40_20_20`), new config/module/run namespaces, and the existing
  `label_repair` code paths are reused unmodified (extensions are additive and
  disabled by default).
