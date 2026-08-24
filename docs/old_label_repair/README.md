# Old-object label repair × object-crop replay (2×2 factorial)

Next publication-oriented experiment in the YOLO-World (YOLOv12s backbone)
catastrophic-forgetting project. It adds **frozen-teacher old-object label repair**
(conditions C/D) on top of the completed **object-crop replay** (conditions A/B),
freezes a **publication-controlled fixed evaluation**, collects **branch/scale
gradient diagnostics** (no optimization change), and (when valid) a matched
**joint upper bound J**.

Research question: *does old-object label repair recover old objects that
object-crop replay misses, and are label repair and crop replay complementary?*

Factorial (per seed 0/1/2; interaction `I = D − B − C + A`):

| ID | crop replay | label repair |
|---|---|---|
| A | no | no |
| B | yes | no |
| C | no | yes |
| D | yes | yes |
| J | joint 80-class upper bound | — |

## Documents
- `repository_and_ocr_audit.md` — Phase-0 audit of the repo + completed OCR run.
- `checkpoint_exposure_manifest.md` — component/checkpoint provenance + SHA-256,
  initialization-exposure classification (COCO-pretrained continual-adaptation pilot).
- `home_boundary_audit.md` — write-boundary + `YOLO_IOD_ROOT` integrity.
- `fixed_evaluation_protocol.md` — Phase-1 fixed old/new/all eval sets + prompt modes.
- `threshold_calibration.md` — Phase-3 leakage-free teacher-threshold calibration.
- `execution_status_and_plan.md` — **what is implemented/validated vs remaining**,
  with the concrete design for the remaining phases. Read this first when resuming.

## Hard rules (inherited, non-negotiable)
All intentional writes stay inside `HOME_REAL=/home/huanghai`, inside
`PROJECT_ROOT=/home/huanghai/yolo_world_test`; nothing is written inside
`YOLO_IOD_ROOT=/home/huanghai/cv_proj/yolo_iod` (read-only). Single A100
(`CUDA_VISIBLE_DEVICES=0`), Python `venv` only, no system changes. Every script
sources `scripts/object_crop_replay/project_env.sh` + `path_guard.sh`.

## Code layout (new; OCR assets reused, never overwritten)
- `src/old_label_repair/` — `fixed_eval.py`, `label_repair_core.py`,
  `calibration.py` (pure logic, unit-tested).
- `tools/old_label_repair/` — `evaluate_fixed.py` (Phase-1 runner; GPU-validated).
- `tests/old_label_repair/` — unit tests (30 passing).
- `data/continual_protocols/loco_coco_40_40/fixed_evaluation/` — frozen eval sets.
