# Execution status & remaining plan

Honest status of the label-repair × object-crop-replay experiment. Read this first
when resuming. Legend: [x] done+validated, [~] partial, [ ] not started.

Last updated: 2026-07-23.

================================================================================
## DONE & VALIDATED THIS SESSION
================================================================================

### Inspection (Phase 0 discovery)
- [x] Resolved `HOME_REAL=/home/huanghai`, `PROJECT_ROOT=/home/huanghai/yolo_world_test`,
      `YOLO_IOD_ROOT=/home/huanghai/cv_proj/yolo_iod`; boundary checks pass.
- [x] Git state recorded (branch `exp/minimal-object-crop-replay`, commit
      `43714ad…`; OCR deliverable untracked → preserve, do not commit).
- [x] Completed OCR run `runs/object_crop_replay/master_20260721_034448/`
      confirmed complete (exit 0, phase 10, 3 seeds). Headline numbers verified
      against per-seed `metrics.json`.
- [x] Deep code map: model/head/loss (`YOLOWorldHead.loss_by_feat`,
      `BatchTaskAlignedAssigner`, **no objectness branch**, cls over all priors with
      soft TAL targets, box/DFL on positives), data flow (`bboxes_labels [N,6]`),
      augmentation order + OCR insertion point, protocol/split/replay/metrics.
- [x] LoCo protocol verified against read-only yolo_iod (`g_40_40`, seed 42,
      mutual exclusion, cumulative val). Project keeps original COCO ids; ordering
      nuance does not affect old/new membership or metrics.

### Preflight
- [x] Venv `.venv-object-crop-replay` (py3.10.12, torch2.1.0+cu121, cuDNN8902)
      belongs to PROJECT_ROOT.
- [x] A100 GPU smoke passed (CUDA op, backward, full train step, optimizer update,
      single device, no dist) — `scripts/object_crop_replay/gpu_smoke_test.py`.
- [x] Disk ~545 GB free. Path guard validated. `project_env.sh` cache redirection ok.
- [x] `YOLO_IOD_ROOT` baseline snapshot taken and re-verified UNCHANGED.

### Phase 0 docs
- [x] `repository_and_ocr_audit.md`, `checkpoint_exposure_manifest.md`
      (9 OCR checkpoints SHA-256'd; init = COCO-pretrained continual-adaptation
      pilot), `home_boundary_audit.md`.

### Phase 1 — fixed evaluation
- [x] `src/old_label_repair/fixed_eval.py` — deterministic builder.
- [x] Generated `val_{old,new,all}_fixed.json` + manifest; determinism verified;
      annotation counts match yolo_iod reference.
- [x] `tools/old_label_repair/evaluate_fixed.py` — old_only + cumulative runner;
      **GPU-smoke-validated** end-to-end; per-category AP matches mmengine COCOeval.

### Phase 3 — calibration logic
- [x] `src/old_label_repair/calibration.py` — one-to-one match @0.50, precision-
      target selection, 20-support rule + pooled fallback, strict ordering (no
      epsilon), blocking on failure. Unit-tested.

### Phase 2 — frozen-teacher pseudo-label cache  [x IMPLEMENTED + GPU-SMOKED]
- [x] `src/old_label_repair/teacher.py` + `tools/old_label_repair/build_teacher_cache.py`.
      Frozen (trainable=0), eval, 40-old prompt, floor 0.05, class-aware NMS 0.60,
      raw-coord candidates, full manifest, `TeacherCache` reader w/ content-hash
      integrity. GPU smoke: deterministic (identical hash across re-runs),
      reader content_ok=True, correct sample candidates. Full 3-seed cache = pipeline job.

### Phase 3 — threshold calibration  [x IMPLEMENTED + GPU-SMOKED]
- [x] `tools/old_label_repair/calibrate_thresholds.py` wires teacher(val) -> one-to-one
      match -> `calibration.calibrate` -> frozen threshold file (+curves, held-out
      quality, leakage proof, locked sha256). GPU smoke (150 val imgs): ok=True,
      strict ordering holds, global fallback for under-supported classes, held-out
      pseudo precision 0.89. Full calibration on all 3862 val imgs = pipeline job.

### Phase 4 — label-repair core logic
- [x] `src/old_label_repair/label_repair_core.py` — three-way assignment
      (pseudo/ignore/background), current-GT precedence @0.50, clip+validate,
      dedup, source ids, `ignore_mask_for_priors`. Unit-tested.

### Phase 4 — mmyolo INTEGRATION  [x IMPLEMENTED + GPU-SMOKED]
- [x] `src/old_label_repair/label_repair_transform.py` — `OldObjectLabelRepair`
      transform: attaches pseudo (normal gt) + ignore (ignore_flag=True) in raw
      coords, current-GT precedence, rectangle masks for mask-refine alignment.
- [x] `src/old_label_repair/data_pipeline.py` — `label_repair_collate` +
      `YOLOWDetDataPreprocessorLR` thread ignore boxes to the head.
- [x] `src/old_label_repair/label_repair_head.py` — `YOLOWorldHeadLabelRepair`:
      ignore-aware loss (masks ONLY negative cls at ignore priors; positives win;
      reconstructs base loss when no ignore boxes). box/DFL untouched.
- [x] `src/old_label_repair/method_audit_ext.py` — allows offline teacher cache +
      LR head/transform; forbids online teacher/KD/etc. Config+runtime audits.
- [x] one-batch C smoke (GPU): new GT(50)+pseudo+ignore coexist, ignore-masking
      fires (671 neg priors masked), finite loss/grads.

### C/D DRIVER  [x IMPLEMENTED + GPU-SMOKED]
- [x] `tools/old_label_repair/run_stage_lr.py` — builds C/D config (LR head +
      collate + preprocessor + transform in every pre_transform incl. mosaic;
      D adds ObjectCropReplay). Full 1-epoch C AND D training smokes pass with
      mosaic ON: checkpoints saved, method audit config+runtime violations = [],
      trainable=11,602,840 (== A/B), replay+LR both present for D.

### Section 12 — GRADIENT DIAGNOSTICS  [x IMPLEMENTED + GPU-SMOKED]
- [x] `src/old_label_repair/gradient_diagnostics.py` — source-decomposed loss
      (L_new/L_pseudo/L_replay/L_background) reconstructs base total to **1.9e-6**;
      autograd.grad probes (no step, no BN/optim/RNG mutation via _ModeGuard);
      param groups (late backbone / neck P3-P5 approx / cls / box+DFL; NO objectness);
      structured null for absent sources; deterministic letterbox probe builder.
- [x] `tools/old_label_repair/run_gradient_diagnostics.py` + CSV/JSON. GPU smoke on
      the C checkpoint passed (recon ok, cosines/norms/conflicts computed).

### Section 10 — CONFIGS + CHECKS  [x IMPLEMENTED + TESTED]
- [x] `configs/continual/yolov12s_world_label_repair.yaml` (C),
      `…object_replay_label_repair.yaml` (D), `…joint_upper_bound.yaml` (J) with
      real runtime-consumed fields (label_repair block); C/D differ only in replay.
- [x] `src/old_label_repair/checks.py` — placeholder scan (no unresolved
      TODO/FIXME/REPLACE_ME/<...> in configs+code) + label_repair invariant asserts.

### Section 13 — OFFLINE MISSING-LABEL DIAGNOSTICS  [x IMPLEMENTED + SMOKED]
- [x] `tools/old_label_repair/offline_missing_label_diag.py` (CPU): classifies the
      74,110 hidden old objects on stage-1 train imgs as recovered_pseudo / ignore /
      background / teacher_miss; leakage audit PASSES (stage-1 train split has 0
      old-class anns; training code never references the hidden ann path).

### Tests
- [x] `tests/old_label_repair/` — 61 tests passing (fixed-eval determinism/subset;
      calibration rules; label-repair 3-way/precedence/clipping/ignore; transform
      attach/precedence/disabled/blocked; method-audit allow/forbid; driver
      pipeline-insertion helpers incl. mosaic recursion + no-double-insert).

### Section 11 (J) + Section 20 (aggregation) + Section 18 (PIPELINE)  [x IMPLEMENTED + SMOKED]
- [x] `tools/old_label_repair/run_joint.py` (J: matched step budget, honest labelling).
- [x] `tools/old_label_repair/aggregate_results.py` (§20): summary/summary_by_seed/
      factorial_interactions/efficiency CSVs + comparison.md + plots; I = D-B-C+A.
- [x] `tools/old_label_repair/generate_label_repair_previews.py` (§9): previews +
      programmatic validation JSON.
- [x] `scripts/old_label_repair/{master_pipeline,launch_detached,status,stop,
      resume_detached,tail_logs}.sh` (§18) reusing OCR safety/env utilities.
- [x] FULL 11-phase pipeline **end-to-end smoke PASSED** (OLR_SMOKE, seed 0, tiny
      split): phases 0-11 completed, all A/B/C/D/J produced fixed-eval metrics,
      aggregation wrote results, method audits clean, previews all valid,
      YOLO_IOD_ROOT unchanged.
- [x] Real-run Phase-3 full-scale eval bug FIXED: pycocotools loadRes requires
      dets ⊆ GT images; cumulative old/new sub-evals now filter dets to each GT
      image set (validated). (Smoke had skipped sub-evals under --max-images.)

================================================================================
## REMAINING (NOT YET FULLY VALIDATED AT FULL SCALE)
================================================================================
- Full-scale (non-smoke) validation of C/D 20-epoch training, J matched budget,
  and full diagnostics -- these were smoke-validated with tiny data; the detached
  pipeline runs them at full scale (idempotent/resumable; fix+resume on any
  full-data issue).
- Paired bootstrap CIs over fixed-eval images (currently seed-level mean+/-std).
- Count-normalized gradient view (currently raw training-weighted).
- Remaining Section-14 tests (loss-reconstruction unit test at scale, resume test).
The detached master pipeline MUST NOT be launched, and `SAFE_TO_CLOSE_CURSOR.txt`
MUST NOT be created, until every item below is implemented and its smoke test
passes (prompt Sections 14, 18, 19).

### Phase 1 execution (runnable now; belongs in pipeline)
- [ ] Re-evaluate all A/B stage-0 + finals (3 seeds × {old_only, cumulative}) with
      `evaluate_fixed.py`; aggregate `F_fixed`, `competition_gap`, old S/M/L. Reuse
      existing A/B checkpoints (do NOT retrain).

### Phase 2 — frozen-teacher pseudo-label cache  [ ]
Design: `tools/old_label_repair/build_teacher_cache.py` +
`src/old_label_repair/teacher.py`.
- Build the eval model from `stage0_seed{s}/epoch_20.pth`; freeze all params;
  eval mode; TTA off; prompt = 40 old (`coco_class_texts_stage0.json`).
- Run once per RAW stage-1 training image (`instances_train_stage1.json` images),
  candidate_floor 0.05, class-aware NMS iou 0.60, boxes in raw-image xyxy.
- Cache per `data/old_label_repair/loco_coco_40_40/seed_<s>/` with the full schema
  (image id/path id, w/h, xyxy, class name + original + internal + cumulative id,
  score, teacher ckpt sha256 + config checksum, prompt order, preprocessing/resize
  meta, NMS cfg, floor, schema version, creation cmd/env/seed/timestamp, per-image
  + global checksums). Deterministic; re-run ⇒ identical (excluding timestamps).
- Reuse YOLO-World `predict()`; keep raw-image coordinates (undo preprocessing).
- Tests: teacher frozen + eval; old-40-only prompt; floor+NMS; schema/reload/
  checksum/determinism; corrupt-item loud failure.

### Phase 3 execution (wire calibration)  [ ]
- `tools/old_label_repair/calibrate_thresholds.py`: teacher preds on fixed stage-0
  val (`val_old_fixed.json`) vs old GT → `calibration.calibrate` → frozen threshold
  file + curves + held-out precision/recall report + locked sha256. Prove stage-1
  hidden annotations unreadable by calibration code.

### Phase 4 integration — transform + ignore-aware source-decomposed loss  [ ]
This is the hardest integration. Design:
- **Transform** `src/old_label_repair/label_repair_transform.py` (mmyolo TRANSFORM),
  inserted EARLY (right after `LoadAnnotations`, before Mosaic) so pseudo/ignore
  boxes attach in RAW coords and undergo identical geometry as current GT. Pseudo
  boxes append to `gt_bboxes`/`gt_bboxes_labels` (ignore_flag=False). Ignore boxes +
  per-box source id need a parallel path that survives mmyolo geometric transforms.
  APPROACH: subclass the specific mmyolo transforms used (MultiModalMosaic,
  YOLOv5RandomAffine, YOLOv5MultiModalMixUp, RandomFlip) OR register extra keys
  (`gt_ignore_bboxes`, `gt_source`) that are transformed alongside `gt_bboxes`
  using the same `HorizontalBoxes` ops and the same valid-index subselection.
  Validate with ≥50 previews (Section 9) flagging invalid geometry / lost boxes /
  ignore-positive collisions.
- **Collate**: extend `yolow_collate` (or a label-repair collate) to thread source
  ids + ignore boxes into the training batch dict alongside `bboxes_labels`.
- **Head** `src/old_label_repair/decomposed_head.py` = `YOLOWorldHead` subclass
  overriding `loss_by_feat`:
    * re-run assigner to obtain `assigned_gt_idxs`; map each positive prior → GT →
      source (new_gt / pseudo_old / replay_old) for L_new / L_pseudo / L_replay.
    * IGNORE: build prior-point mask from transformed ignore boxes; remove ONLY
      negative classification elements there; positive supervision always wins.
    * reconstruct the identical total loss within tolerance (test:
      L_orig ≈ L_new+L_pseudo+L_replay+L_background); training uses the exact total.
- **Method audit ext** `src/old_label_repair/method_audit_ext.py`: allow the frozen
  cached teacher (offline; no runtime teacher module) + ignore/pseudo transform;
  keep forbidding online teacher / KD / CPR / IKS / ERD / GDA / pseudo-refresh /
  gradient correction. Emit `method_audit.json` per run.

### Section 10 — configs  [ ]
Only AFTER the runtime consumes the keys (no fake keys):
`configs/continual/yolov12s_world_label_repair.yaml` (C),
`…object_replay_label_repair.yaml` (D), `…joint_upper_bound.yaml` (J), with the
`label_repair:` block (candidate_floor 0.05, nms_iou 0.60, precision targets
0.90/0.50, min 20, positive_loss_weight 1.0, confidence_weighted_loss false,
online_teacher false, refresh_cache_during_training false). Placeholder scan.

### Extend training driver  [ ]
`tools/old_label_repair/run_stage_lr.py` (or extend `run_stage.py`) for C/D/J:
inject the label-repair transform + cache/threshold paths + decomposed head; A/B/C/D
identical except the two factorial switches; runtime method audit; equal optimizer
steps.

### Section 12 — gradient diagnostics (no correction)  [ ]
`src/old_label_repair/gradient_diagnostics.py`: 8 fixed size-stratified probe
batches/seed; probes at epoch 0/5/10/19 via `torch.autograd.grad` (no step, no
buffer/optim/EMA/RNG mutation, restore modes); param groups = late backbone
(`backbone.image_model.backbone_layers.{4..8}`), neck P3/P4/P5 (approx — shared
graph, documented), cls head (`cls_preds`+`cls_contrasts`), box/DFL
(`reg_preds`; NO separate objectness/dfl group); pairs cos(g_new,g_pseudo),
cos(g_new,g_replay), cos(g_pseudo,g_replay), cos(g_background,g_pseudo+g_replay);
count-normalized + raw-weighted; structured null when a source is absent; CSV/JSON
+ heatmaps.

### Section 13 — offline missing-label diagnostics  [ ]
`tools/old_label_repair/offline_missing_label_diag.py`: physically separate from
the training dataloader; asserts training code cannot import hidden-complete
annotation paths; measures recovered/ignored/background hidden old objects,
precision/recall by class + S/M/L, teacher miss rate, contradictory-background
fraction A/B vs C/D. Label outputs "offline diagnostic only".

### Section 11 — matched joint upper bound J  [ ]
80-class joint training; same init policy; optimizer-step budget matched to the sum
of sequential stage budgets; label J consistently as continual-adaptation (not a
leakage-free oracle). Block with evidence if 80-class annotations can't be assembled
without violating LoCo rules.

### Section 14 — remaining tests + smoke  [ ]
Boundary (no writes outside HOME), yolo_iod unchanged, A/B unchanged, cache/geometry/
loss-reconstruction/diagnostics/method-audit tests, one-batch CUDA C/D smoke, short
C/D training smoke, fixed-eval smoke, previews validation, resume, placeholder scan
(target ~50 items from Section 14).

### Section 18 — detached master pipeline  [ ]
`scripts/old_label_repair/`: `master_pipeline.sh` (idempotent phases 0–11),
`launch_detached.sh` (tmux → setsid+nohup), `status.sh`, `tail_logs.sh`, `stop.sh`
(SIGTERM only to verified pgid/session), `resume_detached.sh`, watchdog +
`gpu_monitor.csv`, `master_status.json`/`phase_history.jsonl`/`state/`. Model on the
validated OCR pipeline. Disk plan; duplicate-run guard; ≥15s post-launch
verification.

### Section 20 — aggregation + plots + Section 22 docs  [ ]
`results/old_label_repair/` CSVs + `comparison.md` + plots; paired bootstrap CIs;
factorial interaction table; remaining docs (`pseudo_label_cache.md`,
`label_repair_implementation.md`, `gradient_diagnostics.md`, `experiment_protocol.md`,
`master_pipeline.md`, `running_detached.md`, `results.md`, `troubleshooting.md`,
`method_origin_and_scope.md`).

================================================================================
## KEY DESIGN DECISIONS ALREADY FIXED (do not re-derive)
================================================================================
- Reuse the EXACT project protocol + generated split under
  `data/continual_protocols/loco_coco_40_40/` (keeps C/D comparable to A/B).
- Teacher = each seed's `stage0_seed{s}/epoch_20.pth`, prompted with the 40 old
  classes only; teacher inference is OFFLINE (cache on disk) so no runtime teacher
  module exists → runtime method audit stays clean.
- Fixed old set (`val_old_fixed.json`, 22810 anns) is used for BOTH stage-0 and
  final AP_old, and IS the Phase-3 calibration set.
- Pseudo-positive weight = 1.0; ignore masks negative cls only (never a regression
  target); current GT precedence at IoU ≥ 0.50; no confidence-weighted loss.
- Head has NO objectness branch → no objectness param/loss group.
- Neck P3/P4/P5 are a shared graph → per-stride grouping is approximate (documented).
