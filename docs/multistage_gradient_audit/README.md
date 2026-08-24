# Multi-stage rolling-teacher durability + oracle residual-gap + Gradient Audit v2

Experiment namespace: `multistage_gradient_audit`. Builds on the completed Object
Crop Replay and old-label-repair experiments (preserved, immutable) to answer three
falsifiable questions on LoCo COCO `40→60→80`:

1. **Recursive durability** — does frozen-teacher label repair stay near joint training
   when the final-transition teacher was itself trained on repaired labels?
2. **Residual gap** — is the remaining gap to joint caused by teacher-missed old
   objects, or by optimization/representation interference?
3. **Gradient** — do source-/scale-resolved gradient measurements causally predict
   old-class degradation (esp. small objects, older classes)?

This task is **diagnostic**: it implements rolling label repair + oracle attribution +
a non-interventional Gradient Audit v2, and determines which mechanism to build next.
It does **not** implement gradient correction / projection / PEFT / replay / KD.

## Status (updated 2026-08-21)

**Phase 0 (audits) — COMPLETE.** Paths, repo/git/license/deps, environment (A100 +
venv), and completed OCR/OLR artifacts audited; implementation mapped; all completed
checkpoint checksums recorded (immutable). Material finding: the YOLOv12s backbone is
**not** frozen in the completed configs (only CLIP text is) — preserved as the actual
control across new conditions. `YOLO_IOD_ROOT` pre-task integrity snapshot taken.

**Phase 1 (protocol) — COMPLETE + FROZEN.** Canonical `loco_coco_40_20_20` recovered
from `yolo_iod g_40_20` (seed 42), generated with the validated N-stage reproducer,
determinism-validated, and frozen with full Section-5 proofs (disjoint task groups,
80-class union, bijective mapping, pairwise image disjointness, hidden-old-object
counts by transition, complete protocol hash
`a6bafcd0b7f7c7904d315308c0cb9327f1d26aaa908f33625d49cff34ff2f552`).

**Phase 2 (init reuse) — COMPLETE.** Machine-proven `FRESH_STAGE0_REQUIRED`
(`initialization_reuse_audit.json`): T0 class order matches 40+40 but the stage-0
image set differs (75025 vs 76689).

**Phase 3 (rolling teacher) — IMPLEMENTED.** Stage-aware teacher (`teacher.py`
`old_through_stage`, backward-compatible), rolling-cache + stage-aware calibration
CLIs. Training reuses the validated `run_stage_lr.py`/`run_stage.py`. Runs need GPU.

**Phase 4 (fixed eval) — IMPLEMENTED.** 6 immutable 3-stage sets built + determinism
-verified. Teacher-aging/AP metrics await runs.

**Phase 5 (oracle) — CORE IMPLEMENTED.** Teacher-miss geometry + O-IGNORE/O-POSITIVE
target construction + flag-gated hidden-old GT builder (stage2 = 70,876, cross-checks
the manifest). Transform integration + runtime isolation remain (GPU/mmyolo).

**Phase 6 (Gradient Audit v2) — CORE IMPLEMENTED + TESTED.** Model-agnostic core:
functional AdamW == real step (~1e-11), harmful-energy metrics, stateless virtual
forward, non-mutation proof. YOLO feature-hook + loss-decomposition integration
remain (GPU).

**Configs + tests:** 7 scoped configs + validator; **31 CPU tests passing**.

**Detached pipeline + launch + aggregation — NOT STARTED.**

**SAFE TO CLOSE CURSOR: NO** — GPU integration/smoke, the master pipeline, and a
validated detached launch are not complete. See `implementation_status.md`.

## Documents

| File | Contents |
|---|---|
| `completed_experiment_audit.md` | Section-4 audit of OCR/OLR (runs, checksums, results, impl map, backbone finding) |
| `repository_and_protocol_audit.md` | git/license/deps + protocol audit outcome |
| `home_boundary_audit.md` | Section-1.1–1.4 write-boundary audit |
| `multistage_protocol.md` | recovered/frozen 40+20+20 protocol, counts, proofs |
| `checkpoint_exposure_and_reuse.md` | stage-0 reuse decision (fresh required) + exposure + trainable/frozen |

Planned (created as implemented): `fixed_evaluation.md`, `rolling_teacher_label_repair.md`,
`pseudo_label_aging.md`, `oracle_isolation_and_validity.md`, `gradient_audit_v2.md`,
`optimizer_virtual_update.md`, `experiment_protocol.md`, `master_pipeline.md`,
`running_detached.md`, `results.md`, `troubleshooting.md`,
`method_origin_novelty_and_limits.md`.

## Key artifacts already produced

- `configs/continual/protocols/loco_coco_40_20_20.yaml`
- `data/continual_protocols/loco_coco_40_20_20/` (splits + `protocol_manifest.{json,yaml}`)
- `tools/multistage_gradient_audit/freeze_protocol_manifest.py`
- `artifacts/multistage_gradient_audit/completed_checkpoint_checksums.json`
- `artifacts/multistage_gradient_audit/iod_baseline.json`
