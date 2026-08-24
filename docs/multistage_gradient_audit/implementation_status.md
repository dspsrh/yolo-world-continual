# Implementation status (multistage_gradient_audit)

Honest, component-level status. Distinguishes implemented+validated from remaining.
As of 2026-08-21. **SAFE TO CLOSE CURSOR: NO** (no detached launch yet).

## Key architectural finding that shaped the design
Both existing trainers are already **stage-generic** because the YOLO-World head is
text-conditioned (region-text similarity), so cumulative vocab expansion needs no new
parameter surgery:
  * `tools/continual/run_stage.py` (MS-A / fresh stage-0) and
  * `tools/old_label_repair/run_stage_lr.py` (MS-C: takes `--stage`, `--cache-dir`,
    `--thresholds`, `--load-from`)
handle stage 0/1/2 and checkpoint chaining. Multi-stage therefore needed mainly a
**stage-aware rolling teacher/calibration**, **3-stage fixed eval**, **oracle**, and
**Gradient Audit v2**, plus orchestration — not a rewrite of training.

## Implemented + VALIDATED this session (CPU / determinism)

| Component | Files | Validation |
|---|---|---|
| Canonical 40+20+20 protocol (recovered from `g_40_20`, seed 42) | `configs/continual/protocols/loco_coco_40_20_20.yaml`; split under `data/continual_protocols/loco_coco_40_20_20/` | generated + `--validate` determinism OK |
| Immutable protocol freeze + Section-5 proofs | `tools/multistage_gradient_audit/freeze_protocol_manifest.py` → `protocol_manifest.yaml` | `passed:True`; disjoint/union80/bijective/pairwise-disjoint; hash `a6bafcd0…` |
| Stage-0 reuse proof (FRESH required) | `tools/multistage_gradient_audit/init_reuse_audit.py` → `initialization_reuse_audit.json` | class order match, image set differs (75025 vs 76689, ∩68188) |
| 3-stage fixed evaluation (6 sets) | `src/multistage_gradient_audit/fixed_eval_ms.py`, `tools/.../build_fixed_eval_ms.py` | built + determinism OK; subset checks pass |
| Rolling stage-aware teacher (backward-compatible) | `src/old_label_repair/teacher.py` (`old_through_stage`), `tools/.../build_rolling_teacher_cache.py` | regression: default==40+40 40-class; T2→60 |
| Stage-aware calibration (no leakage) | `tools/.../calibrate_thresholds_ms.py` (reuses `calibration.calibrate`) | reuses validated calibrator; leakage proof recorded |
| Oracle teacher-miss + target construction | `src/multistage_gradient_audit/oracle_targets.py` | class-aware miss; ignore/positive precedence tests |
| Hidden-old GT builder (oracle-only, flag-gated) | `tools/.../build_hidden_old_annotations.py` | refuses w/o flag; stage2 = 70,876 boxes == manifest |
| Gradient Audit v2 model-agnostic core | `src/multistage_gradient_audit/gradient_audit_v2_core.py` | functional AdamW == real step (~1e-11 fp64); stateless virtual forward; non-mutation proof |
| Config assertion layer (7 configs, no decorative keys) | `src/multistage_gradient_audit/checks_ms.py` + 7 YAMLs | all validate; negative tests catch replay/oracle/hash/backbone-freeze |
| Completed-artifact + boundary audits | `docs/multistage_gradient_audit/*.md`, `artifacts/.../*.json`, `iod_baseline.json` | IOD verify: UNCHANGED |

Tests: **31 CPU tests passing** (`tests/multistage_gradient_audit/`).

## Added + VALIDATED in the "run both" session

| Component | Files | Validation |
|---|---|---|
| **Gradient Audit v2 YOLO integration** | `src/multistage_gradient_audit/gradient_audit_v2_yolo.py` | **GPU smoke PASSED** on the real model (`gpu_smoke_gradient_audit.py`): P3/P4/P5 strides 8/16/32 verified; age-resolved loss reconstructs the real head total (2.1e-6); functional AdamW == real step (shared-grad); non-mutation proven |
| GPU smoke tool | `tools/multistage_gradient_audit/gpu_smoke_gradient_audit.py` | `overall_ok=True` |
| **Master pipeline (16 phases)** + launch/status/stop/tail/resume | `scripts/multistage_gradient_audit/*.sh` | harness SMOKE-VALIDATED through phase 5 (init→A100→IOD-verify→protocol→init-reuse→31 tests→clean stop); idempotent markers, GPU monitor, watchdog, SIGTERM trap, duplicate guard |

## Added + VALIDATED in the "free disk + proceed" session

| Item | Status |
|---|---|
| **Disk blocker RESOLVED** | freed 9.7 GB of regenerable caches inside `$HOME` only (each path-guard-validated): `yolo_world_test/{.cache,.pipcache,.local_runtime}` + `~/.cache`. 33 -> 42 GB free. `MIN_FREE_GB` lowered to a realistic 25 (full run ~22 GB). |
| **`run_gradient_audit_v2.py`** | GPU-SMOKED: recon 2.4e-7, **real checkpoint AdamW state loaded** (`build_optim_wrapper`), harmful-energy summary, predicted old-loss change |
| **`build_rolling_teacher_cache.py` + `calibrate_thresholds_ms.py`** | GPU-SMOKED (teacher frozen; calibration `ok=True`, held-out precision 0.905) |
| **`evaluate_fixed_ms.py`** | GPU-SMOKED (Runner.test -> COCOeval -> task-group AP) |
| **Fresh stage-0 training** (`run_stage.py` on 40+20+20) | GPU-SMOKED (1 epoch, checkpoint saved) |
| **MS-C label-repair training** (`run_stage_lr.py` T1) | GPU-SMOKED: method audit clean, trainable=11,602,840 (matches completed), 40->60 vocab expansion works |
| **`run_joint_ms.py`, `aggregate_results_ms.py`, `gradient_ap_linkage.py`** | implemented; aggregation robustness tested; joint reuses the validated `run_joint.py` |
| Tests | **56 CPU tests pass** + the real-model GPU smokes above |

## Remaining before a valid detached launch

1. **Oracle training path `run_oracle.py`** — the ONE remaining core scientific
   component: an oracle-only transform (behind `--allow-oracle-diagnostic` + config
   marker) that injects the tested `oracle_targets` teacher-miss regions
   (ignore/positive) with architectural isolation + a runtime open-file audit, and
   the unit test that removing the hidden file leaves valid MS-C unaffected. (The
   teacher-miss geometry + hidden-old builder are done+tested.)
2. **Teacher-aging metrics** (Phase 4 drift) + plots/notebook + remaining docs.
3. **Detached launch** (disk now sufficient; training paths validated) + Section-18
   verification, then `SAFE_TO_CLOSE_CURSOR.txt`. The full three-seed run is GPU-days
   and executes detached.

## Notes / decisions
- Sandbox blocks CUDA (`Error 304`); GPU work must run outside the Cursor sandbox.
- Backbone is trainable (CLIP text frozen) — the completed setting, preserved (see
  `checkpoint_exposure_and_reuse.md`).
- No prohibited method (replay/KD/online-teacher/projection/PEFT/…) is implemented or
  enabled anywhere; Gradient Audit v2 is measurement-only by construction.
