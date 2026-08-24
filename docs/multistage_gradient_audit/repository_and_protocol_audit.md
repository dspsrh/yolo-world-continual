# Repository + protocol audit (Phase 0)

## PROJECT_ROOT git

- Branch `exp/minimal-object-crop-replay`; HEAD `43714ad972…`.
- Dirty: `README.md` modified; the entire completed-experiment tree is **untracked**
  (see `completed_experiment_audit.md §1`). No git mutation is performed by this task
  (no add/commit/clean/reset/checkout-over-files). A working branch
  `exp/multistage-gradient-audit` may be created only if it does not disturb this
  untracked work; otherwise work proceeds on the current branch and modified files are
  reported. License: GPL-3.0.
- No `AGENTS.md` in `PROJECT_ROOT` (checked).

## YOLO_IOD_ROOT (read-only reference)

- Contains a nested git repo `YOLO-IOD` (branch `master`, HEAD
  `7fc06dd06f3d719fe05e517e7fcfdb6c19719a20`).
- **Pre-existing** dirty state (predates this task, left untouched):
  `M yolo_world/models/detectors/yolo_iod.py`, plus untracked `data/`, `weights/`,
  `work_dirs/`, `change_dist_calc/`, `__pycache__/`. Recorded so post-task verification
  does not misattribute it.
- Pre-task snapshot tool: `scripts/object_crop_replay/iod_integrity.py`
  (baseline → `artifacts/multistage_gradient_audit/iod_baseline.json`).

## Dependency / environment

- venv `.venv-object-crop-replay` (Python 3.10, torch 2.1.0+cu121, CUDA rt 12.1).
- Lock: `requirements-object-crop-replay.lock.txt`. No new dependency is required for
  Phase 0/1. Any future dependency would be installed only inside this venv with an
  updated experiment lock; core torch/CUDA are not changed.

## Protocol audit outcome

The canonical LoCo COCO **40+20+20** three-stage protocol is fully recoverable from
`yolo_iod` (`g_40_20`, seed 42) and was generated with the same validated N-stage
reproducer used for the completed 40+40, then verified and frozen. Details, counts,
disjointness/union/mapping proofs, hidden-old-object counts, and the complete protocol
hash are in `multistage_protocol.md` and the immutable
`data/continual_protocols/loco_coco_40_20_20/protocol_manifest.yaml`.

**No `AskQuestion` was required for the protocol** — an exact, internally consistent
canonical class order and image assignment was recovered, so the Section-5 "stop and
ask rather than invent a split" clause did not trigger.

## Key reused source (inventory)

See `completed_experiment_audit.md §4` for the full module map of
`src/old_label_repair/`, `tools/old_label_repair/`, `scripts/{object_crop_replay,
old_label_repair}/`, and `configs/`.
