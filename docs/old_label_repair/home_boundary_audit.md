# Home-directory write-boundary audit (Section 1.1)

Living record proving every intentional write stays inside `HOME_REAL`, inside
`PROJECT_ROOT`, and never inside `YOLO_IOD_ROOT`. Updated at task start, before
detached launch, and at pipeline completion.

--------------------------------------------------------------------------------
## Resolved boundary (verified 2026-07-23)

| Name | Path | Check |
|---|---|---|
| `HOME_REAL` | `/home/huanghai` | valid dir |
| `PROJECT_ROOT` | `/home/huanghai/yolo_world_test` | inside `HOME_REAL` ✓ |
| `YOLO_IOD_ROOT` | `/home/huanghai/cv_proj/yolo_iod` | inside `HOME_REAL` ✓, distinct ✓, not nested ✓ |

`scripts/object_crop_replay/project_env.sh` re-resolves these CWD-independently
and aborts if any check fails; every new label-repair script sources it and
`path_guard.sh` first. `path_guard.py::assert_safe_write_path` rejects: empty /
root / too-shallow paths, paths outside `HOME_REAL`, paths inside
`YOLO_IOD_ROOT`, unresolved parents, traversal, and symlinks escaping `HOME_REAL`.

## Cache / temp redirection (Section 1.2)
`project_env.sh` pins `TMPDIR/TMP/TEMP`, `PYTHONPYCACHEPREFIX`, all `XDG_*`,
`PIP_CACHE_DIR`, `TORCH_HOME`, `HF_HOME/HF_DATASETS_CACHE/TRANSFORMERS_CACHE`,
`MPLCONFIGDIR`, `TORCH_EXTENSIONS_DIR`, `TRITON_CACHE_DIR`,
`TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `NUMBA_CACHE_DIR`,
`WANDB_DIR/CACHE/CONFIG`, `TMUX_TMPDIR` — all under `PROJECT_ROOT`; and
`WANDB_MODE=offline`, `WANDB_DISABLED=true`, `CUDA_VISIBLE_DEVICES=0`,
`PYTHONUNBUFFERED=1`. `XDG_RUNTIME_DIR` is chmod 700. pytest runs with
`--basetemp="$PROJECT_ROOT/.cache/pytest"`.

## Writable roots for this task (all inside PROJECT_ROOT)
`data/continual_protocols/loco_coco_40_40/fixed_evaluation/`,
`data/old_label_repair/`, `artifacts/old_label_repair*`, `configs/continual/`,
`docs/old_label_repair/`, `results/old_label_repair/`, `runs/old_label_repair/`,
`scripts/old_label_repair/`, `src/old_label_repair/`, `tools/old_label_repair/`,
`tests/old_label_repair/`, and the venv `.venv-object-crop-replay/`.

## Read-only-outside-HOME reads permitted (Section 1.1)
GPU/driver info (`nvidia-smi`), OS/CPU/mem/disk info, executable lookup, reading
system libraries, and reading the source dataset. Source COCO annotations under
`PROJECT_ROOT/data/coco` are read-only inputs (never modified).

## YOLO_IOD_ROOT integrity (Section 1.4)
Pre-task baseline snapshot: `docs/old_label_repair/iod_baseline_snapshot.json`
(172,924 files, ~90 GB tree, nested git repo `YOLO-IOD`). An equivalent baseline
already exists at `artifacts/yolo_iod_integrity/baseline.json` (used by the
pipeline's Phase-2/final verification via `iod_integrity.py verify`). Verified
unchanged at: task start (this snapshot). Re-verified before launch and at
completion — see `iod_integrity_*.txt` in the master run's `environment/`.

## Blocked / attempted external writes
None. (Any future attempt is logged here and in the run's
`home_boundary_manifest.json`.)

## Detached launch record
Detached full run launched 2026-07-23: master run
`runs/old_label_repair/master_20260723_220743` (tmux session
`old-label-repair-20260723_220743`, master pid 2725403, PGID/SID 2725403).
Verified in the process env: `CUDA_VISIBLE_DEVICES=0`,
`PROJECT_ROOT=/home/huanghai/yolo_world_test`, project-local `TMPDIR`.
`YOLO_IOD_ROOT` verified UNCHANGED at launch. All writes confined to the master
run directory and other `PROJECT_ROOT` subdirs; no write outside `HOME_REAL`.
`SAFE_TO_CLOSE_CURSOR.txt` created only after all Section-19 criteria passed.
(An earlier launch `master_20260723_212315` failed at Phase 3 on a pycocotools
`loadRes` subset assertion in the cumulative old/new sub-eval; fixed by filtering
detections to each GT image set, validated at full scale, then relaunched.)
