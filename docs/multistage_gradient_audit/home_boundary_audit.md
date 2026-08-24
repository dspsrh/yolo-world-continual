# Home-boundary audit (Section 1.1–1.4)

All intentional writes for this task remain inside `HOME_REAL` and specifically inside
`PROJECT_ROOT`. No write occurs in `YOLO_IOD_ROOT`, the source dataset, or any system
path.

## Resolved paths

```
HOME_REAL     = /home/huanghai
PROJECT_ROOT  = /home/huanghai/yolo_world_test
YOLO_IOD_ROOT = /home/huanghai/cv_proj/yolo_iod
```

Checks (all pass): both repos inside `HOME_REAL`; different dirs; neither nested in the
other; enforced by `scripts/object_crop_replay/project_env.sh` +
`scripts/object_crop_replay/path_guard.py` (rejects empty/root/shallow/traversal/
symlink-escape/outside-HOME/inside-IOD targets).

## Writable roots used by this task (all under PROJECT_ROOT)

```
configs/continual/protocols/loco_coco_40_20_20.yaml
configs/continual/                     (new multistage + diagnostics configs)
data/continual_protocols/loco_coco_40_20_20/
data/multistage_label_repair/          (rolling caches/thresholds - to be created)
data/gradient_audit/                   (probe manifests - to be created)
tools/multistage_gradient_audit/
scripts/multistage_gradient_audit/     (to be created)
src/multistage_gradient_audit/         (to be created)
tests/multistage_gradient_audit/       (to be created)
runs/multistage_gradient_audit/        (to be created)
results/multistage_gradient_audit/     (to be created)
artifacts/multistage_gradient_audit/
docs/multistage_gradient_audit/
```

Project-local temp/cache environment (from `project_env.sh`): `TMPDIR`, `PYTHONPYCACHEPREFIX`,
all `XDG_*`, `PIP_CACHE_DIR`, `TORCH_HOME`, `HF_*`, `MPLCONFIGDIR`, `TORCH_EXTENSIONS_DIR`,
`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `CUDA_CACHE_PATH`, `NUMBA_CACHE_DIR`,
`WANDB_*` (offline+disabled), `TMUX_TMPDIR` — all inside `PROJECT_ROOT`;
`CUDA_VISIBLE_DEVICES=0`, `XDG_RUNTIME_DIR` mode 700.

## Read-only accesses outside PROJECT_ROOT (permitted)

- `YOLO_IOD_ROOT` (protocol recovery only): `.../script/loco_coco_split.py` parsed via
  side-effect-free `ast` (never executed); git metadata read only. Pre-task integrity
  snapshot: `artifacts/multistage_gradient_audit/iod_baseline.json`.
- GPU/driver/OS info via `nvidia-smi`.

## Attempted/blocked external writes

None. No write to `/tmp`, `/var`, `/usr`, `/opt`, `/etc`, `YOLO_IOD_ROOT`, or the
source dataset was attempted. The COCO source used for the split is
`PROJECT_ROOT/data/coco/annotations/instances_{train,val}2017.json` (inside
PROJECT_ROOT, read-only during split). Post-task, `iod_integrity.py verify` will
re-confirm `YOLO_IOD_ROOT` is byte-for-byte unchanged vs the baseline.
