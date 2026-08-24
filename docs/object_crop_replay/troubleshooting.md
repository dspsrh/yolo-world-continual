# Troubleshooting

## Environment
- **`ensurepip is not available`** — the system `python3` lacks
  `python3-venv`. `setup_venv.sh` handles this via `python3 -m venv
  --without-pip` + offline bootstrap from `scripts/bootstrap/*.whl`.
- **`No module named 'pkg_resources'`** — setuptools ≥81 removed it; we pin
  `setuptools==80.10.2` (torch 2.1.0 needs it). Re-run `setup_venv.sh`.
- **pip cannot resolve `pypi.org` (DNS error)** — this box has **no DNS**. Run
  pip via the Cursor sandbox proxy (default sandbox), **not** with full/raw
  network. `setup_venv.sh` is designed for this.
- **`No module named 'prettytable'`/other mmyolo dep** — add to
  `requirements-object-crop-replay.txt` and re-run `setup_venv.sh`.

## GPU
- **`nvidia-smi` fails / CUDA unavailable inside the Cursor sandbox** — GPU
  device access is blocked in the sandbox; the detached pipeline runs **outside**
  it and has GPU access. For interactive checks use elevated permissions.
- **GPU occupancy preflight blocks launch** — another process holds memory;
  `status.sh`/`gpu_status.py` report it. It is **not** killed; free the GPU or
  explicitly validate sufficiency.
- **`grad_norm: inf` early in training** — normal AMP dynamic-scaler warmup;
  the loss stays finite and the scaler recovers within a few iterations.

## Pipeline
- **A phase fails** — the pipeline marks `failed` with `last_error`; fix the
  cause and `resume_detached.sh` (completed phases are skipped).
- **Low disk** — the watchdog stops safely (`stalled`) below 5 GB free;
  `disk_space_plan.md` documents the estimate/threshold.
- **Stop/resume** — see `running_detached.md`. Stop is identity-verified;
  resume is idempotent and preserves checkpoints/logs.

## Safety
- **Refusing a write path** — `path_guard` blocks writes outside `$HOME`,
  inside `YOLO_IOD_ROOT`, or via escaping symlinks. This is intentional.
- **YOLO_IOD_ROOT changed** — investigate immediately; the pipeline aborts.
  Compare with `iod_integrity.py verify --full`.
