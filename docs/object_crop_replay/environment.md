# Environment & GPU Setup

## Python venv (local only)
- Created by `scripts/object_crop_replay/setup_venv.sh` at
  `~/yolo_world_test/.venv-object-crop-replay` (Python 3.10.12).
- The system `python3` lacks `ensurepip`/`python3-venv`, so the venv is
  created with `python3 -m venv --without-pip` and pip/setuptools are
  bootstrapped **offline** from `scripts/bootstrap/*.whl`, then the stack is
  installed over the **Cursor sandbox PyPI proxy** (this box has no DNS).
- **No** system Python / sudo / apt / conda / `pip --user` / global pip.
- `setuptools` pinned to **80.10.2** because torch 2.1.0 imports
  `pkg_resources` (removed in setuptools ≥81).

## Deep-learning stack (matches the proven `venv/`)
- torch **2.1.0+cu121**, torchvision **0.16.0+cu121** (PyPI wheels bundle the
  **CUDA 12.1** runtime via `nvidia-*-cu12` 12.1.x — no system CUDA installed).
- mmcv **2.1.0** (local wheel `data/weights/wheels/mmcv-2.1.0-...whl`),
  mmengine **0.10.6**, mmdet **3.3.0**; mmyolo + yolo_world via `PYTHONPATH`.
- transformers 4.36.2, tokenizers 0.15.2, ultralytics 8.4.60, numpy 1.26.4,
  opencv 4.11, pycocotools 2.0.11, albumentations 1.3.1, pytest 8.3.4.
- Exact versions: `requirements-object-crop-replay.lock.txt`.

## Single A100 GPU
- `CUDA_VISIBLE_DEVICES=0` (pinned in `project_env.sh`); no distributed init.
- Validated by `scripts/object_crop_replay/validate_environment.sh` +
  `gpu_smoke_test.py` (14 checks): CUDA available, exactly 1 visible device,
  device is **NVIDIA A100 80GB PCIe**, CUDA tensor op + backward, model
  forward + full train step, optimizer update, finite loss/grads, reasonable
  memory, device-0 only, no process group. Driver 570.211.01, CUDA 12.8.
- **GPU occupancy preflight** (`gpu_status.py --check-free`) blocks the full
  launch if an unrelated process holds substantial memory (reports, never
  kills).
- Precision: **AMP fp16** (the proven recipe), identical in both conditions.

## Caches / temp (all inside PROJECT_ROOT)
See `home_boundary_audit.md`. `project_env.sh` redirects TMPDIR, XDG_*, pip,
torch, HF, matplotlib, triton, inductor, cuda, numba, wandb, tmux caches into
`~/yolo_world_test/.local_runtime` and `~/yolo_world_test/.cache`.
