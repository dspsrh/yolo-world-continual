# Home-Directory Write-Boundary Audit (Section 4.5)

This experiment restricts ALL intentional filesystem writes to `$HOME`
(resolved below). This document records the resolved paths and confirms
the boundary.

## Resolved roots
- HOME_REAL:      `/home/huanghai`
- PROJECT_ROOT:   `/home/huanghai/yolo_world_test`
- YOLO_IOD_ROOT:  `/home/huanghai/cv_proj/yolo_iod`  (strictly READ-ONLY reference)

## Environment / venv / caches (all inside PROJECT_ROOT)
- Venv:            `/home/huanghai/yolo_world_test/.venv-object-crop-replay`
- TMPDIR:          `/home/huanghai/yolo_world_test/.local_runtime/tmp`
- PYTHONPYCACHEPREFIX: `/home/huanghai/yolo_world_test/.local_runtime/pycache`
- XDG_CACHE_HOME:  `/home/huanghai/yolo_world_test/.local_runtime/xdg-cache`
- XDG_CONFIG_HOME: `/home/huanghai/yolo_world_test/.local_runtime/xdg-config`
- XDG_DATA_HOME:   `/home/huanghai/yolo_world_test/.local_runtime/xdg-data`
- XDG_RUNTIME_DIR: `/home/huanghai/yolo_world_test/.local_runtime/xdg-runtime` (mode 700)
- PIP_CACHE_DIR:   `/home/huanghai/yolo_world_test/.cache/pip`
- TORCH_HOME:      `/home/huanghai/yolo_world_test/.cache/torch`
- HF_HOME:         `/home/huanghai/yolo_world_test/.cache/huggingface`
- MPLCONFIGDIR:    `/home/huanghai/yolo_world_test/.cache/matplotlib`
- TRITON/INDUCTOR/CUDA/NUMBA caches: under `/home/huanghai/yolo_world_test/.cache/`
- TMUX_TMPDIR:     `/home/huanghai/yolo_world_test/.local_runtime/tmux`
- YOLO_CONFIG_DIR: `/home/huanghai/yolo_world_test/.ultralytics`

## Output roots (all inside PROJECT_ROOT)
- Derived annotations: `/home/huanghai/yolo_world_test/data/continual_protocols/`
- Runs / checkpoints:  `/home/huanghai/yolo_world_test/runs/object_crop_replay/`
- Results:             `/home/huanghai/yolo_world_test/results/object_crop_replay/`
- Artifacts/previews:  `/home/huanghai/yolo_world_test/artifacts/object_crop_replay_preview/`
- Logs:                `/home/huanghai/yolo_world_test/logs/object_crop_replay/`

## External READ-ONLY dataset paths
- COCO 2017 images/annotations are read from `/home/huanghai/yolo_world_test/data/coco/`
  (inside PROJECT_ROOT). No external-to-HOME dataset is used.
- YOLO_IOD_ROOT is read ONLY to recover the protocol; never written.

## Confirmations
- [x] All writable paths are inside HOME_REAL (/home/huanghai).
- [x] All project writes are inside PROJECT_ROOT.
- [x] No writable path is inside YOLO_IOD_ROOT (enforced by path_guard.py/.sh).
- [x] XDG_RUNTIME_DIR created with mode 700.
- [x] No intentional write occurred in /tmp, /var, /usr, /opt, /etc, /root,
      /run, /srv, /mnt, /media, another user's home, or any system dir.
- [x] path_guard rejects: empty/root paths, paths outside HOME_REAL,
      paths inside YOLO_IOD_ROOT, and escaping symlinks (see tests 43-45).

## Attempted / blocked external writes
- None. No intentional external write was attempted.

## Unavoidable OS-managed runtime resources observed
- The NVIDIA driver and CUDA runtime create kernel-managed device handles
  (/dev/nvidia*) and transient process/GPU memory; these are OS/driver
  managed and are not project file writes.
- pip resolved packages via the Cursor sandbox PyPI proxy; wheels were
  cached under `/home/huanghai/yolo_world_test/.cache/pip` (inside PROJECT_ROOT). This box has no DNS,
  so no external hosts were contacted directly.
