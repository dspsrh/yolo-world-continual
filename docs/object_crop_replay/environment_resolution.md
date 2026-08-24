# Environment Resolution (recorded)

- Resolved venv sys.prefix: `/home/huanghai/yolo_world_test/.venv-object-crop-replay`
- Python: `Python 3.10.12`
- PyTorch: `2.1.0+cu121`  (bundled CUDA runtime: `12.1`, cuDNN `8902`)
- GPU: `n/a`
- mmcv/mmengine/mmdet: `2.1.0 0.10.6 3.3.0`
- transformers/ultralytics: `4.36.2 8.4.60`

## PyTorch source
- torch/torchvision from PyPI (cu121 wheels); `nvidia-*-cu12` 12.1.x bundled runtime.
- mmcv 2.1.0 from local wheel `data/weights/wheels/mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl`.
## Package indexes / caches
- PyPI via the Cursor sandbox proxy (no DNS on host). pip cache: `/home/huanghai/yolo_world_test/.cache/pip` (seeded from project `.pipcache`).
## Editable installs
- mmyolo (`third_party/mmyolo`) and yolo_world (`yw_src`) imported via PYTHONPATH (not pip-installed).
## Source-repository commits
- PROJECT_ROOT branch `exp/minimal-object-crop-replay` @ `43714ad`; base main @ 43714ad.
- yolo_iod nested repo YOLO-IOD @ 7fc06dd (read-only).

## Exact installed packages
See `requirements-object-crop-replay.lock.txt` (88 packages).
