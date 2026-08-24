#!/usr/bin/env bash
# =====================================================================
# validate_environment.sh  --  environment + single-A100 GPU validation
# (Sections 7 and 7.1).  Writes an environment/ report bundle.
#
# Usage:
#   bash validate_environment.sh [<output_env_dir>]
#
# MUST be run where the GPU is visible (the detached pipeline runs
# outside the Cursor sandbox; interactive checks need elevated perms).
# =====================================================================
set -euo pipefail

_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"

OUT_DIR="${1:-$PROJECT_ROOT/logs/object_crop_replay/env_validation_$(date +%Y%m%d_%H%M%S)}"
ocr_safe_mkdir "$OUT_DIR"

echo "[validate_env] output -> $OUT_DIR"
ocr_activate_venv

# ---- sys.prefix must be the venv ------------------------------------
PREFIX_REAL="$(python -c 'import os,sys;print(os.path.realpath(sys.prefix))')"
if [ "$PREFIX_REAL" != "$(realpath "$OCR_VENV_DIR")" ]; then
    echo "[validate_env] FATAL: sys.prefix=$PREFIX_REAL != $OCR_VENV_DIR" >&2
    exit 1
fi
echo "[validate_env] sys.prefix OK: $PREFIX_REAL"

# ---- environment bundle ---------------------------------------------
python --version                       > "$OUT_DIR/python_version.txt" 2>&1
python -m pip freeze                   > "$OUT_DIR/pip_freeze.txt" 2>&1
uname -a                               > "$OUT_DIR/system_info.txt" 2>&1
{ echo "--- lscpu ---"; lscpu 2>/dev/null; echo "--- free -h ---"; free -h;
  echo "--- df -h PROJECT_ROOT ---"; df -h "$PROJECT_ROOT"; } >> "$OUT_DIR/system_info.txt" 2>&1
{
  echo "HOME_REAL=$HOME_REAL"
  echo "PROJECT_ROOT=$PROJECT_ROOT"
  echo "YOLO_IOD_ROOT=$YOLO_IOD_ROOT"
  echo "OCR_VENV_DIR=$OCR_VENV_DIR"
  echo "TMPDIR=$TMPDIR"
  echo "PIP_CACHE_DIR=$PIP_CACHE_DIR"
  echo "TORCH_HOME=$TORCH_HOME"
  echo "HF_HOME=$HF_HOME"
  echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
  echo "PYTHONPATH=$PYTHONPATH"
} > "$OUT_DIR/environment_variables.txt"

# ---- GPU: nvidia-smi + occupancy preflight (Section 7.1) ------------
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi > "$OUT_DIR/nvidia_smi.txt" 2>&1 || true
    echo "[validate_env] GPU occupancy preflight"
    if python "$_SELF_DIR/gpu_status.py" --check-free --max-other-mb "${OCR_MAX_OTHER_GPU_MB:-2000}" \
            --self-pid "$$" --out "$OUT_DIR/gpu_occupancy.json" > "$OUT_DIR/gpu_occupancy.txt" 2>&1; then
        echo "[validate_env] GPU is free enough."
    else
        echo "[validate_env] BLOCKED: another process occupies the GPU (see gpu_occupancy.json)" >&2
        cat "$OUT_DIR/gpu_occupancy.txt" >&2 || true
        exit 3
    fi
else
    echo "[validate_env] FATAL: nvidia-smi not found" >&2
    exit 1
fi

# ---- GPU smoke test (Section 7 checks 1-14) -------------------------
echo "[validate_env] running gpu_smoke_test.py"
if python "$_SELF_DIR/gpu_smoke_test.py" --out "$OUT_DIR/gpu_test.txt"; then
    echo "[validate_env] GPU smoke test PASSED"
else
    echo "[validate_env] GPU smoke test FAILED (see $OUT_DIR/gpu_test.txt)" >&2
    exit 1
fi

echo "[validate_env] DONE -> $OUT_DIR"
