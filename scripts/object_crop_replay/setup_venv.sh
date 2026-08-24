#!/usr/bin/env bash
# =====================================================================
# setup_venv.sh  --  create & populate the local Python venv
# `.venv-object-crop-replay` (Section 6).  Idempotent.
#
#   * NEVER touches system Python / no sudo / no conda / no --user.
#   * Installs the proven stack (see requirements-object-crop-replay.txt)
#     with the CUDA-12.1-bundled torch wheel and the vendored local mmcv
#     wheel.
#   * Validates sys.prefix == the venv before every pip command.
#   * Saves exact versions + install log.
# =====================================================================
set -euo pipefail

_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
# shellcheck source=project_env.sh
source "$_SELF_DIR/project_env.sh"
# shellcheck source=path_guard.sh
source "$_SELF_DIR/path_guard.sh"

LOG_DIR="$PROJECT_ROOT/logs/object_crop_replay"
ocr_safe_mkdir "$LOG_DIR"
LOG="$LOG_DIR/setup_venv_$(date +%Y%m%d_%H%M%S).log"

log() { echo "[setup_venv] $*" | tee -a "$LOG"; }

log "PROJECT_ROOT=$PROJECT_ROOT"
log "OCR_VENV_DIR=$OCR_VENV_DIR"
log "PIP_CACHE_DIR=$PIP_CACHE_DIR"

# ---- boundary guard -------------------------------------------------
ocr_guard_path "$OCR_VENV_DIR"

REQ="$PROJECT_ROOT/requirements-object-crop-replay.txt"
LOCK="$PROJECT_ROOT/requirements-object-crop-replay.lock.txt"
MMCV_WHEEL="$PROJECT_ROOT/data/weights/wheels/mmcv-2.1.0-cp310-cp310-manylinux1_x86_64.whl"

# ---- seed pip cache from the existing project cache (offline speed) --
if [ -d "$PROJECT_ROOT/.pipcache/http-v2" ] && [ ! -d "$PIP_CACHE_DIR/http-v2" ]; then
    log "seeding pip cache from .pipcache (this speeds up offline installs)"
    cp -a "$PROJECT_ROOT/.pipcache/http-v2" "$PIP_CACHE_DIR/" 2>>"$LOG" || true
    [ -d "$PROJECT_ROOT/.pipcache/selfcheck" ] && cp -a "$PROJECT_ROOT/.pipcache/selfcheck" "$PIP_CACHE_DIR/" 2>>"$LOG" || true
fi

# ---- venv creation (system python3 lacks ensurepip -> bootstrap pip) -
BOOT="$PROJECT_ROOT/scripts/bootstrap"
PIP_BOOT_WHEEL="$BOOT/pip-26.1.2-py3-none-any.whl"

venv_is_healthy() {
    [ -x "$OCR_VENV_DIR/bin/python" ] && \
        "$OCR_VENV_DIR/bin/python" -m pip --version >/dev/null 2>&1
}

if [ -f "$OCR_VENV_DIR/bin/activate" ] && ! venv_is_healthy; then
    log "existing venv is broken (no working pip); recreating"
    ocr_guard_path "$OCR_VENV_DIR"
    # targeted removal of the single validated venv dir only
    case "$OCR_VENV_DIR" in
        "$PROJECT_ROOT"/.venv-object-crop-replay) rm -rf "$OCR_VENV_DIR" ;;
        *) log "FATAL: refusing to remove unexpected venv path"; exit 1 ;;
    esac
fi

if [ ! -f "$OCR_VENV_DIR/bin/activate" ]; then
    log "creating venv (--without-pip) with $(command -v python3) ($(python3 --version 2>&1))"
    python3 -m venv --without-pip "$OCR_VENV_DIR"
    # shellcheck disable=SC1091
    source "$OCR_VENV_DIR/bin/activate"
    if ! python -m pip --version >/dev/null 2>&1; then
        log "bootstrapping pip + setuptools from $BOOT (fully offline; they vendor their deps)"
        [ -f "$PIP_BOOT_WHEEL" ] || { log "FATAL: missing $PIP_BOOT_WHEEL"; exit 1; }
        # pip + setuptools vendor all their runtime deps, so they install with
        # --no-index (no DNS on this box; PyPI is only reachable via the sandbox
        # proxy).  `wheel` (which needs `packaging`) is installed later over the
        # proxied PyPI together with the main stack.
        python "$PIP_BOOT_WHEEL/pip" install --no-index --find-links "$BOOT" \
            pip setuptools 2>&1 | tee -a "$LOG"
    fi
else
    log "venv already exists and is healthy, reusing"
    # shellcheck disable=SC1091
    source "$OCR_VENV_DIR/bin/activate"
fi

# ---- validate we are inside the venv (Section 6) ---------------------
PREFIX_REAL="$(python -c 'import os,sys; print(os.path.realpath(sys.prefix))')"
VENV_REAL="$(python -c "import os;print(os.path.realpath('$OCR_VENV_DIR'))")"
if [ "$PREFIX_REAL" != "$VENV_REAL" ]; then
    log "FATAL: sys.prefix ($PREFIX_REAL) != venv ($VENV_REAL)"
    exit 1
fi
log "sys.prefix OK: $PREFIX_REAL"

pip_run() {
    log "pip $*"
    python -m pip "$@" 2>&1 | tee -a "$LOG"
    return "${PIPESTATUS[0]}"
}

# ---- installer tooling already provided offline by the bootstrap ----
# (system python lacks ensurepip; pip/setuptools/wheel came from scripts/bootstrap)
python -m pip --version 2>&1 | tee -a "$LOG"

# ---- fast path: everything already importable? ----------------------
if python - <<'PY' 2>/dev/null
import importlib.util as u, sys
mods = ["torch", "torchvision", "mmcv", "mmengine", "mmdet",
        "cv2", "pycocotools", "transformers", "ultralytics",
        "albumentations", "scipy", "pandas", "matplotlib", "yaml", "pytest"]
missing = [m for m in mods if u.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
then
    log "all required modules already present; skipping (re)install"
else
    log "installing dependencies (PyPI reached via the Cursor sandbox proxy)"
    # `wheel` first (needs packaging from PyPI) then torch (bundles CUDA 12.1
    # runtime) so mmcv/mmdet find it.
    pip_run install wheel
    pip_run install "torch==2.1.0" "torchvision==0.16.0" "numpy==1.26.4"
    # mmcv from the vendored local wheel (no OpenMMLab index needed).
    if [ -f "$MMCV_WHEEL" ]; then
        pip_run install "$MMCV_WHEEL"
    else
        log "FATAL: local mmcv wheel not found at $MMCV_WHEEL"
        exit 1
    fi
    # the rest.
    pip_run install -r "$REQ"
fi

# ---- verify the scientific stack imports cleanly --------------------
log "verifying imports"
python - <<'PY' 2>&1 | tee -a "$LOG"
import torch, torchvision, mmcv, mmengine, mmdet, cv2
import transformers, ultralytics, albumentations, pycocotools
import numpy, scipy, pandas, matplotlib, yaml
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("mmcv", mmcv.__version__, "mmengine", mmengine.__version__, "mmdet", mmdet.__version__)
print("transformers", transformers.__version__, "ultralytics", ultralytics.__version__)
print("numpy", numpy.__version__, "opencv", cv2.__version__)
PY

# ---- save exact lock ------------------------------------------------
ocr_guard_path "$LOCK"
python -m pip freeze > "$LOCK"
log "wrote lock file -> $LOCK ($(wc -l < "$LOCK") pkgs)"
log "DONE. log=$LOG"
