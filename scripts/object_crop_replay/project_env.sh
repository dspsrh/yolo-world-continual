#!/usr/bin/env bash
# =====================================================================
# project_env.sh  --  Central environment for the minimal ABR-inspired
# object-crop replay class-incremental experiment.
#
# EVERY modifying / testing / training / evaluation / plotting /
# protocol / launch / resume / aggregation script MUST `source` this
# file first.  It:
#   * resolves HOME_REAL / PROJECT_ROOT / YOLO_IOD_ROOT (CWD-independent)
#   * validates the home-directory write boundary (Section 4)
#   * redirects ALL caches / temp dirs into PROJECT_ROOT (Section 4.3)
#   * pins the experiment to a single GPU (CUDA_VISIBLE_DEVICES=0)
#
# It is intentionally side-effect-light: it only creates local cache
# directories that live inside PROJECT_ROOT.  It never writes anywhere
# outside HOME_REAL.
# =====================================================================

# ---- resolve this script's own directory (works when sourced) --------
if [ -n "${BASH_SOURCE[0]:-}" ]; then
    _OCR_SELF="${BASH_SOURCE[0]}"
else
    _OCR_SELF="$0"
fi
_OCR_SELF_DIR="$(cd "$(dirname "$_OCR_SELF")" >/dev/null 2>&1 && pwd -P)"

# scripts/object_crop_replay/project_env.sh -> PROJECT_ROOT is two up.
PROJECT_ROOT="$(cd "$_OCR_SELF_DIR/../.." >/dev/null 2>&1 && pwd -P)"
export PROJECT_ROOT

# ---- resolve HOME_REAL ----------------------------------------------
if [ -z "${HOME:-}" ]; then
    echo "[project_env] FATAL: \$HOME is unset." >&2
    return 1 2>/dev/null || exit 1
fi
HOME_REAL="$(realpath "$HOME" 2>/dev/null)"
export HOME_REAL
if [ -z "$HOME_REAL" ] || [ ! -d "$HOME_REAL" ]; then
    echo "[project_env] FATAL: cannot resolve HOME_REAL from HOME=$HOME" >&2
    return 1 2>/dev/null || exit 1
fi

# ---- resolve YOLO_IOD_ROOT (read-only reference repo) ----------------
# Discovered location; validated below.  Overridable via env for safety.
YOLO_IOD_ROOT="${YOLO_IOD_ROOT:-$HOME_REAL/cv_proj/yolo_iod}"
if [ -d "$YOLO_IOD_ROOT" ]; then
    YOLO_IOD_ROOT="$(realpath "$YOLO_IOD_ROOT" 2>/dev/null)"
fi
export YOLO_IOD_ROOT

# ---- boundary validation (Section 4.1) ------------------------------
case "$PROJECT_ROOT/" in
    "$HOME_REAL"/*) : ;;
    *)
        echo "[project_env] FATAL: PROJECT_ROOT ($PROJECT_ROOT) is not inside HOME_REAL ($HOME_REAL)." >&2
        return 1 2>/dev/null || exit 1
        ;;
esac
if [ -n "$YOLO_IOD_ROOT" ] && [ -e "$YOLO_IOD_ROOT" ]; then
    case "$YOLO_IOD_ROOT/" in
        "$HOME_REAL"/*) : ;;
        *)
            echo "[project_env] FATAL: YOLO_IOD_ROOT ($YOLO_IOD_ROOT) is not inside HOME_REAL." >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
    if [ "$PROJECT_ROOT" = "$YOLO_IOD_ROOT" ]; then
        echo "[project_env] FATAL: PROJECT_ROOT equals YOLO_IOD_ROOT." >&2
        return 1 2>/dev/null || exit 1
    fi
    # PROJECT_ROOT must not live inside the read-only reference repo.
    case "$PROJECT_ROOT/" in
        "$YOLO_IOD_ROOT"/*)
            echo "[project_env] FATAL: PROJECT_ROOT is inside YOLO_IOD_ROOT." >&2
            return 1 2>/dev/null || exit 1
            ;;
    esac
fi

# ---- experiment identity --------------------------------------------
export OCR_VENV_NAME=".venv-object-crop-replay"
export OCR_VENV_DIR="$PROJECT_ROOT/$OCR_VENV_NAME"
export OCR_EXP_NAME="object_crop_replay"

# ---- local temp dirs (Section 4.3) ----------------------------------
export TMPDIR="$PROJECT_ROOT/.local_runtime/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

export PYTHONPYCACHEPREFIX="$PROJECT_ROOT/.local_runtime/pycache"

export XDG_CACHE_HOME="$PROJECT_ROOT/.local_runtime/xdg-cache"
export XDG_CONFIG_HOME="$PROJECT_ROOT/.local_runtime/xdg-config"
export XDG_DATA_HOME="$PROJECT_ROOT/.local_runtime/xdg-data"
export XDG_RUNTIME_DIR="$PROJECT_ROOT/.local_runtime/xdg-runtime"

# ---- package / framework caches (Section 4.3) -----------------------
export PIP_CACHE_DIR="$PROJECT_ROOT/.cache/pip"
export TORCH_HOME="$PROJECT_ROOT/.cache/torch"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
export HF_DATASETS_CACHE="$PROJECT_ROOT/.cache/huggingface-datasets"
export TRANSFORMERS_CACHE="$PROJECT_ROOT/.cache/huggingface"
export MPLCONFIGDIR="$PROJECT_ROOT/.cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$PROJECT_ROOT/.cache/torch-extensions"
export TRITON_CACHE_DIR="$PROJECT_ROOT/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="$PROJECT_ROOT/.cache/torchinductor"
export CUDA_CACHE_PATH="$PROJECT_ROOT/.cache/cuda"
export NUMBA_CACHE_DIR="$PROJECT_ROOT/.cache/numba"
export WANDB_DIR="$PROJECT_ROOT/.cache/wandb"
export WANDB_CACHE_DIR="$PROJECT_ROOT/.cache/wandb"
export WANDB_CONFIG_DIR="$PROJECT_ROOT/.local_runtime/xdg-config/wandb"
export WANDB_MODE="offline"
export WANDB_DISABLED="true"
export TMUX_TMPDIR="$PROJECT_ROOT/.local_runtime/tmux"

# ---- HuggingFace / Ultralytics offline (this box has no DNS) --------
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export YOLO_CONFIG_DIR="$PROJECT_ROOT/.ultralytics"
export MPLBACKEND=Agg

# ---- single-GPU pinning (Section 7) ---------------------------------
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

# ---- PYTHONPATH for the vendored YOLO-World + mmyolo stack -----------
# Mirrors scripts/env.sh: yw_src (patched yolo_world) shadows the fork,
# third_party/mmyolo provides base configs + registry, PROJECT_ROOT
# exposes `adapters` and `src`.
_OCR_YW_REPO="$HOME_REAL/cv_proj/yolo_world/YOLO-World"
export PYTHONPATH="$PROJECT_ROOT/yw_src:$PROJECT_ROOT/third_party/mmyolo:$PROJECT_ROOT:$_OCR_YW_REPO:${PYTHONPATH:-}"

# ---- create local dirs (all inside PROJECT_ROOT) --------------------
mkdir -p \
    "$TMPDIR" "$PYTHONPYCACHEPREFIX" \
    "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR" \
    "$PIP_CACHE_DIR" "$TORCH_HOME" "$HF_HOME" "$HF_DATASETS_CACHE" \
    "$MPLCONFIGDIR" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" \
    "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$NUMBA_CACHE_DIR" \
    "$WANDB_DIR" "$WANDB_CONFIG_DIR" "$TMUX_TMPDIR" "$YOLO_CONFIG_DIR" \
    >/dev/null 2>&1 || true
chmod 700 "$XDG_RUNTIME_DIR" >/dev/null 2>&1 || true

# ---- convenience: activate venv if present --------------------------
ocr_activate_venv() {
    if [ -f "$OCR_VENV_DIR/bin/activate" ]; then
        # shellcheck disable=SC1091
        source "$OCR_VENV_DIR/bin/activate"
    else
        echo "[project_env] venv not found at $OCR_VENV_DIR (run setup_venv.sh)." >&2
        return 1
    fi
}

# ---- summary (only when run directly, not when sourced) -------------
if [ "${_OCR_SELF}" = "$0" ]; then
    echo "HOME_REAL=$HOME_REAL"
    echo "PROJECT_ROOT=$PROJECT_ROOT"
    echo "YOLO_IOD_ROOT=$YOLO_IOD_ROOT"
    echo "OCR_VENV_DIR=$OCR_VENV_DIR"
    echo "TMPDIR=$TMPDIR"
    echo "PIP_CACHE_DIR=$PIP_CACHE_DIR"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi
