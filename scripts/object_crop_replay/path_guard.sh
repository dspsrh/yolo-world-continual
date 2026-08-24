#!/usr/bin/env bash
# =====================================================================
# path_guard.sh  --  shell helpers for the home-directory write boundary
# (Section 4.2).  Source this AFTER project_env.sh.
#
# Provides:
#   ocr_guard_path <path>        -> exit/return nonzero if unsafe to write
#   ocr_safe_mkdir <path>        -> guard then mkdir -p
#   ocr_require_cmd <name>       -> assert an executable exists
#
# Delegates the actual decision to path_guard.py so shell + python agree.
# =====================================================================

_OCR_PG_SELF="${BASH_SOURCE[0]:-$0}"
_OCR_PG_DIR="$(cd "$(dirname "$_OCR_PG_SELF")" >/dev/null 2>&1 && pwd -P)"
OCR_PATH_GUARD_PY="$_OCR_PG_DIR/path_guard.py"
export OCR_PATH_GUARD_PY

# Pick a python that exists even before the venv is built.
_ocr_python() {
    if [ -n "${OCR_VENV_DIR:-}" ] && [ -x "$OCR_VENV_DIR/bin/python" ]; then
        echo "$OCR_VENV_DIR/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        command -v python3
    else
        command -v python
    fi
}

# ocr_guard_path <path> : returns 0 if safe, nonzero (and prints) otherwise.
ocr_guard_path() {
    local target="$1"
    if [ -z "$target" ]; then
        echo "[path_guard] refusing empty path" >&2
        return 3
    fi
    local py
    py="$(_ocr_python)"
    HOME_REAL="${HOME_REAL:-$(realpath "$HOME")}" \
    YOLO_IOD_ROOT="${YOLO_IOD_ROOT:-}" \
        "$py" "$OCR_PATH_GUARD_PY" --check-only "$target" >/dev/null
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "[path_guard] UNSAFE write target refused: $target" >&2
    fi
    return $rc
}

# ocr_safe_mkdir <path> : guard then create the directory.
ocr_safe_mkdir() {
    local target="$1"
    ocr_guard_path "$target" || return $?
    mkdir -p "$target"
}

# ocr_require_cmd <name> : assert executable is available.
ocr_require_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "[path_guard] required command not found: $1" >&2
        return 1
    fi
}

# Fail loudly if sourced without project_env.sh having run.
if [ -z "${PROJECT_ROOT:-}" ] || [ -z "${HOME_REAL:-}" ]; then
    echo "[path_guard] WARNING: source project_env.sh before path_guard.sh" >&2
fi
