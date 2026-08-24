#!/usr/bin/env bash
# =====================================================================
# run_tests.sh  --  run the object-crop-replay unit tests (Section 17)
# with pytest temp files pinned under PROJECT_ROOT (Section 4.3 / test 44).
#
# Usage: bash run_tests.sh [extra pytest args...]
# =====================================================================
set -euo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"
ocr_activate_venv

BASETEMP="$PROJECT_ROOT/.cache/pytest"
ocr_safe_mkdir "$BASETEMP"

cd "$PROJECT_ROOT"
echo "[run_tests] pytest basetemp=$BASETEMP"
python -m pytest tests/object_crop_replay -v -p no:cacheprovider \
    --basetemp="$BASETEMP" "$@"
