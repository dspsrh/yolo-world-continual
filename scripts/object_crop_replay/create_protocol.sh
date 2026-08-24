#!/usr/bin/env bash
# create_protocol.sh -- generate + validate the incremental split (Section 9.1).
set -euo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"
ocr_activate_venv

PROTO="${1:-$PROJECT_ROOT/configs/continual/protocols/loco_coco_40_40.yaml}"
OUT="${2:-$PROJECT_ROOT/data/continual_protocols/loco_coco_40_40}"
ocr_guard_path "$OUT"
echo "[create_protocol] dry-run"
python "$PROJECT_ROOT/tools/continual/create_incremental_split.py" --protocol "$PROTO" --out "$OUT" --dry-run
echo "[create_protocol] generate"
python "$PROJECT_ROOT/tools/continual/create_incremental_split.py" --protocol "$PROTO" --out "$OUT"
echo "[create_protocol] validate"
python "$PROJECT_ROOT/tools/continual/create_incremental_split.py" --protocol "$PROTO" --out "$OUT" --validate
echo "[create_protocol] done -> $OUT"
