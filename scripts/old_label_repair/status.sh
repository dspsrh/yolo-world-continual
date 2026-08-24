#!/usr/bin/env bash
# status.sh <master-run-dir> -- label-repair pipeline health (Section 18).
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
_OCR_DIR="$_SELF_DIR/../object_crop_replay"
source "$_OCR_DIR/project_env.sh"
MASTER="${1:?usage: status.sh <master-run-dir>}"
PY="$OCR_VENV_DIR/bin/python"
ST="$MASTER/master_status.json"

echo "==================== OLD-LABEL-REPAIR STATUS ===================="
echo "master-run-dir: $MASTER"
[ -f "$ST" ] && "$PY" "$_OCR_DIR/status_util.py" get "$ST" 2>/dev/null || echo "(no master_status.json yet)"

echo "----------------------------------------------------------------"
MPID="$(cat "$MASTER/master.pid" 2>/dev/null || echo)"
if [ -n "$MPID" ] && kill -0 "$MPID" 2>/dev/null; then
    echo "process: master pid=$MPID ALIVE"
    ps -o pid,ppid,pgid,sid,tty,stat,etime,cmd -p "$MPID" 2>/dev/null || true
else
    echo "process: master pid=$MPID NOT running"
fi
if [ -f "$MASTER/tmux_session.txt" ]; then
    S="$(cat "$MASTER/tmux_session.txt")"
    if command -v tmux >/dev/null 2>&1 && tmux has-session -t "$S" 2>/dev/null; then
        echo "tmux: session $S ALIVE"
        tmux list-panes -t "$S" -F '  pane_pid=#{pane_pid} cmd=#{pane_current_command}' 2>/dev/null || true
    else echo "tmux: session $S not found"; fi
fi

echo "----------------------------------------------------------------"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "GPU:"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
fi
echo "disk (PROJECT_ROOT): $(df -Ph "$PROJECT_ROOT" | awk 'NR==2{print $4" free of "$2}')"

echo "----------------------------------------------------------------"
echo "phase history (last 12):"
tail -n 12 "$MASTER/phase_history.jsonl" 2>/dev/null || echo "(none)"

echo "----------------------------------------------------------------"
echo "boundary: HOME_REAL=$HOME_REAL"
if [ -f "$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json" ]; then
    "$PY" "$_OCR_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
        --baseline "$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json" 2>&1 | tail -1
fi
echo "----------------------------------------------------------------"
echo "last 30 log lines:"
tail -n 30 "$MASTER/pipeline.log" 2>/dev/null || echo "(no pipeline.log yet)"
echo "================================================================"
