#!/usr/bin/env bash
# =====================================================================
# launch_detached.sh -- launch the master pipeline detached from Cursor
# (Sections 25, 26).  Launcher priority: tmux -> setsid+nohup -> nohup.
#
#   bash launch_detached.sh [<master-run-dir>]
#
# Prints the master-run dir and identity, then verifies detachment.
# =====================================================================
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"

TS="$(date +%Y%m%d_%H%M%S)"
MASTER="${1:-$PROJECT_ROOT/runs/object_crop_replay/master_${TS}}"
MASTER="$(cd "$(dirname "$MASTER")" 2>/dev/null && pwd -P)/$(basename "$MASTER")" 2>/dev/null || MASTER="$MASTER"
ocr_guard_path "$MASTER" || { echo "unsafe master dir: $MASTER" >&2; exit 1; }
mkdir -p "$MASTER"
MASTER="$(cd "$MASTER" && pwd -P)"

LAUNCHER_LOG="$MASTER/launcher.log"
MP="$_SELF_DIR/master_pipeline.sh"
echo "bash $MP $MASTER" > "$MASTER/launch_command.txt"

echo "[launch] master-run-dir: $MASTER"

# ---- refuse duplicate live run --------------------------------------
if [ -f "$MASTER/master.pid" ]; then
    oldpid="$(cat "$MASTER/master.pid" 2>/dev/null || echo)"
    if [ -n "$oldpid" ] && kill -0 "$oldpid" 2>/dev/null; then
        echo "[launch] a master pipeline (pid $oldpid) is already running for this dir" >&2
        exit 1
    fi
fi

METHOD=""
if command -v tmux >/dev/null 2>&1; then
    METHOD="tmux"
elif command -v setsid >/dev/null 2>&1; then
    METHOD="setsid"
else
    METHOD="nohup"
fi
echo "$METHOD" > "$MASTER/launch_method.txt"
echo "[launch] method: $METHOD"

cd "$PROJECT_ROOT"
if [ "$METHOD" = "tmux" ]; then
    export TMUX_TMPDIR="$PROJECT_ROOT/.local_runtime/tmux"
    mkdir -p "$TMUX_TMPDIR"
    SESSION="object-replay-${TS}"
    echo "$SESSION" > "$MASTER/tmux_session.txt"
    tmux new-session -d -s "$SESSION" \
        "exec bash '$MP' '$MASTER' >> '$LAUNCHER_LOG' 2>&1"
    sleep 2
    PANE_PID="$(tmux list-panes -t "$SESSION" -F '#{pane_pid}' 2>/dev/null | head -1 || true)"
    echo "$PANE_PID" > "$MASTER/launcher.pid"
    echo "[launch] tmux session=$SESSION pane_pid=$PANE_PID"
elif [ "$METHOD" = "setsid" ]; then
    setsid nohup bash -c "exec bash '$MP' '$MASTER'" >> "$LAUNCHER_LOG" 2>&1 < /dev/null &
    LPID=$!
    echo "$LPID" > "$MASTER/launcher.pid"
    ( ps -o pgid= -p "$LPID" 2>/dev/null | tr -d ' ' ) > "$MASTER/launcher.pgid" || true
    ( ps -o sid=  -p "$LPID" 2>/dev/null | tr -d ' ' ) > "$MASTER/launcher.sid" || true
    echo "[launch] setsid launcher pid=$LPID"
else
    nohup bash "$MP" "$MASTER" >> "$LAUNCHER_LOG" 2>&1 < /dev/null &
    echo $! > "$MASTER/launcher.pid"
fi

# ---- detachment verification (Section 26) ---------------------------
echo "[launch] verifying detachment (waiting 20s)..."
sleep 20
OK=1
alive() { local p="$1"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null; }

MPID="$(cat "$MASTER/master.pid" 2>/dev/null || echo)"
if alive "$MPID"; then echo "[verify] master pid $MPID ALIVE"; else
    # tmux pane may host bash whose child is master; check status file freshness instead
    echo "[verify] master.pid not directly alive yet; checking status file"; fi

if [ -s "$LAUNCHER_LOG" ]; then echo "[verify] launcher.log is growing ($(wc -l < "$LAUNCHER_LOG") lines)"; else echo "[verify] launcher.log empty"; OK=0; fi
if [ -f "$MASTER/master_status.json" ]; then
    echo "[verify] master_status.json present:"; "$OCR_VENV_DIR/bin/python" "$_SELF_DIR/status_util.py" get "$MASTER/master_status.json" overall_status 2>/dev/null || true
else echo "[verify] master_status.json missing"; OK=0; fi

if [ "$METHOD" = "tmux" ]; then
    if tmux has-session -t "$(cat "$MASTER/tmux_session.txt")" 2>/dev/null; then
        echo "[verify] tmux session alive:"; tmux list-panes -t "$(cat "$MASTER/tmux_session.txt")" -F '#{pane_pid} #{pane_current_command}' 2>/dev/null
    else echo "[verify] tmux session missing"; OK=0; fi
else
    if alive "$MPID"; then ps -o pid,ppid,pgid,sid,tty,stat,etime,cmd -p "$MPID" 2>/dev/null || true; fi
fi

echo "[launch] MASTER=$MASTER"
echo "[launch] verification_ok=$OK"
[ "$OK" -eq 1 ] || { echo "[launch] WARNING: verification incomplete" >&2; exit 2; }
