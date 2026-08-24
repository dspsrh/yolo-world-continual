#!/usr/bin/env bash
# =====================================================================
# stop.sh <master-run-dir> -- stop ONLY the recorded multistage-gradient-audit
# pipeline process/session, with identity verification (Section 17). Never broad
# kills; SIGKILL only after a documented timeout.
# =====================================================================
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/../object_crop_replay/project_env.sh"
MASTER="${1:?usage: stop.sh <master-run-dir>}"
MASTER="$(cd "$MASTER" && pwd -P)"

verify_identity() {   # <pid> -> 0 if it is OUR master for THIS run dir
    local pid="$1"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || return 1
    local cmd; cmd="$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null || echo)"
    case "$cmd" in
        *multistage_gradient_audit/master_pipeline.sh*"$MASTER"*) return 0 ;;
        *master_pipeline.sh*"$MASTER"*) return 0 ;;
        *) return 1 ;;
    esac
}

TIMEOUT=60
MPID="$(cat "$MASTER/master.pid" 2>/dev/null || echo)"

if [ -f "$MASTER/tmux_session.txt" ] && command -v tmux >/dev/null 2>&1; then
    SESSION="$(cat "$MASTER/tmux_session.txt")"
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "[stop] tmux session=$SESSION"
        if verify_identity "$MPID"; then
            echo "[stop] SIGTERM -> master pid $MPID (graceful)"
            kill -TERM "$MPID" 2>/dev/null || true
            for _ in $(seq 1 "$TIMEOUT"); do kill -0 "$MPID" 2>/dev/null || break; sleep 1; done
        else
            echo "[stop] WARNING: master pid identity not verified; not signalling pid directly"
        fi
        echo "[stop] killing tmux session $SESSION"
        tmux kill-session -t "$SESSION" 2>/dev/null || true
        echo "[stop] done"; exit 0
    fi
    echo "[stop] tmux session $SESSION not running"
fi

if verify_identity "$MPID"; then
    PGID="$(ps -o pgid= -p "$MPID" 2>/dev/null | tr -d ' ')"
    echo "[stop] verified master pid=$MPID pgid=$PGID; SIGTERM -> process group"
    kill -TERM -- "-$PGID" 2>/dev/null || kill -TERM "$MPID" 2>/dev/null || true
    for _ in $(seq 1 "$TIMEOUT"); do kill -0 "$MPID" 2>/dev/null || break; sleep 1; done
    if kill -0 "$MPID" 2>/dev/null; then
        echo "[stop] still alive after ${TIMEOUT}s; SIGKILL -> process group"
        kill -KILL -- "-$PGID" 2>/dev/null || kill -KILL "$MPID" 2>/dev/null || true
    fi
    echo "[stop] done"
else
    echo "[stop] no verified running master for $MASTER (pid=$MPID). Nothing to stop." >&2
    exit 1
fi
