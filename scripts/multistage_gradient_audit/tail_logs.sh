#!/usr/bin/env bash
# tail_logs.sh <master-run-dir> -- follow the multistage-gradient-audit logs.
set -uo pipefail
MASTER="${1:?usage: tail_logs.sh <master-run-dir>}"
LOG="$MASTER/pipeline.log"
[ -f "$LOG" ] || LOG="$MASTER/launcher.log"
echo "[tail] following $LOG (Ctrl-C to stop; pipeline keeps running)"
exec tail -n 50 -F "$LOG"
