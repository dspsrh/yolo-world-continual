#!/usr/bin/env bash
# =====================================================================
# resume_detached.sh <master-run-dir> -- resume the SAME multistage-gradient-audit
# run after a stop/failure (Section 17). The master pipeline is idempotent:
# completed/validated phases are skipped, evaluation re-runs without retraining,
# completed valid checkpoints are never overwritten, and an incomplete/invalid
# checkpoint is never promoted to a rolling teacher.
# =====================================================================
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/../object_crop_replay/project_env.sh"
MASTER="${1:?usage: resume_detached.sh <master-run-dir>}"
MASTER="$(cd "$MASTER" && pwd -P)"
[ -d "$MASTER" ] || { echo "no such master-run-dir: $MASTER" >&2; exit 1; }

MPID="$(cat "$MASTER/master.pid" 2>/dev/null || echo)"
if [ -n "$MPID" ] && kill -0 "$MPID" 2>/dev/null; then
    cmd="$(tr '\0' ' ' < /proc/$MPID/cmdline 2>/dev/null || echo)"
    case "$cmd" in
        *master_pipeline.sh*"$MASTER"*)
            echo "[resume] pipeline already running (pid $MPID) for this dir; nothing to do."
            exit 0 ;;
    esac
fi
echo "[resume] relaunching detached for existing run dir: $MASTER"
exec bash "$_SELF_DIR/launch_detached.sh" "$MASTER"
