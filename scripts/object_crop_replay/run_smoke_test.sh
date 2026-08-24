#!/usr/bin/env bash
# =====================================================================
# run_smoke_test.sh  --  fast end-to-end smoke validation (Section 19).
#
# On a TINY subset it runs: split subset -> replay memory -> one-batch GPU
# checks -> stage-0 train+eval -> stage-1 no-replay train+eval -> build
# replay memory -> stage-1 replay train+eval -> preview validation.
# Verifies checkpoints/metrics exist and both conditions run.  Uses AMP
# (the real precision) for the actual Runner.train() calls.
#
# Usage: bash run_smoke_test.sh [<smoke_root>]
# =====================================================================
set -euo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"
ocr_activate_venv

PROTO="$PROJECT_ROOT/configs/continual/protocols/loco_coco_40_40.yaml"
FULL_SPLIT="$PROJECT_ROOT/data/continual_protocols/loco_coco_40_40"
SMOKE="${1:-$PROJECT_ROOT/runs/object_crop_replay/_smoke}"
SPLIT="$SMOKE/split"
REPLAY_CFG="$PROJECT_ROOT/configs/continual/yolov12s_world_object_replay.yaml"
ocr_safe_mkdir "$SMOKE"

E=2; CM=1; BS=8; CKPT=1   # tiny schedule

run() { echo "+ $*"; "$@"; }

echo "==== [smoke] 1/8 subset split ===="
run python "$PROJECT_ROOT/tools/continual/make_smoke_split.py" \
    --in-dir "$FULL_SPLIT" --out-dir "$SPLIT" --train-images 48 --val-images 32

echo "==== [smoke] 2/8 one-batch GPU checks (both conditions) ===="
run python "$PROJECT_ROOT/tools/continual/build_replay_memory.py" \
    --protocol "$PROTO" --split-dir "$SPLIT" --completed-stage 0 \
    --out "$SMOKE/mem_s0" --budget-mb 5 --seed 0
run python "$_SELF_DIR/one_batch_smoke.py" --protocol "$PROTO" --split-dir "$SPLIT" \
    --stage 1 --condition no_replay --work-dir "$SMOKE/onebatch_noreplay" \
    --seed 0 --batch-size 4 --out "$SMOKE/onebatch_noreplay.json"
run python "$_SELF_DIR/one_batch_smoke.py" --protocol "$PROTO" --split-dir "$SPLIT" \
    --stage 1 --condition replay --replay-memory-dir "$SMOKE/mem_s0" \
    --replay-config "$REPLAY_CFG" --work-dir "$SMOKE/onebatch_replay" \
    --seed 0 --batch-size 4 --out "$SMOKE/onebatch_replay.json"

echo "==== [smoke] 3/8 stage-0 train (no continual mechanism) ===="
run python "$PROJECT_ROOT/tools/continual/run_stage.py" train \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 0 --condition no_replay \
    --seed 0 --work-dir "$SMOKE/s0" --amp \
    --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT"
S0_CKPT="$SMOKE/s0/epoch_${E}.pth"
[ -f "$S0_CKPT" ] || { echo "[smoke] FAIL: no stage-0 ckpt $S0_CKPT"; exit 1; }

echo "==== [smoke] 4/8 stage-0 eval ===="
run python "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 0 --condition no_replay \
    --seed 0 --work-dir "$SMOKE/s0" --eval-checkpoint "$S0_CKPT"

echo "==== [smoke] 5/8 stage-1 NO-REPLAY train+eval ===="
run python "$PROJECT_ROOT/tools/continual/run_stage.py" train \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 1 --condition no_replay \
    --seed 0 --work-dir "$SMOKE/s1_noreplay" --load-from "$S0_CKPT" --amp \
    --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT"
run python "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 1 --condition no_replay \
    --seed 0 --work-dir "$SMOKE/s1_noreplay" --eval-checkpoint "$SMOKE/s1_noreplay/epoch_${E}.pth"

echo "==== [smoke] 6/8 build stage-1 replay memory ===="
run python "$PROJECT_ROOT/tools/continual/build_replay_memory.py" \
    --protocol "$PROTO" --split-dir "$SPLIT" --completed-stage 0 \
    --out "$SMOKE/s1_replay/replay_memory" --budget-mb 5 --seed 0

echo "==== [smoke] 7/8 stage-1 REPLAY train+eval ===="
run python "$PROJECT_ROOT/tools/continual/run_stage.py" train \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 1 --condition replay \
    --seed 0 --work-dir "$SMOKE/s1_replay" --load-from "$S0_CKPT" \
    --replay-memory-dir "$SMOKE/s1_replay/replay_memory" --replay-config "$REPLAY_CFG" --amp \
    --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT"
run python "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
    --protocol "$PROTO" --split-dir "$SPLIT" --stage 1 --condition replay \
    --seed 0 --work-dir "$SMOKE/s1_replay" --eval-checkpoint "$SMOKE/s1_replay/epoch_${E}.pth"

echo "==== [smoke] 8/8 preview validation ===="
run python "$PROJECT_ROOT/tools/continual/generate_replay_previews.py" \
    --protocol "$PROTO" --split-dir "$FULL_SPLIT" --memory-dir "$SMOKE/mem_s0" \
    --stage 1 --out "$SMOKE/previews" --num 12 --replay-config "$REPLAY_CFG" --seed 0

# ---- assertions ----
for f in "$SMOKE/s0/eval_stage0/metrics.json" \
         "$SMOKE/s1_noreplay/eval_stage1/metrics.json" \
         "$SMOKE/s1_replay/eval_stage1/metrics.json" \
         "$SMOKE/s1_replay/replay_statistics.jsonl"; do
    [ -f "$f" ] || { echo "[smoke] FAIL: missing $f"; exit 1; }
done
echo "[smoke] replay stats:"; tail -n 1 "$SMOKE/s1_replay/replay_statistics.jsonl" 2>/dev/null || true
echo "[smoke] ALL SMOKE CHECKS PASSED"
