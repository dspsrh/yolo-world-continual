#!/usr/bin/env bash
# =====================================================================
# master_pipeline.sh -- single detached entry point for the complete
# minimal ABR-inspired object-crop replay experiment (Sections 23-24, 29).
#
#   bash master_pipeline.sh /abs/path/to/master-run-directory
#
# Runs Phases 0-10 with NO manual intervention.  Idempotent/resumable:
# completed, validated work is skipped.  Maintains master_status.json,
# phase_history.jsonl and state/ markers; runs a GPU monitor + a
# lightweight watchdog; traps SIGTERM/SIGINT to shut down cleanly.
# =====================================================================
set -uo pipefail

_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
source "$_SELF_DIR/project_env.sh"
source "$_SELF_DIR/path_guard.sh"

# ---------------- configuration --------------------------------------
PROTO="$PROJECT_ROOT/configs/continual/protocols/loco_coco_40_40.yaml"
FULL_SPLIT="$PROJECT_ROOT/data/continual_protocols/loco_coco_40_40"
REPLAY_CFG="$PROJECT_ROOT/configs/continual/yolov12s_world_object_replay.yaml"
SEEDS=(0 1 2)
NUM_STAGES=2                 # stage 0 (base) + stage 1 (novel)
E=20; CM=10; BS=16; CKPT=5   # per-stage schedule (recovered)
REPLAY_BUDGET_MB=100
MIN_FREE_GB=60               # disk preflight threshold
FINAL_CKPT="epoch_${E}.pth"
PY="$OCR_VENV_DIR/bin/python"
SU="$_SELF_DIR/status_util.py"

MASTER="${1:?usage: master_pipeline.sh <master-run-dir>}"
MASTER="$(cd "$(dirname "$MASTER")" && pwd -P)/$(basename "$MASTER")"
ocr_guard_path "$MASTER" || { echo "unsafe master dir"; exit 1; }
mkdir -p "$MASTER"/{runs,results,state,environment}

STATUS="$MASTER/master_status.json"
HISTORY="$MASTER/phase_history.jsonl"
MAINLOG="$MASTER/pipeline.log"
GPU_CSV="$MASTER/gpu_monitor.csv"
LOCK="$MASTER/master.lock"

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$MAINLOG"; }
st()  { "$PY" "$SU" set "$STATUS" "$@" >/dev/null 2>&1 || true; }
hist(){ "$PY" "$SU" append-history "$HISTORY" "$@" >/dev/null 2>&1 || true; }
marker() { echo "$(date +%s)" > "$MASTER/state/$1.done"; }
is_done(){ [ -f "$MASTER/state/$1.done" ]; }

# ---------------- duplicate-execution guard --------------------------
if [ -f "$LOCK" ]; then
    old="$(cat "$LOCK" 2>/dev/null || echo)"
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        log "FATAL: another master (pid $old) already running for $MASTER"
        exit 1
    fi
fi
echo "$$" > "$LOCK"

# ---------------- shutdown handling ----------------------------------
GPU_MON_PID=""; WATCHDOG_PID=""; CHILD_PID=""
cleanup() {
    local sig="${1:-EXIT}"
    log "cleanup (signal=$sig)"
    [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
    [ -n "$GPU_MON_PID" ] && kill -TERM "$GPU_MON_PID" 2>/dev/null || true
    [ -n "$WATCHDOG_PID" ] && kill -TERM "$WATCHDOG_PID" 2>/dev/null || true
    rm -f "$LOCK" 2>/dev/null || true
}
on_term() {
    log "SIGTERM/SIGINT received -> stopping"
    st overall_status=stopped last_error="signalled"
    hist event=stopped
    cleanup TERM
    exit 143
}
trap on_term TERM INT
trap 'cleanup EXIT' EXIT

# ---------------- init status ----------------------------------------
st master_run_id="$(basename "$MASTER")" master_pid="$$" \
   process_group_id="$(ps -o pgid= -p $$ | tr -d ' ')" \
   session_id="$(ps -o sid= -p $$ | tr -d ' ')" \
   launch_time="$(date +%Y-%m-%dT%H:%M:%S%z)" \
   overall_status=initializing current_phase=0 \
   home_boundary_valid=true yolo_iod_unchanged=unknown exit_code=null
hist event=launch pid=$$

# ---------------- GPU monitor (Section 29) ---------------------------
start_gpu_monitor() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        ( echo "timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
          nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
              --format=csv,noheader -l 30 ) >> "$GPU_CSV" 2>/dev/null &
        GPU_MON_PID=$!
        echo "$GPU_MON_PID" > "$MASTER/gpu_monitor.pid"
        log "GPU monitor pid=$GPU_MON_PID -> $GPU_CSV"
    fi
}

# ---------------- watchdog (Section 29) ------------------------------
start_watchdog() {
    ( while true; do
        sleep 120
        # disk safety
        local free_gb
        free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
        "$PY" "$SU" set "$STATUS" free_disk_gb="$free_gb" >/dev/null 2>&1 || true
        awk "BEGIN{exit !($free_gb < 5)}" && {
            log "WATCHDOG: free disk ${free_gb}GB < 5GB -> stopping to protect checkpoints"
            "$PY" "$SU" set "$STATUS" overall_status=stalled last_error="low_disk" >/dev/null 2>&1 || true
            kill -TERM "$MASTER_MAIN_PID" 2>/dev/null || true
            break
        }
      done ) &
    WATCHDOG_PID=$!
    echo "$WATCHDOG_PID" > "$MASTER/watchdog.pid"
}

# ---------------- helpers --------------------------------------------
run_child() {   # run a command as a tracked child so traps can kill it
    "$@" &
    CHILD_PID=$!
    wait "$CHILD_PID"
    local rc=$?
    CHILD_PID=""
    return $rc
}

stage_done() {  # <workdir> <eval_stage_idx>
    local wd="$1" si="$2"
    [ -f "$wd/$FINAL_CKPT" ] && [ -f "$wd/eval_stage${si}/metrics.json" ]
}

fail() { log "FATAL: $*"; st overall_status=failed last_error="$*" exit_code=1; hist event=failed detail="$*"; exit 1; }

# ================= PHASE 0: initialization ==========================
phase0() {
    st overall_status=validating current_phase=0
    log "PHASE 0: initialization"
    # resolved roots
    [ -d "$PROJECT_ROOT" ] || fail "PROJECT_ROOT missing"
    [ -d "$YOLO_IOD_ROOT" ] || fail "YOLO_IOD_ROOT missing"
    ocr_guard_path "$MASTER/runs" || fail "master runs path unsafe"
    # git + home-boundary snapshot
    { echo "branch: $(git -C "$PROJECT_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)";
      echo "commit: $(git -C "$PROJECT_ROOT" rev-parse HEAD 2>/dev/null)";
      git -C "$PROJECT_ROOT" status --porcelain 2>/dev/null | head -50; } \
      > "$MASTER/environment/git_status.txt" 2>&1 || true
    git -C "$PROJECT_ROOT" rev-parse HEAD > "$MASTER/environment/git_commit.txt" 2>/dev/null || true
    { echo "HOME_REAL=$HOME_REAL"; echo "PROJECT_ROOT=$PROJECT_ROOT";
      echo "YOLO_IOD_ROOT=$YOLO_IOD_ROOT"; echo "TMPDIR=$TMPDIR";
      echo "VENV=$OCR_VENV_DIR"; } > "$MASTER/home_boundary_manifest.json.txt"
    "$PY" - "$MASTER" <<'PY' 2>/dev/null || true
import json,os,sys
m=sys.argv[1]
json.dump({"HOME_REAL":os.environ["HOME_REAL"],"PROJECT_ROOT":os.environ["PROJECT_ROOT"],
 "YOLO_IOD_ROOT":os.environ["YOLO_IOD_ROOT"],"TMPDIR":os.environ["TMPDIR"],
 "writable_roots":[os.environ["PROJECT_ROOT"]]},
 open(os.path.join(m,"home_boundary_manifest.json"),"w"),indent=2)
PY
    marker phase0; hist event=phase_done phase=0
}

# ================= PHASE 1: environment =============================
phase1() {
    st overall_status=validating current_phase=1
    log "PHASE 1: environment + A100 validation"
    [ -x "$PY" ] || fail "venv python missing ($PY) -- run setup_venv.sh"
    local pref; pref="$("$PY" -c 'import os,sys;print(os.path.realpath(sys.prefix))')"
    [ "$pref" = "$(realpath "$OCR_VENV_DIR")" ] || fail "sys.prefix=$pref != venv"
    bash "$_SELF_DIR/validate_environment.sh" "$MASTER/environment" >> "$MAINLOG" 2>&1 \
        || fail "environment/GPU validation failed (see environment/)"
    marker phase1; hist event=phase_done phase=1
}

# ================= PHASE 2: repo + checkpoint validation ============
phase2() {
    st overall_status=validating current_phase=2
    log "PHASE 2: repo + checkpoint + dataset validation"
    local base="$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json"
    if [ -f "$base" ]; then
        "$PY" "$_SELF_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
            --baseline "$base" --report "$MASTER/environment/iod_integrity_phase2.txt" \
            >> "$MAINLOG" 2>&1 && st yolo_iod_unchanged=true || fail "YOLO_IOD_ROOT changed!"
    fi
    [ -f "$PROJECT_ROOT/artifacts/checkpoint_checksums.json" ] || \
        log "WARN: checkpoint_checksums.json missing"
    [ -f "$PROJECT_ROOT/data/coco/annotations/instances_train2017.json" ] || \
        fail "COCO train annotations missing"
    marker phase2; hist event=phase_done phase=2
}

# ================= PHASE 3: protocol ================================
phase3() {
    st overall_status=validating current_phase=3
    log "PHASE 3: protocol split"
    if [ ! -f "$FULL_SPLIT/instances_train_stage$((NUM_STAGES-1)).json" ]; then
        run_child "$PY" "$PROJECT_ROOT/tools/continual/create_incremental_split.py" \
            --protocol "$PROTO" --out "$FULL_SPLIT" >> "$MAINLOG" 2>&1 \
            || fail "split generation failed"
    else
        log "protocol split already present -> validating"
    fi
    run_child "$PY" "$PROJECT_ROOT/tools/continual/create_incremental_split.py" \
        --protocol "$PROTO" --out "$FULL_SPLIT" --validate >> "$MAINLOG" 2>&1 \
        || fail "protocol validation failed"
    marker phase3; hist event=phase_done phase=3
}

# ================= PHASE 4: tests ===================================
phase4() {
    st overall_status=validating current_phase=4
    log "PHASE 4: unit tests"
    run_child bash "$_SELF_DIR/run_tests.sh" >> "$MASTER/environment/tests.log" 2>&1 \
        || fail "unit tests failed (see environment/tests.log)"
    marker phase4; hist event=phase_done phase=4
}

# ================= PHASE 5: smoke ===================================
phase5() {
    st overall_status=smoke_testing current_phase=5
    log "PHASE 5: smoke validation"
    run_child bash "$_SELF_DIR/run_smoke_test.sh" "$MASTER/smoke" \
        >> "$MASTER/environment/smoke.log" 2>&1 \
        || fail "smoke test failed (see environment/smoke.log)"
    marker phase5; hist event=phase_done phase=5
}

# ================= PHASE 6: disk plan + base stage ==================
disk_plan() {
    local free_gb; free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
    { echo "# Disk space plan"; echo;
      echo "- Filesystem free (PROJECT_ROOT): ${free_gb} GB";
      echo "- Required (venv+caches+splits already on disk; runs+ckpts+eval): ~${MIN_FREE_GB} GB estimate";
      echo "- Seeds: ${#SEEDS[@]}, conditions: 2, stages: ${NUM_STAGES}";
      echo "- Per training run keeps ${CKPT}-epoch interval, max 3 ckpts (~2.4GB/run)";
      echo "- Threshold to launch: ${MIN_FREE_GB} GB"; } > "$MASTER/disk_space_plan.md"
    awk "BEGIN{exit !($free_gb < $MIN_FREE_GB)}" && \
        fail "insufficient disk: ${free_gb}GB < ${MIN_FREE_GB}GB (see disk_space_plan.md)"
    log "disk preflight OK: ${free_gb}GB free"
}

phase6() {
    st overall_status=running current_phase=6 current_stage=0
    log "PHASE 6: disk plan + base stage (stage 0) per seed + replay memory"
    disk_plan
    for s in "${SEEDS[@]}"; do
        st current_seed="$s" current_condition=shared current_stage=0
        local wd="$MASTER/runs/stage0_seed${s}"
        if stage_done "$wd" 0; then log "stage0 seed$s already done"; else
            log "TRAIN stage0 seed$s"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" train \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage 0 \
                --condition no_replay --seed "$s" --work-dir "$wd" --amp \
                --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT" \
                >> "$MAINLOG" 2>&1 || fail "stage0 seed$s train failed"
            [ -f "$wd/$FINAL_CKPT" ] || fail "stage0 seed$s no checkpoint"
            log "EVAL stage0 seed$s"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage 0 \
                --condition no_replay --seed "$s" --work-dir "$wd" \
                --eval-checkpoint "$wd/$FINAL_CKPT" >> "$MAINLOG" 2>&1 \
                || fail "stage0 seed$s eval failed"
        fi
        # build the immutable stage-0 -> stage-1 replay snapshot (per seed)
        local mem="$MASTER/runs/replay_seed${s}_stage1/replay_memory"
        if [ ! -f "$mem/metadata.json" ]; then
            log "BUILD replay memory seed$s (budget ${REPLAY_BUDGET_MB}MB)"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/build_replay_memory.py" \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --completed-stage 0 \
                --out "$mem" --budget-mb "$REPLAY_BUDGET_MB" --seed "$s" \
                >> "$MAINLOG" 2>&1 || fail "replay memory seed$s build failed"
        fi
        st last_completed_seed="$s" last_completed_stage=0
    done
    marker phase6; hist event=phase_done phase=6
}

# ================= PHASE 7: full no-replay ==========================
phase7() {
    st overall_status=running current_phase=7 current_condition=no_replay
    log "PHASE 7: full no-replay runs (stages 1..)"
    for s in "${SEEDS[@]}"; do
        for ((t=1; t<NUM_STAGES; t++)); do
            st current_seed="$s" current_condition=no_replay current_stage="$t"
            local prev; prev=$(prev_ckpt no_replay "$s" "$t")
            local wd="$MASTER/runs/no_replay_seed${s}_stage${t}"
            if stage_done "$wd" "$t"; then log "no_replay seed$s stage$t done"; continue; fi
            log "TRAIN no_replay seed$s stage$t (load $prev)"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" train \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage "$t" \
                --condition no_replay --seed "$s" --work-dir "$wd" --load-from "$prev" --amp \
                --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT" \
                >> "$MAINLOG" 2>&1 || fail "no_replay seed$s stage$t train failed"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage "$t" \
                --condition no_replay --seed "$s" --work-dir "$wd" \
                --eval-checkpoint "$wd/$FINAL_CKPT" >> "$MAINLOG" 2>&1 \
                || fail "no_replay seed$s stage$t eval failed"
            st last_completed_condition=no_replay last_completed_seed="$s" last_completed_stage="$t"
        done
    done
    marker phase7; hist event=phase_done phase=7
}

# ================= PHASE 8: full replay =============================
phase8() {
    st overall_status=running current_phase=8 current_condition=replay
    log "PHASE 8: full replay runs (stages 1..)"
    for s in "${SEEDS[@]}"; do
        for ((t=1; t<NUM_STAGES; t++)); do
            st current_seed="$s" current_condition=replay current_stage="$t"
            local prev; prev=$(prev_ckpt replay "$s" "$t")
            local wd="$MASTER/runs/replay_seed${s}_stage${t}"
            local mem="$wd/replay_memory"
            [ -f "$mem/metadata.json" ] || fail "missing replay memory for seed$s stage$t"
            if stage_done "$wd" "$t"; then log "replay seed$s stage$t done"; continue; fi
            log "TRAIN replay seed$s stage$t (load $prev, mem $mem)"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" train \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage "$t" \
                --condition replay --seed "$s" --work-dir "$wd" --load-from "$prev" \
                --replay-memory-dir "$mem" --replay-config "$REPLAY_CFG" --amp \
                --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CKPT" \
                >> "$MAINLOG" 2>&1 || fail "replay seed$s stage$t train failed"
            run_child "$PY" "$PROJECT_ROOT/tools/continual/run_stage.py" eval \
                --protocol "$PROTO" --split-dir "$FULL_SPLIT" --stage "$t" \
                --condition replay --seed "$s" --work-dir "$wd" \
                --eval-checkpoint "$wd/$FINAL_CKPT" >> "$MAINLOG" 2>&1 \
                || fail "replay seed$s stage$t eval failed"
            # build next immutable snapshot (only if more stages remain)
            if (( t+1 < NUM_STAGES )); then
                local nxt="$MASTER/runs/replay_seed${s}_stage$((t+1))/replay_memory"
                [ -f "$nxt/metadata.json" ] || run_child "$PY" \
                    "$PROJECT_ROOT/tools/continual/build_replay_memory.py" \
                    --protocol "$PROTO" --split-dir "$FULL_SPLIT" --completed-stage "$t" \
                    --out "$nxt" --budget-mb "$REPLAY_BUDGET_MB" --seed "$s" >> "$MAINLOG" 2>&1 \
                    || fail "next replay snapshot build failed"
            fi
            st last_completed_condition=replay last_completed_seed="$s" last_completed_stage="$t"
        done
    done
    marker phase8; hist event=phase_done phase=8
}

prev_ckpt() {   # <condition> <seed> <stage> -> checkpoint to load
    local cond="$1" s="$2" t="$3"
    if (( t == 1 )); then
        echo "$MASTER/runs/stage0_seed${s}/$FINAL_CKPT"
    else
        echo "$MASTER/runs/${cond}_seed${s}_stage$((t-1))/$FINAL_CKPT"
    fi
}

# ================= PHASE 9: final eval ==============================
phase9() {
    st overall_status=evaluating current_phase=9
    log "PHASE 9: final evaluation completeness check"
    local missing=0
    for s in "${SEEDS[@]}"; do
        for cond in no_replay replay; do
            for ((t=1; t<NUM_STAGES; t++)); do
                [ -f "$MASTER/runs/${cond}_seed${s}_stage${t}/eval_stage${t}/metrics.json" ] || missing=$((missing+1))
            done
        done
        [ -f "$MASTER/runs/stage0_seed${s}/eval_stage0/metrics.json" ] || missing=$((missing+1))
    done
    [ "$missing" -eq 0 ] || log "WARN: $missing eval outputs missing"
    marker phase9; hist event=phase_done phase=9
}

# ================= PHASE 10: aggregation ============================
phase10() {
    st overall_status=aggregating current_phase=10
    log "PHASE 10: aggregation + report"
    local seedcsv; seedcsv=$(IFS=,; echo "${SEEDS[*]}")
    run_child "$PY" "$_SELF_DIR/summarize_results.py" \
        --master-run-dir "$MASTER" --out "$PROJECT_ROOT/results/object_crop_replay" \
        --seeds "$seedcsv" >> "$MAINLOG" 2>&1 || log "WARN: aggregation reported issues"
    cp -f "$PROJECT_ROOT/results/object_crop_replay/comparison.md" "$MASTER/results/" 2>/dev/null || true
    # final boundary + IOD audit
    local base="$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json"
    [ -f "$base" ] && "$PY" "$_SELF_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
        --baseline "$base" --report "$MASTER/environment/iod_integrity_final.txt" \
        >> "$MAINLOG" 2>&1 && st yolo_iod_unchanged=true || true
    marker phase10; hist event=phase_done phase=10
}

# ---------------- main -----------------------------------------------
MASTER_MAIN_PID=$$
echo "$$" > "$MASTER/master.pid"
start_gpu_monitor
start_watchdog
log "MASTER pipeline start (pid=$$, run=$MASTER)"

# OCR_STOP_AFTER_PHASE (optional): stop cleanly after phase N -- used only
# for orchestration self-tests; unset for real runs.
STOP_AFTER="${OCR_STOP_AFTER_PHASE:-}"
maybe_stop() {
    if [ -n "$STOP_AFTER" ] && [ "$1" -ge "$STOP_AFTER" ]; then
        st overall_status=completed current_phase="$1" exit_code=0
        log "STOP_AFTER_PHASE=$STOP_AFTER reached (phase $1); exiting orchestration self-test"
        exit 0
    fi
}

is_done phase0  || phase0 ; maybe_stop 0
is_done phase1  || phase1 ; maybe_stop 1
is_done phase2  || phase2 ; maybe_stop 2
is_done phase3  || phase3 ; maybe_stop 3
is_done phase4  || phase4 ; maybe_stop 4
is_done phase5  || phase5 ; maybe_stop 5
is_done phase6  || phase6 ; maybe_stop 6
is_done phase7  || phase7 ; maybe_stop 7
is_done phase8  || phase8 ; maybe_stop 8
is_done phase9  || phase9 ; maybe_stop 9
phase10   # always refresh aggregation

st overall_status=completed current_phase=10 exit_code=0
hist event=completed
log "MASTER pipeline COMPLETED"
exit 0
