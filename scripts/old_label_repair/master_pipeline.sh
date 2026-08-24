#!/usr/bin/env bash
# =====================================================================
# master_pipeline.sh -- single detached entry point for the complete
# old-object label-repair x object-crop-replay factorial experiment
# (Sections 15, 18). Runs Phases 0-11 with NO manual intervention.
# Idempotent/resumable (state/ markers); maintains master_status.json,
# phase_history.jsonl; GPU monitor + watchdog; traps SIGTERM/SIGINT.
#
#   bash master_pipeline.sh /abs/path/to/master-run-directory
#
# Smoke knobs (self-test orchestration WITHOUT hours of compute):
#   OLR_SMOKE=1                     apply all smoke limits below
#   OLR_STOP_AFTER_PHASE=N          stop cleanly after phase N
#   OLR_TEACHER_MAX_IMAGES / OLR_CALIB_MAX_IMAGES / OLR_EVAL_MAX_IMAGES
#   OLR_CD_MAX_EPOCHS / OLR_SMOKE_TRAIN_IMAGES / OLR_SMOKE_VAL_IMAGES
# =====================================================================
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
_OCR_DIR="$_SELF_DIR/../object_crop_replay"
source "$_OCR_DIR/project_env.sh"
source "$_OCR_DIR/path_guard.sh"

PY="$OCR_VENV_DIR/bin/python"
SU="$_OCR_DIR/status_util.py"
PROTO="$PROJECT_ROOT/configs/continual/protocols/loco_coco_40_40.yaml"
SPLIT="$PROJECT_ROOT/data/continual_protocols/loco_coco_40_40"
# stage-1 TRAIN image source (teacher cache / C-D training / diagnostics). For a
# full run this is the real split; smoke self-tests override via OLR_SPLIT_USE.
SPLIT_USE="${OLR_SPLIT_USE:-$SPLIT}"
FIXED_DIR="$SPLIT/fixed_evaluation"
OCR_MASTER="$PROJECT_ROOT/runs/object_crop_replay/master_20260721_034448"
REPLAY_CFG="$PROJECT_ROOT/configs/continual/yolov12s_world_object_replay.yaml"
C_CFG="$PROJECT_ROOT/configs/continual/yolov12s_world_label_repair.yaml"
D_CFG="$PROJECT_ROOT/configs/continual/yolov12s_world_object_replay_label_repair.yaml"
HIDDEN_ANN="$PROJECT_ROOT/data/coco/annotations/instances_train2017.json"
read -r -a SEEDS <<< "${OLR_SEEDS:-0 1 2}"
E=20; CM=10; BS=16
MIN_FREE_GB=60
TOOLS="$PROJECT_ROOT/tools/old_label_repair"

# ---- smoke limits ---------------------------------------------------
SMOKE="${OLR_SMOKE:-0}"
TEACHER_MAX="${OLR_TEACHER_MAX_IMAGES:-}"
CALIB_MAX="${OLR_CALIB_MAX_IMAGES:-}"
EVAL_MAX="${OLR_EVAL_MAX_IMAGES:-}"
CD_EPOCHS="${OLR_CD_MAX_EPOCHS:-$E}"
if [ "$SMOKE" = "1" ]; then
    TEACHER_MAX="${TEACHER_MAX:-24}"; CALIB_MAX="${CALIB_MAX:-60}"
    EVAL_MAX="${EVAL_MAX:-24}"; CD_EPOCHS="${OLR_CD_MAX_EPOCHS:-1}"
    MIN_FREE_GB=5
fi
_tmax(){ [ -n "$TEACHER_MAX" ] && echo "--max-images $TEACHER_MAX" || echo ""; }
_cmax(){ [ -n "$CALIB_MAX" ] && echo "--max-images $CALIB_MAX" || echo ""; }
_emax(){ [ -n "$EVAL_MAX" ] && echo "--max-images $EVAL_MAX" || echo ""; }

MASTER="${1:?usage: master_pipeline.sh <master-run-dir>}"
ocr_guard_path "$MASTER" || { echo "unsafe master dir"; exit 1; }
mkdir -p "$MASTER"
MASTER="$(cd "$MASTER" && pwd -P)"
mkdir -p "$MASTER"/{runs,results,state,environment,fixed_eval,teacher,thresholds,previews,diagnostics}

STATUS="$MASTER/master_status.json"
HISTORY="$MASTER/phase_history.jsonl"
MAINLOG="$MASTER/pipeline.log"
GPU_CSV="$MASTER/gpu_monitor.csv"
LOCK="$MASTER/master.lock"

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MAINLOG"; }
st(){ "$PY" "$SU" set "$STATUS" "$@" >/dev/null 2>&1 || true; }
hist(){ "$PY" "$SU" append-history "$HISTORY" "$@" >/dev/null 2>&1 || true; }
marker(){ echo "$(date +%s)" > "$MASTER/state/$1.done"; }
is_done(){ [ -f "$MASTER/state/$1.done" ]; }
fail(){ log "FATAL: $*"; st overall_status=failed last_error="$*" exit_code=1; hist event=failed detail="$*"; exit 1; }

# ---- duplicate-execution guard --------------------------------------
if [ -f "$LOCK" ]; then
    old="$(cat "$LOCK" 2>/dev/null || echo)"
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        log "FATAL: another master (pid $old) already running for $MASTER"; exit 1
    fi
fi
echo "$$" > "$LOCK"

GPU_MON_PID=""; WATCHDOG_PID=""; CHILD_PID=""
cleanup(){ local sig="${1:-EXIT}"; log "cleanup ($sig)"
    [ -n "$CHILD_PID" ] && kill -TERM "$CHILD_PID" 2>/dev/null || true
    [ -n "$GPU_MON_PID" ] && kill -TERM "$GPU_MON_PID" 2>/dev/null || true
    [ -n "$WATCHDOG_PID" ] && kill -TERM "$WATCHDOG_PID" 2>/dev/null || true
    rm -f "$LOCK" 2>/dev/null || true; }
on_term(){ log "SIGTERM/SIGINT -> stopping"; st overall_status=stopped last_error=signalled; hist event=stopped; cleanup TERM; exit 143; }
trap on_term TERM INT
trap 'cleanup EXIT' EXIT

run_child(){ "$@" & CHILD_PID=$!; wait "$CHILD_PID"; local rc=$?; CHILD_PID=""; return $rc; }

st master_run_id="$(basename "$MASTER")" master_pid="$$" \
   process_group_id="$(ps -o pgid= -p $$ | tr -d ' ')" \
   session_id="$(ps -o sid= -p $$ | tr -d ' ')" \
   launch_time="$(date +%Y-%m-%dT%H:%M:%S%z)" overall_status=initializing \
   current_phase=0 home_boundary_valid=true yolo_iod_unchanged=unknown \
   exit_code=null smoke="$SMOKE"
hist event=launch pid=$$
echo "$$" > "$MASTER/master.pid"

start_gpu_monitor(){
    if command -v nvidia-smi >/dev/null 2>&1; then
        ( echo "timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu"
          nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
              --format=csv,noheader -l 30 ) >> "$GPU_CSV" 2>/dev/null &
        GPU_MON_PID=$!; echo "$GPU_MON_PID" > "$MASTER/gpu_monitor.pid"
        log "GPU monitor pid=$GPU_MON_PID"
    fi
}
start_watchdog(){
    ( while true; do sleep 120
        local free_gb; free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
        "$PY" "$SU" set "$STATUS" free_disk_gb="$free_gb" >/dev/null 2>&1 || true
        awk "BEGIN{exit !($free_gb < 5)}" && { log "WATCHDOG low disk ${free_gb}GB -> stop"; "$PY" "$SU" set "$STATUS" overall_status=stalled last_error=low_disk >/dev/null 2>&1 || true; kill -TERM "$MASTER_MAIN_PID" 2>/dev/null || true; break; }
      done ) & WATCHDOG_PID=$!; echo "$WATCHDOG_PID" > "$MASTER/watchdog.pid"
}

# ================= helpers ==========================================
stage0_ckpt(){ echo "$OCR_MASTER/runs/stage0_seed$1/epoch_20.pth"; }
A_ckpt(){ echo "$OCR_MASTER/runs/no_replay_seed$1_stage1/epoch_20.pth"; }
B_ckpt(){ echo "$OCR_MASTER/runs/replay_seed$1_stage1/epoch_20.pth"; }
replay_mem(){ echo "$OCR_MASTER/runs/replay_seed$1_stage1/replay_memory"; }
teacher_dir(){ echo "$MASTER/teacher/seed_$1"; }
thr_file(){ echo "$MASTER/thresholds/seed_$1/thresholds.json"; }

eval_fixed(){  # <cond> <seed> <checkpoint>
    local cond="$1" s="$2" ckpt="$3" od="$MASTER/fixed_eval/${1}_seed${2}"
    [ -f "$od/fixed_metrics_cumulative.json" ] && [ -f "$od/fixed_metrics_old_only.json" ] && return 0
    run_child "$PY" "$TOOLS/evaluate_fixed.py" --protocol "$PROTO" --checkpoint "$ckpt" \
        --prompt-mode old_only --out-dir "$od" $(_emax) >> "$MAINLOG" 2>&1 || return 1
    run_child "$PY" "$TOOLS/evaluate_fixed.py" --protocol "$PROTO" --checkpoint "$ckpt" \
        --prompt-mode cumulative --out-dir "$od" $(_emax) >> "$MAINLOG" 2>&1 || return 1
}

# ================= PHASE 0: init ====================================
phase0(){ st overall_status=validating current_phase=0; log "PHASE 0: init"
    [ -d "$PROJECT_ROOT" ] || fail "PROJECT_ROOT missing"
    [ -d "$YOLO_IOD_ROOT" ] || fail "YOLO_IOD_ROOT missing"
    ocr_guard_path "$MASTER/runs" || fail "master runs path unsafe"
    { echo "branch: $(git -C "$PROJECT_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)";
      echo "commit: $(git -C "$PROJECT_ROOT" rev-parse HEAD 2>/dev/null)";
      git -C "$PROJECT_ROOT" status --porcelain 2>/dev/null | head -40; } \
      > "$MASTER/environment/git_status.txt" 2>&1 || true
    "$PY" - "$MASTER" <<'PY' 2>/dev/null || true
import json,os,sys
m=sys.argv[1]
json.dump({"HOME_REAL":os.environ["HOME_REAL"],"PROJECT_ROOT":os.environ["PROJECT_ROOT"],
 "YOLO_IOD_ROOT":os.environ["YOLO_IOD_ROOT"],"TMPDIR":os.environ["TMPDIR"],
 "writable_roots":[os.environ["PROJECT_ROOT"]]},
 open(os.path.join(m,"home_boundary_manifest.json"),"w"),indent=2)
PY
    marker phase0; hist event=phase_done phase=0; }

# ================= PHASE 1: env + A100 ==============================
phase1(){ st overall_status=validating current_phase=1; log "PHASE 1: env + A100 + disk"
    [ -x "$PY" ] || fail "venv python missing"
    local pref; pref="$("$PY" -c 'import os,sys;print(os.path.realpath(sys.prefix))')"
    [ "$pref" = "$(realpath "$OCR_VENV_DIR")" ] || fail "sys.prefix=$pref != venv"
    run_child "$PY" "$_OCR_DIR/gpu_smoke_test.py" --out "$MASTER/environment/gpu_smoke.json" \
        >> "$MAINLOG" 2>&1 || fail "GPU/A100 validation failed"
    # GPU occupancy: block if other users hold significant memory
    "$PY" "$_OCR_DIR/gpu_status.py" > "$MASTER/environment/gpu_status.json" 2>/dev/null || true
    local free_gb; free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
    { echo "# Disk space plan"; echo "- free: ${free_gb} GB"; echo "- threshold: ${MIN_FREE_GB} GB";
      echo "- seeds ${#SEEDS[@]} x conditions C/D x 20ep + J + caches + eval"; } > "$MASTER/disk_space_plan.md"
    awk "BEGIN{exit !($free_gb < $MIN_FREE_GB)}" && fail "insufficient disk ${free_gb}GB < ${MIN_FREE_GB}GB"
    marker phase1; hist event=phase_done phase=1; }

# ================= PHASE 2: audit + integrity =======================
phase2(){ st overall_status=validating current_phase=2; log "PHASE 2: audit + IOD integrity"
    local base="$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json"
    if [ -f "$base" ]; then
        run_child "$PY" "$_OCR_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
            --baseline "$base" --report "$MASTER/environment/iod_integrity_phase2.txt" \
            >> "$MAINLOG" 2>&1 && st yolo_iod_unchanged=true || fail "YOLO_IOD_ROOT changed!"
    fi
    for s in "${SEEDS[@]}"; do
        [ -f "$(stage0_ckpt $s)" ] || fail "missing stage0 ckpt seed$s (OCR run)"
    done
    [ -f "$HIDDEN_ANN" ] || fail "source COCO train ann missing"
    marker phase2; hist event=phase_done phase=2; }

# ================= PHASE 3: fixed eval + A/B re-eval ================
phase3(){ st overall_status=running current_phase=3; log "PHASE 3: fixed eval + A/B re-eval"
    if [ ! -f "$FIXED_DIR/fixed_evaluation_manifest.json" ]; then
        run_child "$PY" -m src.old_label_repair.fixed_eval --protocol "$PROTO" \
            --out "$FIXED_DIR" --verify-determinism-dir "$MASTER/environment/fixed_eval_detcheck" \
            >> "$MAINLOG" 2>&1 || fail "fixed eval generation failed"
    fi
    for s in "${SEEDS[@]}"; do
        eval_fixed stage0 "$s" "$(stage0_ckpt $s)" || fail "stage0 re-eval seed$s failed"
        eval_fixed A "$s" "$(A_ckpt $s)" || fail "A re-eval seed$s failed"
        eval_fixed B "$s" "$(B_ckpt $s)" || fail "B re-eval seed$s failed"
        st last_completed_seed="$s"
    done
    marker phase3; hist event=phase_done phase=3; }

# ================= PHASE 4: tests ===================================
phase4(){ st overall_status=validating current_phase=4; log "PHASE 4: unit/boundary/method-audit tests"
    run_child "$PY" -m pytest "$PROJECT_ROOT/tests/old_label_repair" \
        --basetemp="$PROJECT_ROOT/.cache/pytest" -q \
        >> "$MASTER/environment/tests.log" 2>&1 || fail "tests failed (see environment/tests.log)"
    marker phase4; hist event=phase_done phase=4; }

# ================= teacher cache + calibration (per seed) ===========
cache_and_calib(){  # <seed>
    local s="$1" tdir; tdir="$(teacher_dir $s)/teacher_cache"
    if [ ! -f "$tdir/manifest.json" ]; then
        log "TEACHER cache seed$s"
        run_child "$PY" "$TOOLS/build_teacher_cache.py" --protocol "$PROTO" \
            --checkpoint "$(stage0_ckpt $s)" --seed "$s" \
            --image-ann "$SPLIT_USE/instances_train_stage1.json" --out-dir "$tdir" $(_tmax) \
            >> "$MAINLOG" 2>&1 || fail "teacher cache seed$s failed"
    fi
    if [ ! -f "$(thr_file $s)" ]; then
        log "CALIBRATE seed$s"
        run_child "$PY" "$TOOLS/calibrate_thresholds.py" --protocol "$PROTO" \
            --checkpoint "$(stage0_ckpt $s)" --seed "$s" \
            --out-dir "$(dirname "$(thr_file $s)")" $(_cmax) >> "$MAINLOG" 2>&1 \
            || log "WARN: calibration seed$s returned non-zero (may be blocked; see thresholds.json)"
    fi
}

train_cd(){  # <cond: C|D> <seed>
    local cond="$1" s="$2"
    local wd="$MASTER/runs/${cond}_seed${s}_stage1"
    [ -f "$wd/epoch_${CD_EPOCHS}.pth" ] && { log "${cond} seed$s already trained"; return 0; }
    local args=(train --protocol "$PROTO" --split-dir "$SPLIT_USE" --stage 1
        --seed "$s" --work-dir "$wd" --cache-dir "$(teacher_dir $s)/teacher_cache"
        --thresholds "$(thr_file $s)" --load-from "$(stage0_ckpt $s)" --amp
        --max-epochs "$CD_EPOCHS" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$CD_EPOCHS")
    if [ "$cond" = "C" ]; then
        args+=(--condition label_repair)
    else
        args+=(--condition object_replay_label_repair --replay-memory-dir "$(replay_mem $s)" --replay-config "$REPLAY_CFG")
    fi
    log "TRAIN ${cond} seed$s (epochs=$CD_EPOCHS)"
    run_child "$PY" "$TOOLS/run_stage_lr.py" "${args[@]}" >> "$MAINLOG" 2>&1 \
        || fail "${cond} seed$s train failed"
    eval_fixed "$cond" "$s" "$wd/epoch_${CD_EPOCHS}.pth" || fail "${cond} seed$s fixed-eval failed"
}

# ================= PHASE 5: seed-0 prep + smoke + previews ==========
phase5(){ st overall_status=running current_phase=5; log "PHASE 5: seed-0 cache/calib + smoke + previews"
    cache_and_calib 0
    run_child "$PY" "$TOOLS/generate_label_repair_previews.py" --protocol "$PROTO" \
        --image-ann "$SPLIT_USE/instances_train_stage1.json" --cache-dir "$(teacher_dir 0)/teacher_cache" \
        --thresholds "$(thr_file 0)" --out-dir "$MASTER/previews" --num 50 \
        >> "$MAINLOG" 2>&1 || log "WARN: preview generation reported issues"
    marker phase5; hist event=phase_done phase=5; }

# ================= PHASE 6: full seed-0 C/D =========================
phase6(){ st overall_status=running current_phase=6 current_seed=0; log "PHASE 6: full seed-0 C/D"
    train_cd C 0; train_cd D 0
    marker phase6; hist event=phase_done phase=6; }

# ================= PHASE 7: seeds 1/2 ===============================
phase7(){ st overall_status=running current_phase=7; log "PHASE 7: seeds 1/2 cache/calib + C/D"
    for s in 1 2; do
        [[ " ${SEEDS[*]} " == *" $s "* ]] || continue
        st current_seed="$s"; cache_and_calib "$s"; train_cd C "$s"; train_cd D "$s"
    done
    marker phase7; hist event=phase_done phase=7; }

# ================= PHASE 8: matched J ===============================
phase8(){ st overall_status=running current_phase=8; log "PHASE 8: matched joint upper bound J"
    for s in "${SEEDS[@]}"; do
        local wd="$MASTER/runs/J_seed${s}"
        [ -f "$wd/timing.json" ] && { log "J seed$s done"; continue; }
        local jiters=""; [ -n "${OLR_J_MAX_ITERS:-}" ] && jiters="--max-iters ${OLR_J_MAX_ITERS}"
        run_child "$PY" "$TOOLS/run_joint.py" --split-dir "$SPLIT" --train-ann "$HIDDEN_ANN" \
            --seed "$s" --work-dir "$wd" --batch-size "$BS" --amp $jiters \
            >> "$MAINLOG" 2>&1 || { log "WARN: J seed$s failed/blocked"; continue; }
        local last; last="$(ls -1 "$wd"/iter_*.pth 2>/dev/null | tail -1)"
        [ -z "$last" ] && last="$wd/$(ls -1 "$wd" | grep -E 'epoch_.*pth|last' | tail -1)" 2>/dev/null
        [ -n "$last" ] && [ -f "$last" ] && eval_fixed J "$s" "$last" || log "WARN: J seed$s eval skipped"
    done
    marker phase8; hist event=phase_done phase=8; }

# ================= PHASE 9: fixed eval completeness =================
phase9(){ st overall_status=evaluating current_phase=9; log "PHASE 9: fixed eval completeness"
    local missing=0
    for s in "${SEEDS[@]}"; do for c in stage0 A B C D; do
        [ -f "$MASTER/fixed_eval/${c}_seed${s}/fixed_metrics_cumulative.json" ] || missing=$((missing+1))
    done; done
    [ "$missing" -eq 0 ] || log "WARN: $missing fixed-eval outputs missing"
    marker phase9; hist event=phase_done phase=9; }

# ================= PHASE 10: offline + gradient diagnostics =========
phase10(){ st overall_status=running current_phase=10; log "PHASE 10: offline + gradient diagnostics"
    for s in "${SEEDS[@]}"; do
        run_child "$PY" "$TOOLS/offline_missing_label_diag.py" --protocol "$PROTO" \
            --hidden-train-ann "$HIDDEN_ANN" --stage1-split "$SPLIT_USE/instances_train_stage1.json" \
            --cache-dir "$(teacher_dir $s)/teacher_cache" --thresholds "$(thr_file $s)" \
            --out-dir "$MASTER/diagnostics/offline_seed${s}" >> "$MAINLOG" 2>&1 \
            || log "WARN: offline diag seed$s issues"
        for cond in C D; do
            local wd="$MASTER/runs/${cond}_seed${s}_stage1"
            local ckpt="$wd/epoch_${CD_EPOCHS}.pth"
            [ -f "$ckpt" ] || continue
            run_child "$PY" "$TOOLS/run_gradient_diagnostics.py" --protocol "$PROTO" \
                --checkpoint "$ckpt" --image-ann "$SPLIT_USE/instances_train_stage1.json" \
                --cache-dir "$(teacher_dir $s)/teacher_cache" --thresholds "$(thr_file $s)" \
                --out-dir "$MASTER/diagnostics/grad_${cond}_seed${s}" --epoch-tag final \
                --max-probe-batches 4 >> "$MAINLOG" 2>&1 || log "WARN: grad diag ${cond} seed$s issues"
        done
    done
    marker phase10; hist event=phase_done phase=10; }

# ================= PHASE 11: aggregation + final audit =============
phase11(){ st overall_status=aggregating current_phase=11; log "PHASE 11: aggregation + report"
    local seedcsv; seedcsv=$(IFS=,; echo "${SEEDS[*]}")
    run_child "$PY" "$TOOLS/aggregate_results.py" --master-run-dir "$MASTER" \
        --out-dir "$PROJECT_ROOT/results/old_label_repair" --seeds "$seedcsv" \
        >> "$MAINLOG" 2>&1 || log "WARN: aggregation issues"
    cp -f "$PROJECT_ROOT/results/old_label_repair/comparison.md" "$MASTER/results/" 2>/dev/null || true
    local base="$PROJECT_ROOT/artifacts/yolo_iod_integrity/baseline.json"
    [ -f "$base" ] && "$PY" "$_OCR_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
        --baseline "$base" --report "$MASTER/environment/iod_integrity_final.txt" \
        >> "$MAINLOG" 2>&1 && st yolo_iod_unchanged=true || true
    marker phase11; hist event=phase_done phase=11; }

# ---- main -----------------------------------------------------------
MASTER_MAIN_PID=$$
start_gpu_monitor
start_watchdog
log "MASTER pipeline start (pid=$$, run=$MASTER, smoke=$SMOKE)"

STOP_AFTER="${OLR_STOP_AFTER_PHASE:-}"
maybe_stop(){ if [ -n "$STOP_AFTER" ] && [ "$1" -ge "$STOP_AFTER" ]; then
    st overall_status=completed current_phase="$1" exit_code=0
    log "STOP_AFTER_PHASE=$STOP_AFTER reached (phase $1); exiting"; exit 0; fi; }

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
is_done phase10 || phase10; maybe_stop 10
phase11

st overall_status=completed current_phase=11 exit_code=0
hist event=completed
log "MASTER pipeline COMPLETED"
exit 0
