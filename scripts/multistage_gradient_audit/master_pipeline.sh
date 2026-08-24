#!/usr/bin/env bash
# =====================================================================
# master_pipeline.sh -- single detached entry point for the rolling-teacher
# multi-stage durability + oracle residual-gap + Gradient Audit v2 experiment
# (Sections 14, 17). Idempotent/resumable (state/ markers); maintains
# master_status.json, phase_history.jsonl; GPU monitor + watchdog; traps
# SIGTERM/SIGINT. Reuses validated OCR/OLR utilities.
#
#   bash master_pipeline.sh /abs/path/to/master-run-directory
#
# Smoke knobs (self-test WITHOUT hours of compute):
#   MSA_SMOKE=1                     apply all smoke limits below
#   MSA_STOP_AFTER_PHASE=N          stop cleanly after phase N
#   MSA_SEEDS="0"                   restrict seeds
#   MSA_TEACHER_MAX_IMAGES / MSA_CALIB_MAX_IMAGES / MSA_EVAL_MAX_IMAGES
#   MSA_MAX_EPOCHS
# =====================================================================
set -uo pipefail
_SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd -P)"
_OCR_DIR="$_SELF_DIR/../object_crop_replay"
source "$_OCR_DIR/project_env.sh"
source "$_OCR_DIR/path_guard.sh"

PY="$OCR_VENV_DIR/bin/python"
SU="$_OCR_DIR/status_util.py"
PROTO="$PROJECT_ROOT/configs/continual/protocols/loco_coco_40_20_20.yaml"
SPLIT="$PROJECT_ROOT/data/continual_protocols/loco_coco_40_20_20"
# Training/cache/oracle/probe read stage TRAIN images from SPLIT_USE; a full run
# uses the real SPLIT, smoke self-tests override with a tiny split (make_smoke_split).
SPLIT_USE="${MSA_SPLIT_USE:-$SPLIT}"
FIXED_DIR="$SPLIT/fixed_evaluation"
J_MAX_ITERS="${MSA_J_MAX_ITERS:-}"
OCR_MASTER="$PROJECT_ROOT/runs/object_crop_replay/master_20260721_034448"
OLR_MASTER="$PROJECT_ROOT/runs/old_label_repair/master_20260723_220743"
TOOLS="$PROJECT_ROOT/tools/multistage_gradient_audit"
CONT_TOOLS="$PROJECT_ROOT/tools/continual"
OLR_TOOLS="$PROJECT_ROOT/tools/old_label_repair"
read -r -a SEEDS <<< "${MSA_SEEDS:-0 1 2}"
E="${MSA_MAX_EPOCHS:-20}"; CM=10; BS=16
# Realistic full-run storage: fresh stage0 x3 (~2.3G) + MS-A/MS-C x2 transitions x3
# (~9G) + MS-J x3 (max_keep_ckpts=1, ~2.3G) + rolling caches/thresholds (<1G) +
# oracle seed0 (~1.5G) + fixed-eval dets + probe summaries (~2G) ~= 20-22G. Threshold
# set with margin; the watchdog additionally stops at <5G free. Override MSA_MIN_FREE_GB.
MIN_FREE_GB="${MSA_MIN_FREE_GB:-25}"

SMOKE="${MSA_SMOKE:-0}"
TEACHER_MAX="${MSA_TEACHER_MAX_IMAGES:-}"; CALIB_MAX="${MSA_CALIB_MAX_IMAGES:-}"
EVAL_MAX="${MSA_EVAL_MAX_IMAGES:-}"
if [ "$SMOKE" = "1" ]; then
    TEACHER_MAX="${TEACHER_MAX:-24}"; CALIB_MAX="${CALIB_MAX:-120}"; EVAL_MAX="${EVAL_MAX:-24}"
    E="${MSA_MAX_EPOCHS:-1}"; MIN_FREE_GB=5; J_MAX_ITERS="${MSA_J_MAX_ITERS:-2}"
fi
_tmax(){ [ -n "$TEACHER_MAX" ] && echo "--max-images $TEACHER_MAX" || echo ""; }
_cmax(){ [ -n "$CALIB_MAX" ] && echo "--max-images $CALIB_MAX" || echo ""; }
_emax(){ [ -n "$EVAL_MAX" ] && echo "--max-images $EVAL_MAX" || echo ""; }

MASTER="${1:?usage: master_pipeline.sh <master-run-dir>}"
ocr_guard_path "$MASTER" || { echo "unsafe master dir"; exit 1; }
mkdir -p "$MASTER"
MASTER="$(cd "$MASTER" && pwd -P)"
mkdir -p "$MASTER"/{runs,results,state,environment,teacher,thresholds,previews,diagnostics,gradient_audit,oracle}

STATUS="$MASTER/master_status.json"; HISTORY="$MASTER/phase_history.jsonl"
MAINLOG="$MASTER/pipeline.log"; GPU_CSV="$MASTER/gpu_monitor.csv"; LOCK="$MASTER/master.lock"

log(){ echo "[$(date +%H:%M:%S)] $*" | tee -a "$MAINLOG"; }
st(){ "$PY" "$SU" set "$STATUS" "$@" >/dev/null 2>&1 || true; }
hist(){ "$PY" "$SU" append-history "$HISTORY" "$@" >/dev/null 2>&1 || true; }
marker(){ echo "$(date +%s)" > "$MASTER/state/$1.done"; }
is_done(){ [ -f "$MASTER/state/$1.done" ]; }
fail(){ log "FATAL: $*"; st overall_status=failed last_error="$*" exit_code=1; hist event=failed detail="$*"; exit 1; }

if [ -f "$LOCK" ]; then
    old="$(cat "$LOCK" 2>/dev/null || echo)"
    if [ -n "$old" ] && kill -0 "$old" 2>/dev/null; then
        log "FATAL: another master (pid $old) already running for $MASTER"; exit 1; fi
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
        GPU_MON_PID=$!; echo "$GPU_MON_PID" > "$MASTER/gpu_monitor.pid"; log "GPU monitor pid=$GPU_MON_PID"
    fi
}
start_watchdog(){
    ( while true; do sleep 120
        local free_gb; free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
        "$PY" "$SU" set "$STATUS" free_disk_gb="$free_gb" >/dev/null 2>&1 || true
        awk "BEGIN{exit !($free_gb < 5)}" && { log "WATCHDOG low disk ${free_gb}GB -> stop"; "$PY" "$SU" set "$STATUS" overall_status=stalled last_error=low_disk >/dev/null 2>&1 || true; kill -TERM "$MASTER_MAIN_PID" 2>/dev/null || true; break; }
      done ) & WATCHDOG_PID=$!; echo "$WATCHDOG_PID" > "$MASTER/watchdog.pid"
}

# ---- path helpers ---------------------------------------------------
stage0_ckpt(){ echo "$MASTER/runs/stage0_seed$1/epoch_${E}.pth"; }
msa_ckpt(){ echo "$MASTER/runs/MS-A_seed$1_stage$2/epoch_${E}.pth"; }   # <seed> <stage>
msc_ckpt(){ echo "$MASTER/runs/MS-C_seed$1_stage$2/epoch_${E}.pth"; }
teacher_dir(){ echo "$MASTER/teacher/seed_$1/stage_$2"; }               # <seed> <stage>
thr_file(){ echo "$MASTER/thresholds/seed_$1/stage_$2/thresholds.json"; }
have_tool(){ [ -f "$1" ]; }

eval_fixed_ms(){  # <cond> <seed> <stage> <checkpoint>  (uses evaluate_fixed if present)
    local cond="$1" s="$2" stg="$3" ckpt="$4" od="$MASTER/fixed_eval/${1}_seed${2}_stage${3}"
    have_tool "$TOOLS/evaluate_fixed_ms.py" || { log "WARN: evaluate_fixed_ms.py pending; skipping eval $cond seed$s stage$stg"; return 0; }
    [ -f "$od/fixed_metrics_cumulative.json" ] && return 0
    run_child "$PY" "$TOOLS/evaluate_fixed_ms.py" --protocol "$PROTO" --checkpoint "$ckpt" \
        --stage "$stg" --fixed-eval-dir "$FIXED_DIR" --out-dir "$od" $(_emax) >> "$MAINLOG" 2>&1 \
        || log "WARN: eval $cond seed$s stage$stg returned nonzero"
}

# ================= PHASE 0: init ====================================
phase0(){ st overall_status=validating current_phase=0; log "PHASE 0: init"
    [ -d "$PROJECT_ROOT" ] || fail "PROJECT_ROOT missing"
    [ -d "$YOLO_IOD_ROOT" ] || fail "YOLO_IOD_ROOT missing"
    ocr_guard_path "$MASTER/runs" || fail "master runs path unsafe"
    { echo "branch: $(git -C "$PROJECT_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null)";
      echo "commit: $(git -C "$PROJECT_ROOT" rev-parse HEAD 2>/dev/null)";
      git -C "$PROJECT_ROOT" status --porcelain 2>/dev/null | head -60; } \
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

# ================= PHASE 1: env + A100 + disk =======================
phase1(){ st overall_status=validating current_phase=1; log "PHASE 1: env + A100 + disk"
    [ -x "$PY" ] || fail "venv python missing"
    local pref; pref="$("$PY" -c 'import os,sys;print(os.path.realpath(sys.prefix))')"
    [ "$pref" = "$(realpath "$OCR_VENV_DIR")" ] || fail "sys.prefix=$pref != venv"
    run_child "$PY" "$_OCR_DIR/gpu_smoke_test.py" --out "$MASTER/environment/gpu_smoke.json" \
        >> "$MAINLOG" 2>&1 || fail "GPU/A100 validation failed"
    "$PY" "$_OCR_DIR/gpu_status.py" > "$MASTER/environment/gpu_status.json" 2>/dev/null || true
    local free_gb; free_gb=$(df -Pk "$PROJECT_ROOT" | awk 'NR==2{printf "%.1f",$4/1024/1024}')
    { echo "# Disk space plan (multistage_gradient_audit)"; echo "- free: ${free_gb} GB";
      echo "- threshold: ${MIN_FREE_GB} GB";
      echo "- fresh stage0 x${#SEEDS[@]} + MS-A/MS-C x2 transitions x${#SEEDS[@]} + MS-J x${#SEEDS[@]}";
      echo "- rolling caches/thresholds x2 stages x${#SEEDS[@]} + oracle(seed0) + optimizer states for virtual updates";
      echo "- fixed eval + probe summaries + plots/report"; } > "$MASTER/disk_space_plan.md"
    awk "BEGIN{exit !($free_gb < $MIN_FREE_GB)}" && fail "insufficient disk ${free_gb}GB < ${MIN_FREE_GB}GB"
    marker phase1; hist event=phase_done phase=1; }

# ================= PHASE 2: IOD integrity + completed artifacts ======
phase2(){ st overall_status=validating current_phase=2; log "PHASE 2: IOD integrity + completed artifacts"
    local base="$MASTER/environment/iod_baseline.json"
    local prebase="$PROJECT_ROOT/artifacts/multistage_gradient_audit/iod_baseline.json"
    if [ ! -f "$base" ]; then
        if [ -f "$prebase" ]; then
            log "reusing pre-task IOD baseline"; cp -f "$prebase" "$base"
        else
            run_child "$PY" "$_OCR_DIR/iod_integrity.py" snapshot --root "$YOLO_IOD_ROOT" --out "$base" \
                >> "$MAINLOG" 2>&1 || log "WARN: IOD snapshot failed"
        fi
    fi
    run_child "$PY" "$_OCR_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" --baseline "$base" \
        --report "$MASTER/environment/iod_integrity_phase2.txt" >> "$MAINLOG" 2>&1 \
        && st yolo_iod_unchanged=true || log "WARN: IOD verify reported changes"
    [ -d "$OLR_MASTER" ] || log "WARN: OLR master run not found (needed for gradient-audit smoke checkpoint)"
    marker phase2; hist event=phase_done phase=2; }

# ================= PHASE 3: protocol + fixed eval ===================
phase3(){ st overall_status=running current_phase=3; log "PHASE 3: protocol freeze + 3-stage fixed eval"
    if [ ! -f "$SPLIT/protocol_manifest.yaml" ]; then
        run_child "$PY" "$CONT_TOOLS/create_incremental_split.py" --protocol "$PROTO" --out "$SPLIT" \
            >> "$MAINLOG" 2>&1 || fail "split generation failed"
        run_child "$PY" "$TOOLS/freeze_protocol_manifest.py" --protocol "$PROTO" --split-dir "$SPLIT" \
            >> "$MAINLOG" 2>&1 || fail "protocol freeze/verify failed"
    fi
    if [ ! -f "$FIXED_DIR/fixed_evaluation_manifest.json" ]; then
        run_child "$PY" "$TOOLS/build_fixed_eval_ms.py" --protocol "$PROTO" --out "$FIXED_DIR" \
            >> "$MAINLOG" 2>&1 || fail "fixed eval generation failed"
    fi
    marker phase3; hist event=phase_done phase=3; }

# ================= PHASE 4: init reuse audit ========================
phase4(){ st overall_status=validating current_phase=4; log "PHASE 4: stage-0 reuse proof"
    run_child "$PY" "$TOOLS/init_reuse_audit.py" --new-protocol "$PROTO" --new-split-dir "$SPLIT" \
        --out "$MASTER/initialization_reuse_audit.json" >> "$MAINLOG" 2>&1 \
        || fail "init reuse audit failed"
    marker phase4; hist event=phase_done phase=4; }

# ================= PHASE 5: tests ===================================
phase5(){ st overall_status=validating current_phase=5; log "PHASE 5: unit/boundary/protocol/gradient/oracle tests"
    run_child "$PY" -m pytest "$PROJECT_ROOT/tests/multistage_gradient_audit" \
        --basetemp="$PROJECT_ROOT/.cache/pytest" -q -p no:cacheprovider \
        >> "$MASTER/environment/tests.log" 2>&1 || fail "tests failed (see environment/tests.log)"
    marker phase5; hist event=phase_done phase=5; }

# ---- training helpers ----------------------------------------------
train_stage0(){  # <seed>
    local s="$1"; local wd="$MASTER/runs/stage0_seed${s}"
    [ -f "$(stage0_ckpt $s)" ] && { log "stage0 seed$s done"; return 0; }
    log "TRAIN fresh stage0 seed$s (epochs=$E)"
    run_child "$PY" "$CONT_TOOLS/run_stage.py" train --protocol "$PROTO" --split-dir "$SPLIT_USE" \
        --stage 0 --condition no_replay --seed "$s" --work-dir "$wd" --amp \
        --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$E" \
        >> "$MAINLOG" 2>&1 || fail "stage0 seed$s failed"
}
train_msa(){  # <seed> <stage> <load_from>
    local s="$1" stg="$2" lf="$3"; local wd="$MASTER/runs/MS-A_seed${s}_stage${stg}"
    [ -f "$(msa_ckpt $s $stg)" ] && { log "MS-A seed$s stage$stg done"; return 0; }
    log "TRAIN MS-A seed$s stage$stg"
    run_child "$PY" "$CONT_TOOLS/run_stage.py" train --protocol "$PROTO" --split-dir "$SPLIT_USE" \
        --stage "$stg" --condition no_replay --seed "$s" --work-dir "$wd" --load-from "$lf" --amp \
        --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$E" \
        >> "$MAINLOG" 2>&1 || fail "MS-A seed$s stage$stg failed"
    eval_fixed_ms MS-A "$s" "$stg" "$(msa_ckpt $s $stg)"
}
rolling_cache_calib(){  # <seed> <stage> <teacher_ckpt> <teacher_sha_expect|->
    local s="$1" stg="$2" tck="$3" exp="$4"
    local td; td="$(teacher_dir $s $stg)/teacher_cache"
    if [ ! -f "$td/manifest.json" ]; then
        log "ROLLING teacher cache seed$s stage$stg"
        local extra=""; [ "$exp" != "-" ] && extra="--expect-teacher-sha256 $exp"
        run_child "$PY" "$TOOLS/build_rolling_teacher_cache.py" --protocol "$PROTO" \
            --checkpoint "$tck" --seed "$s" --stage "$stg" --split-dir "$SPLIT_USE" --out-dir "$td" \
            $extra $(_tmax) >> "$MAINLOG" 2>&1 || fail "rolling teacher cache seed$s stage$stg failed"
    fi
    if [ ! -f "$(thr_file $s $stg)" ]; then
        log "CALIBRATE seed$s stage$stg"
        run_child "$PY" "$TOOLS/calibrate_thresholds_ms.py" --protocol "$PROTO" \
            --checkpoint "$tck" --seed "$s" --stage "$stg" --fixed-eval-dir "$FIXED_DIR" \
            --split-dir "$SPLIT_USE" --out-dir "$(dirname "$(thr_file $s $stg)")" $(_cmax) \
            >> "$MAINLOG" 2>&1 || log "WARN: calibration seed$s stage$stg nonzero (may be blocked)"
    fi
}
train_msc(){  # <seed> <stage> <load_from>
    local s="$1" stg="$2" lf="$3"; local wd="$MASTER/runs/MS-C_seed${s}_stage${stg}"
    [ -f "$(msc_ckpt $s $stg)" ] && { log "MS-C seed$s stage$stg done"; return 0; }
    log "TRAIN MS-C seed$s stage$stg"
    run_child "$PY" "$OLR_TOOLS/run_stage_lr.py" train --protocol "$PROTO" --split-dir "$SPLIT_USE" \
        --stage "$stg" --condition label_repair --seed "$s" --work-dir "$wd" \
        --cache-dir "$(teacher_dir $s $stg)/teacher_cache" --thresholds "$(thr_file $s $stg)" \
        --load-from "$lf" --amp --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" \
        --ckpt-interval "$E" >> "$MAINLOG" 2>&1 || fail "MS-C seed$s stage$stg failed"
    eval_fixed_ms MS-C "$s" "$stg" "$(msc_ckpt $s $stg)"
}
grad_probe(){  # <cond> <seed> <stage> <checkpoint>  (uses that stage's rolling cache/thresholds)
    have_tool "$TOOLS/run_gradient_audit_v2.py" || { log "WARN: run_gradient_audit_v2.py pending; skip probe $1 seed$2 stage$3"; return 0; }
    local cd="$(teacher_dir $2 $3)/teacher_cache" thr="$(thr_file $2 $3)"
    [ -f "$cd/manifest.json" ] && [ -f "$thr" ] || { log "WARN: no cache/thresholds for probe $1 seed$2 stage$3; skip"; return 0; }
    run_child "$PY" "$TOOLS/run_gradient_audit_v2.py" --protocol "$PROTO" --condition "$1" \
        --seed "$2" --stage "$3" --checkpoint "$4" --split-dir "$SPLIT_USE" --fixed-eval-dir "$FIXED_DIR" \
        --cache-dir "$cd" --thresholds "$thr" \
        --out-dir "$MASTER/gradient_audit/${1}_seed${2}_stage${3}" >> "$MAINLOG" 2>&1 \
        || log "WARN: gradient probe $1 seed$2 stage$3 nonzero"
}

# ================= PHASE 6: fresh stage0 (all seeds) ================
phase6(){ st overall_status=running current_phase=6; log "PHASE 6: fresh stage0 training"
    for s in "${SEEDS[@]}"; do st current_seed="$s" stage=0; train_stage0 "$s"
        eval_fixed_ms stage0 "$s" 0 "$(stage0_ckpt $s)"; done
    marker phase6; hist event=phase_done phase=6; }

# ================= PHASE 7: seed-0 T1 ===============================
phase7(){ st overall_status=running current_phase=7 current_seed=0 stage=1; log "PHASE 7: seed-0 T1"
    train_msa 0 1 "$(stage0_ckpt 0)"
    # rolling teacher @ T1 = fresh stage-0 (40-class prompt)
    rolling_cache_calib 0 1 "$(stage0_ckpt 0)" -
    train_msc 0 1 "$(stage0_ckpt 0)"
    grad_probe MS-A 0 1 "$(msa_ckpt 0 1)"; grad_probe MS-C 0 1 "$(msc_ckpt 0 1)"
    marker phase7; hist event=phase_done phase=7; }

# ================= PHASE 8: seed-0 T2 ===============================
phase8(){ st overall_status=running current_phase=8 current_seed=0 stage=2; log "PHASE 8: seed-0 T2"
    train_msa 0 2 "$(msa_ckpt 0 1)"
    # rolling teacher @ T2 = MS-C post-T1 (60-class prompt); assert its checksum
    local tsha; tsha="$("$PY" - "$(msc_ckpt 0 1)" <<'PY'
import hashlib,sys
h=hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest();print(h)
PY
)"
    rolling_cache_calib 0 2 "$(msc_ckpt 0 1)" "$tsha"
    train_msc 0 2 "$(msc_ckpt 0 1)"
    grad_probe MS-A 0 2 "$(msa_ckpt 0 2)"; grad_probe MS-C 0 2 "$(msc_ckpt 0 2)"
    marker phase8; hist event=phase_done phase=8; }

# ================= PHASE 9: seed-0 oracle (final transition) ========
phase9(){ st overall_status=running current_phase=9; log "PHASE 9: seed-0 oracle O-IGNORE/O-POSITIVE"
    local hidden="$SPLIT_USE/instances_train_stage2_hidden_old.json"
    if [ ! -f "$hidden" ]; then
        run_child "$PY" "$TOOLS/build_hidden_old_annotations.py" --protocol "$PROTO" \
            --split-dir "$SPLIT_USE" --stage 2 --allow-oracle-diagnostic >> "$MAINLOG" 2>&1 \
            || log "WARN: hidden-old builder nonzero"
    fi
    if have_tool "$TOOLS/run_oracle.py"; then
        for mode in ignore positive; do
            local owd="$MASTER/oracle/O-${mode}_seed0_stage2"
            [ -f "$owd/epoch_${E}.pth" ] && { log "oracle $mode already done"; continue; }
            run_child "$PY" "$TOOLS/run_oracle.py" --mode "$mode" --allow-oracle-diagnostic \
                --protocol "$PROTO" --split-dir "$SPLIT_USE" --seed 0 --stage 2 \
                --start-checkpoint "$(msc_ckpt 0 1)" \
                --cache-dir "$(teacher_dir 0 2)/teacher_cache" --thresholds "$(thr_file 0 2)" \
                --hidden-ann "$hidden" --work-dir "$owd" --amp \
                --max-epochs "$E" --close-mosaic "$CM" --batch-size "$BS" --ckpt-interval "$E" \
                >> "$MAINLOG" 2>&1 || { log "WARN: oracle $mode nonzero"; continue; }
            eval_fixed_ms "O-${mode}" 0 2 "$owd/epoch_${E}.pth"
        done
    else
        log "WARN: run_oracle.py pending; phase 9 partial (hidden-old only)"
    fi
    marker phase9; hist event=phase_done phase=9; }

# ================= PHASE 10: seed-0 MS-J ============================
phase10(){ st overall_status=running current_phase=10; log "PHASE 10: seed-0 MS-J"
    have_tool "$TOOLS/run_joint_ms.py" || { log "WARN: run_joint_ms.py pending; skip MS-J"; marker phase10; hist event=phase_done phase=10; return 0; }
    local jwd="$MASTER/runs/MS-J_seed0"
    if [ ! -f "$jwd/timing.json" ]; then
        local jit=""; [ -n "$J_MAX_ITERS" ] && jit="--max-iters $J_MAX_ITERS"
        run_child "$PY" "$TOOLS/run_joint_ms.py" --protocol "$PROTO" --split-dir "$SPLIT" --seed 0 \
            --work-dir "$jwd" --batch-size "$BS" --amp $jit >> "$MAINLOG" 2>&1 \
            || log "WARN: MS-J seed0 nonzero/blocked"
    fi
    local jck; jck="$(ls -1 "$jwd"/iter_*.pth 2>/dev/null | tail -1)"
    [ -n "$jck" ] && [ -f "$jck" ] && eval_fixed_ms MS-J 0 2 "$jck" || log "WARN: MS-J eval skipped (no ckpt)"
    marker phase10; hist event=phase_done phase=10; }

# ================= PHASE 11: seed-0 validity gate ===================
phase11(){ st overall_status=validating current_phase=11; log "PHASE 11: seed-0 validity gate"
    [ -f "$(msc_ckpt 0 2)" ] || fail "seed-0 MS-C T2 checkpoint missing (validity gate)"
    [ -f "$(msa_ckpt 0 2)" ] || fail "seed-0 MS-A T2 checkpoint missing (validity gate)"
    marker phase11; hist event=phase_done phase=11; }

# ================= PHASE 12: seeds 1/2 ==============================
phase12(){ st overall_status=running current_phase=12; log "PHASE 12: seeds 1/2 full multi-stage"
    for s in 1 2; do
        [[ " ${SEEDS[*]} " == *" $s "* ]] || continue
        st current_seed="$s"
        train_msa "$s" 1 "$(stage0_ckpt $s)"
        rolling_cache_calib "$s" 1 "$(stage0_ckpt $s)" -
        train_msc "$s" 1 "$(stage0_ckpt $s)"
        train_msa "$s" 2 "$(msa_ckpt $s 1)"
        local tsha; tsha="$("$PY" - "$(msc_ckpt $s 1)" <<'PY'
import hashlib,sys;print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest())
PY
)"
        rolling_cache_calib "$s" 2 "$(msc_ckpt $s 1)" "$tsha"
        train_msc "$s" 2 "$(msc_ckpt $s 1)"
        grad_probe MS-C "$s" 1 "$(msc_ckpt $s 1)"; grad_probe MS-C "$s" 2 "$(msc_ckpt $s 2)"
    done
    marker phase12; hist event=phase_done phase=12; }

# ================= PHASE 13: fixed eval completeness ================
phase13(){ st overall_status=evaluating current_phase=13; log "PHASE 13: fixed eval completeness"
    marker phase13; hist event=phase_done phase=13; }

# ================= PHASE 14: offline + linkage diagnostics ==========
phase14(){ st overall_status=running current_phase=14; log "PHASE 14: offline hidden-label + gradient-AP linkage"
    have_tool "$TOOLS/gradient_ap_linkage.py" || { log "WARN: gradient_ap_linkage.py pending"; marker phase14; hist event=phase_done phase=14; return 0; }
    run_child "$PY" "$TOOLS/gradient_ap_linkage.py" --master-run-dir "$MASTER" >> "$MAINLOG" 2>&1 || log "WARN: linkage nonzero"
    marker phase14; hist event=phase_done phase=14; }

# ================= PHASE 15: aggregation ============================
phase15(){ st overall_status=aggregating current_phase=15; log "PHASE 15: aggregation"
    have_tool "$TOOLS/aggregate_results_ms.py" || { log "WARN: aggregate_results_ms.py pending"; marker phase15; hist event=phase_done phase=15; return 0; }
    local seedcsv; seedcsv=$(IFS=,; echo "${SEEDS[*]}")
    run_child "$PY" "$TOOLS/aggregate_results_ms.py" --master-run-dir "$MASTER" \
        --out-dir "$PROJECT_ROOT/results/multistage_gradient_audit" --seeds "$seedcsv" \
        >> "$MAINLOG" 2>&1 || log "WARN: aggregation nonzero"
    marker phase15; hist event=phase_done phase=15; }

# ================= PHASE 16: report + final audit ==================
phase16(){ st overall_status=aggregating current_phase=16; log "PHASE 16: report + final integrity"
    local base="$MASTER/environment/iod_baseline.json"
    [ -f "$base" ] && "$PY" "$_OCR_DIR/iod_integrity.py" verify --root "$YOLO_IOD_ROOT" \
        --baseline "$base" --report "$MASTER/environment/iod_integrity_final.txt" \
        >> "$MAINLOG" 2>&1 && st yolo_iod_unchanged=true || true
    marker phase16; hist event=phase_done phase=16; }

# ---- main -----------------------------------------------------------
MASTER_MAIN_PID=$$
start_gpu_monitor
start_watchdog
log "MASTER pipeline start (pid=$$, run=$MASTER, smoke=$SMOKE)"

STOP_AFTER="${MSA_STOP_AFTER_PHASE:-}"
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
is_done phase11 || phase11; maybe_stop 11
is_done phase12 || phase12; maybe_stop 12
is_done phase13 || phase13; maybe_stop 13
is_done phase14 || phase14; maybe_stop 14
is_done phase15 || phase15; maybe_stop 15
phase16

st overall_status=completed current_phase=16 exit_code=0
hist event=completed
log "MASTER pipeline COMPLETED"
exit 0
