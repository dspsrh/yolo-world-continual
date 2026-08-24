# Master Pipeline

Single entry point: `scripts/object_crop_replay/master_pipeline.sh
<master-run-dir>`. Sources `project_env.sh` + `path_guard.sh`. Idempotent and
resumable (state markers under `<run>/state/` + output-existence checks). No
manual intervention between phases.

## Phases
- **0 Init:** validate roots; create run dir; save git/home-boundary/IOD state;
  init `master_status.json`; lockfile prevents duplicate execution.
- **1 Environment:** activate venv; validate sys.prefix; PyTorch + A100 +
  GPU-occupancy checks (`validate_environment.sh`).
- **2 Repo+ckpt:** confirm YOLO_IOD_ROOT unchanged; checkpoint provenance;
  dataset readable; writable paths local.
- **3 Protocol:** generate (if absent) + validate stage annotations, mappings,
  cumulative vocab, statistics, eval class sets.
- **4 Tests:** run the unit-test suite.
- **5 Smoke:** short no-replay + replay training, eval, preview validation.
- **6 Disk + base stage:** write `disk_space_plan.md` (block if insufficient);
  per seed train+eval **stage 0** (shared) and build the stage-0→1 replay
  snapshot.
- **7 Full no-replay:** per seed, remaining stages train+eval (load prev ckpt).
- **8 Full replay:** per seed, remaining stages train+eval with replay; build
  next snapshot if more stages remain.
- **9 Final eval:** completeness check; re-eval missing metrics.
- **10 Aggregation:** `summarize_results.py` → CSVs, plots, `comparison.md`;
  final home-boundary + IOD audit; mark completed.

## Status / state (Section 24)
- `master_status.json` (atomic via `status_util.py`): master_run_id,
  launcher/master pid, pgid, sid, tmux session, launch/update time,
  overall_status, current phase/condition/seed/stage, last_completed_*,
  latest checkpoint/metrics, last_error, exit_code, home_boundary_valid,
  yolo_iod_unchanged.
- Statuses: initializing, validating, smoke_testing, running, evaluating,
  aggregating, completed, failed, stopped, stalled.
- Phase markers in `state/`; every transition appended to `phase_history.jsonl`.

## Monitoring & safety (Section 29)
- GPU monitor: `nvidia-smi ... -l 30` → `gpu_monitor.csv` (pid saved; stopped
  by traps).
- Watchdog: periodic disk check; marks `stalled` and stops safely before
  checkpoint corruption if free disk < 5 GB.
- Traps `SIGTERM`/`SIGINT`: flush logs, save state, stop monitor/child, mark
  `stopped`.

## Run-directory layout
```
<master>/master_status.json  phase_history.jsonl  pipeline.log  launcher.log
        disk_space_plan.md    gpu_monitor.csv      home_boundary_manifest.json
        state/  environment/  smoke/
        runs/stage0_seed{S}/            (+ eval_stage0/)
        runs/no_replay_seed{S}_stage1/  (+ eval_stage1/)
        runs/replay_seed{S}_stage1/     (+ replay_memory/, eval_stage1/, replay_statistics.json)
        results/comparison.md
        SAFE_TO_CLOSE_CURSOR.txt
```
Each training run dir also holds `resolved_config.py`, `run_manifest.json`,
`method_audit.json`, `timing.json`, `gpu_peak.json`, checkpoints, logs.
