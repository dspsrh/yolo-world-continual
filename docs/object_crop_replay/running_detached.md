# Running Detached (Cursor-independent)

The experiment runs as a detached OS-level process that survives closing
Cursor, the Cursor terminal, and the SSH session.

## Launch
```bash
cd ~/yolo_world_test
bash scripts/object_crop_replay/launch_detached.sh
# -> prints the <master-run-dir> and verifies detachment
```
Launcher priority (Section 25): **existing tmux** → `setsid`+`nohup` → `nohup`.
tmux uses `TMUX_TMPDIR=~/yolo_world_test/.local_runtime/tmux` and a named
session `object-replay-<timestamp>`; logs go to `<master-run-dir>/launcher.log`
and `<master-run-dir>/pipeline.log`. Identity files saved: `launcher.pid`,
`master.pid`, `tmux_session.txt` (or `launcher.pgid`/`launcher.sid` for
setsid), `launch_command.txt`, `launch_method.txt`.

## Status
```bash
bash scripts/object_crop_replay/status.sh <master-run-dir>
```
Shows process/tmux health, phase/condition/seed/stage, latest checkpoint & AP
metrics, GPU utilization/memory, disk, replay-memory size, last update, last 30
log lines, boundary status, and YOLO_IOD_ROOT integrity.

## Follow logs
```bash
bash scripts/object_crop_replay/tail_logs.sh <master-run-dir>
```

## Stop (safe, identity-verified)
```bash
bash scripts/object_crop_replay/stop.sh <master-run-dir>
```
Verifies the recorded pid's cmdline matches `master_pipeline.sh <this run>`
before signalling. tmux: SIGTERM the master pid (graceful), then kill only that
session. setsid/nohup: SIGTERM the recorded **process group**, wait, then
SIGKILL after a 60 s timeout. Never uses broad kills; refuses on identity
mismatch / PID reuse.

## Resume (idempotent)
```bash
bash scripts/object_crop_replay/resume_detached.sh <master-run-dir>
```
Relaunches the **same** run dir; the master pipeline detects completed phases,
validates existing outputs, skips completed valid work, resumes incomplete
training where safe, and re-runs evaluation without retraining when possible.
Completed checkpoints and logs are preserved (never overwritten).

## Closing Cursor
After `SAFE_TO_CLOSE_CURSOR.txt` exists and detachment is verified, you may
close Cursor / the terminal / SSH and disconnect. The pipeline keeps running.
The Cursor agent does **not** continue coding after Cursor closes; only the
predetermined scripts execute.
