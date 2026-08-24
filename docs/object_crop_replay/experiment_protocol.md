# Experiment Protocol & Fair-Comparison Controls

## Conditions
- **A (no_replay):** `configs/continual/yolov12s_world_no_replay.yaml`
- **B (replay):** `configs/continual/yolov12s_world_object_replay.yaml`
- The two configs are **identical except the `replay` block**.

## Held identical between A and B (Section 14)
Source commit; model architecture + YOLOv12s backbone + CLIP text encoder;
stage vocabulary (cumulative texts); initialization (per-seed stage-0
checkpoint); stage order; dataset annotations + category mappings; optimizer
(AdamW), lr (2e-4), scheduler (linear, lr_factor 0.01), weight decay (0.05);
image size (640); batch size (16); epoch count (20); optimizer-step count
(replay never adds steps); number of workers + `persistent_workers=False`;
trainable/frozen modules; precision (AMP fp16); evaluation thresholds
(`CocoMetric`, proposal_nums (100,1,10)); seeds; GPU (device 0); validation
set; evaluation implementation; checkpoint interval (5); early stopping (none);
data-loader shuffling; normal-augmentation RNG. **Only replay differs.**

## Stage-1 sharing per seed (Section 14.1)
- For each seed S, one protocol-safe **stage-0** checkpoint
  (`runs/stage0_seed{S}`) is trained once and **reused** by both conditions.
- Not reused across seeds (each seed trains its own stage-0). Checkpoint
  checksums recorded per run manifest.

## Effective training-object count
- Replay increases old-object exposure; the number of replay insertions is
  logged (`replay_statistics.json`) and the effective old-object count is
  reported. Both conditions iterate the **same images/steps**.

## Seeds & sequence (Section 19)
- Seeds **0, 1, 2** (publication-quality) unless a documented resource blocker
  prevents it.
- Pre-flight: home boundary → environment → GPU occupancy → disk estimate →
  protocol dry-run/validate → tests → one-batch GPU → no-replay smoke → replay
  smoke → eval smoke → previews.
- Per seed: stage-0 train+eval (shared) → build stage-0→1 replay snapshot →
  {A: stage-1 no-replay train+eval} and {B: stage-1 replay train+eval}.

## Metrics saved per seed/stage (Section 16)
AP_old, AP_new, AP_all, AP50, AP75, AP_small/medium/large, per-class AP;
#old/#new/#cumulative classes; forgetting; training time; eval time; peak GPU
memory; average GPU utilization (gpu_monitor.csv); model/trainable parameter
counts; checkpoint size; replay payload/metadata/total bytes; #replay crops;
replay insertions by class and size; placement failures + reasons; total
optimizer steps; effective training-object count.

## Resource-failure policy (Section 20)
Do not silently change experimental settings on OOM/instability. On resource
failure: stop the affected run, preserve logs, record the failure, propose a
fair change, apply it to **both** conditions, regenerate configs, rerun. Fail
immediately on non-finite loss/grads, corrupt checkpoints, invalid targets.
