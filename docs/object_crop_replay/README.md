# Minimal ABR-inspired Object-Crop Replay for YOLOv12s-backbone YOLO-World

A controlled class-incremental object-detection experiment that isolates the
effect of **minimal, class-balanced object-crop replay** on catastrophic
forgetting, using the YOLOv12s-backbone YOLO-World model from
`yolo_world_test` under the COCO 40+40 protocol recovered from `yolo_iod`.

**Research question.** Does minimal class-balanced object-crop replay reduce
catastrophic forgetting in a YOLOv12s-backbone YOLO-World model compared with
sequential training without replay?

**Two conditions (identical except replay).**
- **A — no replay:** sequential fine-tuning across stages.
- **B — replay:** the same, plus minimal ABR-inspired object-crop replay.

This is a **minimal ABR-inspired object-crop replay baseline**, *not* a
reproduction of ABR. See [`method_origin.md`](method_origin.md).

## Documents
| file | contents |
|---|---|
| [method_origin.md](method_origin.md) | ABR attribution, simplifications, YOLO adaptations, engineering safeguards |
| [incremental_protocol.md](incremental_protocol.md) | recovered COCO 40+40 protocol, class split, mappings, eval, forgetting |
| [repository_audit.md](repository_audit.md) | audit of `yolo_world_test` and `yolo_iod` |
| [home_boundary_audit.md](home_boundary_audit.md) | `$HOME` write-boundary audit |
| [environment.md](environment.md) / [environment_resolution.md](environment_resolution.md) | venv, GPU, dependency locking |
| [implementation.md](implementation.md) | replay memory/format/geometry, RNG separation, transform insertion point, configs |
| [experiment_protocol.md](experiment_protocol.md) | fair-comparison controls, seeds, metrics |
| [master_pipeline.md](master_pipeline.md) | the 11-phase detached master pipeline |
| [running_detached.md](running_detached.md) | launch / status / tail / stop / resume |
| [results.md](results.md) | how results are aggregated + regenerated |
| [troubleshooting.md](troubleshooting.md) | common issues |

## Quick start (single A100)
```bash
cd ~/yolo_world_test
bash scripts/object_crop_replay/setup_venv.sh            # build local venv
bash scripts/object_crop_replay/launch_detached.sh       # launch full experiment detached
bash scripts/object_crop_replay/status.sh <master-run-dir>
```

## Layout (all under `~/yolo_world_test`)
```
configs/continual/            experiment + protocol configs
src/object_crop_replay/       replay memory/core/transform, protocol, metrics, method audit
tools/continual/              split generation, replay-memory build, run_stage, previews
scripts/object_crop_replay/   env, guards, venv, validation, master pipeline, detached tooling, tests
tests/object_crop_replay/     unit tests (46 topics)
data/continual_protocols/     generated per-stage COCO annotations + class texts
runs/object_crop_replay/      master runs, checkpoints, replay memory, logs
results/object_crop_replay/   aggregated CSVs, plots, comparison report
artifacts/object_crop_replay_preview/  replay previews + index.html
docs/object_crop_replay/      this documentation
```
