# Results

Aggregated by `scripts/object_crop_replay/summarize_results.py` (Phase 10) into
`results/object_crop_replay/`:
- `summary.csv` — per (condition, seed): AP_old/new/all, AP50/75, AP_s/m/l,
  forgetting, train time, peak GPU MB, replay insertions.
- `summary_by_stage.csv` — mean±std over seeds per condition.
- `per_class_comparison.csv` — per-class AP: no_replay vs replay + delta.
- `comparison.md` — the report (aggregate table, effect of replay, conclusion).
- `figures/` — AP_old/new/all by condition, forgetting, AP_small/medium/large,
  per-old-class AP delta, replay class/size distributions, training-time and
  peak-GPU-memory comparisons.

## Regeneration
```bash
source scripts/object_crop_replay/project_env.sh && source .venv-object-crop-replay/bin/activate
python scripts/object_crop_replay/summarize_results.py \
    --master-run-dir <master-run-dir> --out results/object_crop_replay --seeds 0,1,2
```

## Reporting discipline (Section 30)
The report states conservatively whether replay: improves old-class retention
(AP_old); damages new-class learning (AP_new); improves AP_all; helps
particular object sizes; adds acceptable overhead; is consistent across seeds.
It does **not** exaggerate. Absolute numbers carry the documented leakage
caveat (COCO-pretrained backbone init); the A-vs-B comparison is controlled.

## Status
Numbers are produced by the detached master pipeline after training completes.
Until then `comparison.md` notes that aggregation is pending. Model architecture,
YOLOv12s details, checkpoint provenance, protocol/class split, vocabulary
behaviour, dataset statistics, stage/seed counts, threats to validity and the
boundary-audit outcome are recorded in the report and in `docs/`.
