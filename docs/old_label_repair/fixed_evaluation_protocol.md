# Fixed publication-controlled evaluation (Phase 1)

Implemented in `src/old_label_repair/fixed_eval.py`; executed per checkpoint by
`tools/old_label_repair/evaluate_fixed.py`. Status: **implemented, unit-tested,
GPU-smoke-validated** (the full A/B/C/D re-evaluation sweep is driven by the
detached master pipeline).

## Why
The completed OCR run evaluated the stage-0 checkpoint on the base-40 validation
images (`instances_val_stage0.json`) but the stage-1 finals on the cumulative-80
images (`instances_val_stage1.json`). The old-class image set therefore differed
between the two, so `F_fixed` was not measured on an identical old set. Phase 1
freezes one old/new/all evaluation set used for BOTH stage-0 and every final
checkpoint.

## Artifacts
`data/continual_protocols/loco_coco_40_40/fixed_evaluation/`:

| File | images | annotations | sha256 (prefix) |
|---|---|---|---|
| `val_old_fixed.json` | 3862 | 22810 | `fd2a7cae2722` |
| `val_new_fixed.json` | 2413 | 13971 | `78de13ba4477` |
| `val_all_fixed.json` | 4952 | 36781 | `88c2c0c2c073` |
| `fixed_evaluation_manifest.json` | — | — | records all below |

Cross-checks: `all == old ∪ new`; old ⊂ all; new ⊂ all; 1323 images contain both.
The annotation counts exactly match the read-only yolo_iod reference val split
(part0 = 22810 old anns; part1 = 36781 total), confirming the annotation sets are
identical. Original COCO category ids preserved; internal ids = protocol
contiguous ids.

## Determinism
Images/annotations sorted by id; categories ordered by contiguous id; canonical
JSON serializer (sorted keys, compact). `--verify-determinism-dir` regenerates
into a second project-local temp dir and compares content + sha256 (validated:
identical). Unit test `test_fixed_eval.py::test_regeneration_is_deterministic`.

## Manifest contents (Section 5)
source val sha256, protocol-config sha256, per-set image ids, category
lists (names, coco ids, contiguous ids), instances per class, S/M/L counts (overall
and per class), image-set overlaps, generation command, and an explicit leakage
statement: construction reads ONLY the source validation annotations + the fixed
protocol class split — no training data / hidden annotation influences it.

## Two prompt modes (Section 5), no threshold/NMS/img-size changes
1. **old_only** — prompt the 40 old classes (`coco_class_texts_stage0.json`),
   run over `val_old_fixed.json` → `AP_old` (retention, no novel-prompt
   competition) + `AP_old_{S,M,L}`.
2. **cumulative** — prompt all 80 classes (`coco_class_texts_stage1.json`), one
   forward pass over the union `val_all_fixed.json`; the dumped detections carry
   correct COCO ids, so per-category AP is computed against each fixed GT json:
   old→`val_old_fixed`, new→`val_new_fixed`, all→`val_all_fixed`.

Derived quantities:
- `F_fixed = AP_old(stage0, fixed old) − AP_old(final, fixed old)`.
- `competition_gap = AP_old(old_only) − AP_old(cumulative)`.

Per-category AP is read directly from the COCOeval precision tensor
(`src/object_crop_replay/metrics.py`), the same validated code the OCR report
used; per-category values were confirmed identical to mmengine's `CocoMetric`
during the GPU smoke (e.g. person 0.607, bus 0.950, bear 1.0). Because all 40 old
classes are present in the full old set, `AP_old` (mean over the 40 old classes)
equals COCOeval's category-mean.

## Runner usage
```
python tools/old_label_repair/evaluate_fixed.py \
    --protocol configs/continual/protocols/loco_coco_40_40.yaml \
    --checkpoint <run>/epoch_20.pth \
    --prompt-mode {old_only|cumulative} \
    --out-dir <run>/fixed_eval_<mode>   # [--max-images N for smoke]
```
Writes `fixed_metrics_<mode>.json` (checkpoint sha256, prompt order, evaluator
settings, per-set AP incl. old S/M/L) + `dets.bbox.json` + `per_class` tables.
