# Frozen-teacher threshold calibration (Phase 3)

Implemented in `src/old_label_repair/calibration.py` (pure logic, unit-tested).
Status: **logic implemented + unit-tested**; wiring to real teacher predictions on
the fixed stage-0 validation set is done by the Phase-2/3 tool (see
`execution_status_and_plan.md`).

## No-leakage inputs
Calibration reads ONLY the fixed stage-0 validation data + old-class ground truth
(the same fixed old set frozen in Phase 1). It never reads stage-1 hidden old
annotations, stage-1 new annotations, test data, final AP, or C/D results.

## Rule (Section 7)
Class-aware one-to-one matching at `match_iou = 0.50` (greedy by descending score;
each GT consumed once). For each old class c:
- `tau_pos[c]`  = lowest score threshold with empirical precision ≥ 0.90
- `tau_ignore[c]` = lowest score threshold with empirical precision ≥ 0.50
subject to the strict `candidate_floor(0.05) ≤ tau_ignore < tau_pos ≤ 1.0`.

Support: a class threshold is valid only with ≥ 20 retained predictions at that
threshold. Under-supported / failing classes fall back to a **pooled old-class
global pair** calibrated by the same rules. **No epsilon fudge** is ever
introduced. If the global pair also fails precision/support/ordering,
`calibrate()` returns `ok=False` and C/D launch is BLOCKED.

Thresholds may differ by seed (teacher differs) but within a seed C and D use the
exact same threshold file + cache.

## API
- `match_one_to_one(pred_boxes, pred_scores, gt_boxes, iou_thresh=0.5)`
- `precision_recall_curve(scores, is_tp, num_gt, candidate_floor)`
- `select_thresholds_for_curve(curve, pos_precision, ignore_precision, ...)`
- `calibrate({class_id: (scores, is_tp, num_gt)}) -> threshold-file dict`

## Frozen threshold file (to be written by the Phase-3 tool)
per-class `tau_pos`/`tau_ignore`, pooled fallbacks, support counts, precision/recall
at both thresholds, threshold-selection curves, class/category mappings, teacher +
validation checksums, calibration script/config checksums, a proof that stage-1
hidden old annotations were not read, and a locked sha256 consumed by training.
Held-out pseudo-label precision/recall (overall, per class, S/M/L) are reported
before training as evaluation (not tuning).

## Tests (`tests/old_label_repair/test_calibration.py`)
one-to-one matching @0.50; IoU-threshold respect; precision-target selection;
strict ordering (no epsilon); 20-prediction support rule + global fallback;
blocking when global fails; no-support ⇒ no selection.
