"""Unit tests for leakage-free threshold calibration (Section 14 items 15-18)."""
import numpy as np

from src.old_label_repair import calibration as C


def _box(x, y, s=20):
    return [x, y, x + s, y + s]


def test_one_to_one_matching_at_050():  # item 15
    # two preds over one GT: only the higher-score one is a TP (one-to-one)
    gt = [_box(0, 0)]
    preds = [_box(1, 1), _box(0, 0)]     # both overlap the GT strongly
    scores = [0.9, 0.8]
    s, tp, n = C.match_one_to_one(preds, scores, gt, iou_thresh=0.5)
    assert n == 1
    assert tp.sum() == 1                 # exactly one TP
    assert tp[0] == True                 # highest score matched first


def test_matching_respects_iou_threshold():
    gt = [_box(0, 0, s=20)]
    preds = [_box(100, 100, s=20)]       # no overlap
    s, tp, n = C.match_one_to_one(preds, [0.9], gt, iou_thresh=0.5)
    assert tp.sum() == 0


def test_precision_recall_curve_monotone_support():
    # 100 preds, higher scores are TP
    scores = np.linspace(0.05, 0.99, 100)
    is_tp = scores > 0.5
    curve = C.precision_recall_curve(scores, is_tp, num_gt=int(is_tp.sum()))
    assert len(curve) == 100
    # precision should be higher at higher thresholds
    assert curve[-1]["precision"] >= curve[0]["precision"]


def test_precision_target_threshold_selection():  # item 16
    # construct: score>=0.7 always TP (precision 1.0); below mixes in FPs
    rng = np.random.default_rng(0)
    hi = np.linspace(0.7, 0.99, 60)      # 60 TPs
    lo_scores = np.linspace(0.1, 0.69, 120)
    lo_tp = np.zeros(120, dtype=bool)
    lo_tp[::4] = True                    # 25% precision region
    scores = np.concatenate([hi, lo_scores])
    is_tp = np.concatenate([np.ones(60, dtype=bool), lo_tp])
    curve = C.precision_recall_curve(scores, is_tp, num_gt=90)
    sel = C.select_thresholds_for_curve(curve, pos_precision=0.90,
                                        ignore_precision=0.50, min_support=20)
    assert sel["ok"], sel
    assert C.DEFAULT_CANDIDATE_FLOOR <= sel["tau_ignore"] < sel["tau_pos"] <= 1.0
    assert sel["pos_precision"] >= 0.90
    assert sel["ignore_precision"] >= 0.50


def test_strict_ordering_enforced_no_epsilon():  # item 18
    # If pos and ignore thresholds would coincide, selection must not fudge.
    # All preds are TP -> precision 1.0 everywhere -> lowest threshold meets both
    # targets -> tau_ignore == tau_pos -> strict ordering fails -> ok False.
    scores = np.linspace(0.1, 0.9, 50)
    is_tp = np.ones(50, dtype=bool)
    curve = C.precision_recall_curve(scores, is_tp, num_gt=50)
    sel = C.select_thresholds_for_curve(curve, pos_precision=0.90,
                                        ignore_precision=0.50, min_support=20)
    assert sel["ok"] is False
    assert "strict_ordering_failed" in sel["reason"]


def test_20_prediction_support_rule_and_global_fallback():  # item 17
    # class A: well supported and separable
    hi = np.linspace(0.7, 0.99, 60)
    lo = np.linspace(0.1, 0.69, 120)
    lo_tp = np.zeros(120, dtype=bool); lo_tp[::4] = True
    A_scores = np.concatenate([hi, lo]); A_tp = np.concatenate([np.ones(60, bool), lo_tp])
    # class B: only 3 predictions -> insufficient support -> must use global fallback
    B_scores = np.array([0.9, 0.8, 0.75]); B_tp = np.array([True, True, True])
    per_class = {
        1: (A_scores, A_tp, 90),
        2: (B_scores, B_tp, 3),
    }
    res = C.calibrate(per_class)
    assert res["ok"], res.get("reason")
    assert 2 in res["fallbacks"]                 # class B used the pooled fallback
    assert "1" in res["tau_pos"] and "2" in res["tau_pos"]
    assert res["global_tau_pos"] is not None


def test_calibration_blocks_when_global_fails():
    # everything precision 1.0 -> strict ordering impossible at class and global
    scores = np.linspace(0.1, 0.9, 40)
    is_tp = np.ones(40, dtype=bool)
    per_class = {1: (scores, is_tp, 40), 2: (np.array([0.5, 0.6]), np.array([True, True]), 2)}
    res = C.calibrate(per_class)
    assert res["ok"] is False
    assert res["reason"]


def test_no_support_no_selection():
    # fewer than min_support preds -> cannot select at class level
    scores = np.array([0.9, 0.8])
    is_tp = np.array([True, True])
    curve = C.precision_recall_curve(scores, is_tp, num_gt=2)
    sel = C.select_thresholds_for_curve(curve, min_support=20)
    assert sel["ok"] is False
