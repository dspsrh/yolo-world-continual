"""Unit tests for three-way label repair core logic (Section 14 items 20-28)."""
import numpy as np

from src.old_label_repair import label_repair_core as L


THRESH = {"tau_pos": {5: 0.70, 9: 0.60}, "tau_ignore": {5: 0.30, 9: 0.25},
          "global_tau_pos": 0.65, "global_tau_ignore": 0.30}


def _cand(cid, score, box):
    return {"contiguous_id": cid, "score": score, "box_xyxy": box}


def test_high_confidence_is_pseudo_positive():  # item 20
    r = L.repair_image([_cand(5, 0.9, [10, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 1
    assert r.counts["ignore"] == 0
    assert list(r.pseudo_labels) == [5]
    assert r.pseudo_boxes.shape == (1, 4)


def test_medium_confidence_is_ignore():  # item 21
    r = L.repair_image([_cand(5, 0.45, [10, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.counts["ignore"] == 1
    assert r.counts["pseudo_positive"] == 0
    assert list(r.ignore_labels) == [5]


def test_low_confidence_is_background():  # item 22
    r = L.repair_image([_cand(5, 0.2, [10, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 0
    assert r.counts["ignore"] == 0
    assert r.counts["background"] == 1
    assert r.pseudo_boxes.shape[0] == 0 and r.ignore_boxes.shape[0] == 0


def test_below_candidate_floor_is_background():
    r = L.repair_image([_cand(5, 0.04, [10, 10, 50, 50])], [], (640, 640), THRESH,
                       candidate_floor=0.05)
    assert r.counts["background"] == 1


def test_boundary_exactly_tau_pos_is_pseudo():
    r = L.repair_image([_cand(5, 0.70, [10, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 1


def test_boundary_exactly_tau_ignore_is_ignore():
    r = L.repair_image([_cand(5, 0.30, [10, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.counts["ignore"] == 1


def test_current_gt_precedence_suppresses_pseudo():  # item 23
    # pseudo box heavily overlaps a current-stage GT box -> suppressed
    gt = [[10, 10, 50, 50]]
    r = L.repair_image([_cand(5, 0.95, [12, 12, 52, 52])], gt, (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 0
    assert any("overlaps_current_gt" in k for k in r.suppressions)


def test_current_gt_precedence_keeps_non_overlapping():
    gt = [[10, 10, 50, 50]]
    r = L.repair_image([_cand(5, 0.95, [400, 400, 460, 460])], gt, (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 1


def test_clipping_and_invalid_box_rejection():  # item 24
    # non-finite
    r = L.repair_image([_cand(5, 0.9, [np.nan, 10, 50, 50])], [], (640, 640), THRESH)
    assert r.rejections.get("non_finite") == 1
    # zero area
    r = L.repair_image([_cand(5, 0.9, [10, 10, 10, 50])], [], (640, 640), THRESH)
    assert r.rejections.get("below_min_size") == 1 or r.rejections.get("zero_area_after_clip") == 1
    # fully out of bounds
    r = L.repair_image([_cand(5, 0.9, [700, 700, 720, 720])], [], (640, 640), THRESH)
    assert r.rejections.get("out_of_bounds") == 1
    # below min size after clip
    r = L.repair_image([_cand(5, 0.9, [0, 0, 2, 2])], [], (640, 640), THRESH)
    assert r.rejections.get("below_min_size") == 1


def test_clipping_partial_box_is_clipped_to_image():
    r = L.repair_image([_cand(5, 0.9, [-20, -20, 60, 60])], [], (640, 640), THRESH)
    assert r.counts["pseudo_positive"] == 1
    b = r.pseudo_boxes[0]
    assert b[0] >= 0 and b[1] >= 0 and b[2] <= 640 and b[3] <= 640


def test_ignore_mask_only_covers_ignore_regions():  # item 27
    ig = np.array([[100, 100, 200, 200]], dtype=np.float64)
    priors = np.array([[150, 150], [50, 50], [199.9, 199.9], [200.1, 150]])
    m = L.ignore_mask_for_priors(priors, ig)
    assert list(m) == [True, False, True, False]


def test_global_fallback_thresholds_used_when_class_missing():
    thr = {"tau_pos": {}, "tau_ignore": {},
           "global_tau_pos": 0.65, "global_tau_ignore": 0.30}
    r = L.repair_image([_cand(7, 0.9, [10, 10, 50, 50])], [], (640, 640), thr)
    assert r.counts["pseudo_positive"] == 1


def test_source_id_constants():
    assert L.SOURCE_NEW_GT == 0
    assert L.SOURCE_PSEUDO_OLD == 1
    assert L.SOURCE_REPLAY_OLD == 2
    assert L.SOURCE_NAMES[L.SOURCE_PSEUDO_OLD] == "pseudo_old"


def test_determinism_same_input_same_output():
    cands = [_cand(5, 0.9, [10, 10, 50, 50]), _cand(9, 0.8, [100, 100, 160, 160]),
             _cand(5, 0.45, [300, 300, 360, 360])]
    r1 = L.repair_image(cands, [], (640, 640), THRESH)
    r2 = L.repair_image(list(reversed(cands)), [], (640, 640), THRESH)
    assert np.allclose(np.sort(r1.pseudo_boxes, axis=0), np.sort(r2.pseudo_boxes, axis=0))
    assert r1.counts == r2.counts
