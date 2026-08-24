"""CPU tests for oracle teacher-miss + target construction (Section 9, tests 35-37)."""
from src.multistage_gradient_audit.oracle_targets import (
    iou_xyxy, compute_teacher_miss, build_oracle_ignore_targets,
    build_oracle_positive_targets,
)


def test_iou_basic():
    assert iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert abs(iou_xyxy([0, 0, 10, 10], [0, 0, 10, 5]) - 0.5) < 1e-9


def test_teacher_miss_classification_and_class_aware():
    hidden = [
        {"box": [0, 0, 10, 10], "class": 3},     # covered by pseudo (same class)
        {"box": [50, 50, 60, 60], "class": 3},    # covered by ignore (same class)
        {"box": [100, 100, 110, 110], "class": 5},  # true MISS
        {"box": [0, 0, 10, 10], "class": 7},      # class mismatch vs pseudo -> MISS
    ]
    pseudo = [{"box": [0, 0, 10, 10], "class": 3}]     # matches hidden[0] only (class 3)
    ignore = [{"box": [50, 50, 60, 60], "class": 3}]   # covers hidden[1]
    current = []
    r = compute_teacher_miss(hidden, pseudo, ignore, current)
    assert r["counts"]["covered_pos"] == 1
    assert r["counts"]["covered_ignore"] == 1
    assert r["counts"]["miss"] == 2
    miss_classes = sorted(int(g["class"]) for g in r["miss"])
    assert miss_classes == [5, 7]           # class-aware: class-7 box not covered by class-3 pseudo
    assert r["counts"]["per_class_miss"] == {5: 1, 7: 1}


def test_current_gt_precedence():
    hidden = [{"box": [0, 0, 10, 10], "class": 2}]
    r = compute_teacher_miss(hidden, [], [], current_gt=[{"box": [0, 0, 10, 10], "class": 2}])
    assert r["counts"]["is_current_gt"] == 1
    assert r["counts"]["miss"] == 0


def test_oracle_ignore_only_adds_misses_to_ignore():
    hidden = [{"box": [100, 100, 110, 110], "class": 5}]
    pseudo = [{"box": [0, 0, 10, 10], "class": 3}]
    ignore = [{"box": [50, 50, 60, 60], "class": 3}]
    r = compute_teacher_miss(hidden, pseudo, ignore, [])
    tgt = build_oracle_ignore_targets(pseudo, ignore, r)
    # pseudo-positives unchanged; exactly one ignore added; no positives added
    assert tgt["pseudo_pos"] == pseudo
    assert tgt["added_ignore_count"] == 1
    assert len(tgt["ignore"]) == len(ignore) + 1
    assert tgt["added_positives"] == []


def test_oracle_positive_adds_positive_and_precedence_over_ignore():
    # a teacher-miss box that overlaps an existing ignore region of the SAME class
    hidden = [{"box": [50, 50, 60, 60], "class": 3}]
    pseudo = []
    # make it a miss: no pseudo; but an ignore region of class 3 overlaps it ->
    # in compute_teacher_miss that would be 'covered_ignore', so to get a MISS we
    # test precedence separately: force a miss then supply overlapping ignore.
    miss = {"miss": [{"box": [50, 50, 60, 60], "class": 3}],
            "covered_pos": [], "covered_ignore": [], "is_current_gt": [],
            "counts": {}}
    ignore = [{"box": [50, 50, 60, 60], "class": 3},   # overlaps the added positive
              {"box": [200, 200, 210, 210], "class": 3}]  # unrelated, kept
    tgt = build_oracle_positive_targets(pseudo, ignore, miss)
    assert tgt["added_positive_count"] == 1
    # overlapping ignore removed for precedence; unrelated ignore kept
    assert tgt["removed_ignore_for_precedence"] == 1
    assert len(tgt["ignore"]) == 1
    assert tgt["ignore"][0]["box"] == [200, 200, 210, 210]
