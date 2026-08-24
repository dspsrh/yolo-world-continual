"""Tests for the label-repair transform + extended method audit
(Section 14 items 25/27/28/31/34/39/40/49)."""
import hashlib
import json
import os

import numpy as np
import pytest


def _make_fake_cache(cache_dir, img_id=9):
    os.makedirs(cache_dir, exist_ok=True)
    rec = {
        "image_id": img_id, "image_path_id": f"{img_id}.jpg",
        "width": 640, "height": 480, "num_candidates": 3,
        "candidates": [
            {"box_xyxy": [300, 300, 360, 360], "score": 0.90, "class_name": "bus",
             "original_category_id": 6, "internal_stage0_id": 5, "cumulative_id": 5},
            {"box_xyxy": [400, 100, 460, 160], "score": 0.40, "class_name": "bus",
             "original_category_id": 6, "internal_stage0_id": 5, "cumulative_id": 5},
            {"box_xyxy": [10, 10, 30, 30], "score": 0.10, "class_name": "bus",
             "original_category_id": 6, "internal_stage0_id": 5, "cumulative_id": 5},
        ],
    }
    line = json.dumps(rec, sort_keys=True, separators=(",", ":"))
    payload = (line + "\n").encode("utf-8")
    with open(os.path.join(cache_dir, "candidates.jsonl"), "wb") as f:
        f.write(payload)
    manifest = {"schema_version": 1, "seed": 0,
                "candidates_sha256_no_timestamp": hashlib.sha256(payload).hexdigest()}
    with open(os.path.join(cache_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f)


def _make_thresholds(path):
    tf = {"ok": True, "tau_pos": {"5": 0.70}, "tau_ignore": {"5": 0.30},
          "global_tau_pos": 0.65, "global_tau_ignore": 0.30,
          "locked_sha256": "deadbeef"}
    with open(path, "w") as f:
        json.dump(tf, f)


def test_transform_attaches_pseudo_and_ignore(tmp_path):  # items 25/27/28
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    cache = str(tmp_path / "cache")
    _make_fake_cache(cache, img_id=9)
    thr = str(tmp_path / "thresholds.json")
    _make_thresholds(thr)

    t = OldObjectLabelRepair(cache_dir=cache, thresholds_path=thr, enabled=True)
    results = {
        "img": np.zeros((480, 640, 3), dtype=np.uint8),
        "img_id": 9,
        "gt_bboxes": np.array([[100.0, 100.0, 200.0, 200.0]]),   # current new GT
        "gt_bboxes_labels": np.array([45], dtype=np.int64),
        "gt_ignore_flags": np.array([False]),
    }
    out = t(results)
    boxes = out["gt_bboxes"]
    labels = out["gt_bboxes_labels"]
    flags = out["gt_ignore_flags"]
    assert boxes.shape[0] == 3         # 1 current + 1 pseudo + 1 ignore
    assert list(labels) == [45, 5, 5]
    assert list(flags) == [False, False, True]   # pseudo not ignored, ignore flagged


def test_transform_current_gt_precedence(tmp_path):  # item 23 via transform
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    cache = str(tmp_path / "cache")
    _make_fake_cache(cache, img_id=9)
    # move current GT to overlap the high-conf pseudo box -> pseudo suppressed
    thr = str(tmp_path / "thresholds.json")
    _make_thresholds(thr)
    t = OldObjectLabelRepair(cache_dir=cache, thresholds_path=thr, enabled=True)
    results = {
        "img": np.zeros((480, 640, 3), dtype=np.uint8),
        "img_id": 9,
        "gt_bboxes": np.array([[300.0, 300.0, 360.0, 360.0]]),  # overlaps pseudo
        "gt_bboxes_labels": np.array([45], dtype=np.int64),
        "gt_ignore_flags": np.array([False]),
    }
    out = t(results)
    labels = list(out["gt_bboxes_labels"])
    # the high-conf pseudo (class 5 at 300..360) must be suppressed by current GT
    assert labels.count(5) <= 1  # only the ignore box (400..460) may remain


def test_transform_disabled_is_noop(tmp_path):  # item 34 (A/B unaffected)
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    cache = str(tmp_path / "cache")
    _make_fake_cache(cache)
    thr = str(tmp_path / "thresholds.json")
    _make_thresholds(thr)
    t = OldObjectLabelRepair(cache_dir=cache, thresholds_path=thr, enabled=False)
    results = {"img": np.zeros((480, 640, 3), np.uint8), "img_id": 9,
               "gt_bboxes": np.array([[100.0, 100.0, 200.0, 200.0]]),
               "gt_bboxes_labels": np.array([45], dtype=np.int64),
               "gt_ignore_flags": np.array([False])}
    out = t(results)
    assert out["gt_bboxes"].shape[0] == 1


def test_transform_no_candidates_is_noop(tmp_path):
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    cache = str(tmp_path / "cache")
    _make_fake_cache(cache, img_id=9)
    thr = str(tmp_path / "thresholds.json")
    _make_thresholds(thr)
    t = OldObjectLabelRepair(cache_dir=cache, thresholds_path=thr, enabled=True)
    results = {"img": np.zeros((480, 640, 3), np.uint8), "img_id": 12345,  # not in cache
               "gt_bboxes": np.array([[100.0, 100.0, 200.0, 200.0]]),
               "gt_bboxes_labels": np.array([45], dtype=np.int64),
               "gt_ignore_flags": np.array([False])}
    out = t(results)
    assert out["gt_bboxes"].shape[0] == 1


def test_transform_blocks_on_not_ok_thresholds(tmp_path):
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    cache = str(tmp_path / "cache")
    _make_fake_cache(cache)
    thr = str(tmp_path / "thresholds.json")
    with open(thr, "w") as f:
        json.dump({"ok": False, "block_reason": "calibration failed"}, f)
    t = OldObjectLabelRepair(cache_dir=cache, thresholds_path=thr, enabled=True)
    results = {"img": np.zeros((480, 640, 3), np.uint8), "img_id": 9,
               "gt_bboxes": np.array([[100.0, 100.0, 200.0, 200.0]]),
               "gt_bboxes_labels": np.array([45], dtype=np.int64),
               "gt_ignore_flags": np.array([False])}
    with pytest.raises(RuntimeError):
        t(results)


# ---- method audit extension ------------------------------------------------

def _cfg(head_type="YOLOWorldHeadLabelRepair", transforms=None):
    return {
        "model": {"type": "YOLOWorldDetector",
                  "backbone": {"text_model": {"type": "HuggingCLIPLanguageBackbone"}},
                  "bbox_head": {"type": head_type}},
        "train_cfg": {"type": "EpochBasedTrainLoop"},
        "train_dataloader": {"dataset": {"pipeline": transforms or [
            {"type": "OldObjectLabelRepair"}, {"type": "RandomLoadText"}]}},
        "custom_hooks": [],
    }


def test_audit_allows_label_repair_head_and_transform():  # items 40/49
    from src.old_label_repair.method_audit_ext import audit_config_lr
    rep = audit_config_lr(_cfg(), label_repair_cfg={
        "online_teacher": False, "refresh_cache_during_training": False,
        "confidence_weighted_loss": False, "positive_loss_weight": 1.0})
    assert rep["violations"] == [], rep["violations"]
    assert rep["info"]["label_repair_transform_present"] is True


def test_audit_flags_online_teacher():
    from src.old_label_repair.method_audit_ext import audit_config_lr
    rep = audit_config_lr(_cfg(), label_repair_cfg={"online_teacher": True})
    assert any("online_teacher" in v for v in rep["violations"])


def test_audit_flags_forbidden_transform():
    from src.old_label_repair.method_audit_ext import audit_config_lr
    rep = audit_config_lr(_cfg(transforms=[{"type": "RandomLoadTextUnknown"},
                                           {"type": "RandomLoadText"}]))
    assert any("forbidden transform" in v for v in rep["violations"])


def test_audit_flags_bad_head_type():
    from src.old_label_repair.method_audit_ext import audit_config_lr
    rep = audit_config_lr(_cfg(head_type="TeacherDistillHead"))
    assert any("bbox_head.type" in v for v in rep["violations"])
