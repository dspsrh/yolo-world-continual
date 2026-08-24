"""Config validity + placeholder scan (Section 14 items 50)."""
import os

import pytest

from src.old_label_repair import checks as CH

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
CFG = os.path.join(PROJECT_ROOT, "configs", "continual")

C = os.path.join(CFG, "yolov12s_world_label_repair.yaml")
D = os.path.join(CFG, "yolov12s_world_object_replay_label_repair.yaml")
J = os.path.join(CFG, "yolov12s_world_joint_upper_bound.yaml")


def test_configs_exist():
    for p in (C, D, J):
        assert os.path.exists(p), p


def test_c_label_repair_invariants():
    cfg = CH.load_condition_config(C)
    assert cfg["condition"] == "label_repair"
    assert cfg["replay"]["enabled"] is False
    CH.assert_label_repair_invariants(cfg)


def test_d_has_replay_and_label_repair():
    cfg = CH.load_condition_config(D)
    assert cfg["condition"] == "object_replay_label_repair"
    assert cfg["replay"]["enabled"] is True
    assert cfg["replay"]["memory_budget_mb"] == 100
    CH.assert_label_repair_invariants(cfg)


def test_c_and_d_differ_only_in_replay():  # item 36 (config level)
    c = CH.load_condition_config(C)
    d = CH.load_condition_config(D)
    assert c["label_repair"] == d["label_repair"]      # identical label repair
    assert c["schedule"] == d["schedule"]
    assert c["replay"]["enabled"] is False and d["replay"]["enabled"] is True


def test_j_is_honestly_labelled_not_oracle():
    cfg = CH.load_condition_config(J)
    assert cfg["joint"]["enabled"] is True
    assert cfg["joint"]["is_leakage_free_oracle"] is False
    assert cfg["joint"]["num_classes"] == 80


def test_no_unresolved_placeholders_in_configs_and_code():  # item 50
    hits = CH.scan_placeholders([
        C, D, J,
        os.path.join(PROJECT_ROOT, "src", "old_label_repair"),
        os.path.join(PROJECT_ROOT, "tools", "old_label_repair"),
    ])
    # allow none
    assert hits == [], f"unresolved placeholders: {hits[:5]}"


def test_scan_placeholders_detects_tokens(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("path: YOUR_PATH\nother: <fill-me-in>\n")
    hits = CH.scan_placeholders([str(bad)])
    kinds = {h["kind"] for h in hits}
    assert "YOUR_PATH" in kinds
    assert "angle_template" in kinds
