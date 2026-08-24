"""CPU tests: oracle isolation + flag gating (Section 9, tests 32-34, 39).

  * OracleTeacherMissTargets refuses without allow_oracle_diagnostic;
  * run_oracle.py refuses without --allow-oracle-diagnostic (exit 7);
  * build_hidden_old_annotations refuses without the flag (exit 7);
  * valid MS-C (OldObjectLabelRepair) never references a hidden-annotation path, so
    removing/renaming the hidden file cannot affect valid MS-C;
  * main MS-A/MS-C configs reject oracle keys / hidden paths (checks_ms).
"""
import os
import subprocess
import sys

import pytest

from conftest import PROJECT_ROOT  # type: ignore

TOOLS = os.path.join(PROJECT_ROOT, "tools", "multistage_gradient_audit")


def test_oracle_transform_requires_flag():
    from src.multistage_gradient_audit.oracle_transform import OracleTeacherMissTargets
    with pytest.raises(RuntimeError):
        OracleTeacherMissTargets(mode="ignore", allow_oracle_diagnostic=False)
    with pytest.raises(ValueError):
        OracleTeacherMissTargets(mode="bogus", allow_oracle_diagnostic=True)
    # valid construction records the watermark + hidden isolation flags
    t = OracleTeacherMissTargets(mode="positive", allow_oracle_diagnostic=True,
                                 hidden_ann_path="/nonexistent.json", enabled=True)
    a = t.audit()
    assert a["valid_incremental_method"] is False
    assert a["uses_hidden_training_annotations"] is True
    assert "ORACLE DIAGNOSTIC" in a["watermark"]
    assert a["opened_hidden_annotation_file"] is False  # not opened until first call


def test_valid_lr_transform_has_no_hidden_annotation_reference():
    """Valid MS-C uses OldObjectLabelRepair, which never opens a hidden file -> a
    missing hidden file cannot affect valid MS-C (test 39)."""
    from src.old_label_repair.label_repair_transform import OldObjectLabelRepair
    t = OldObjectLabelRepair(enabled=False)
    assert not hasattr(t, "hidden_ann_path")
    assert not hasattr(t, "_hidden")
    # a disabled transform is a no-op regardless of any hidden file existence
    results = {"img": None}
    assert t(results) is results


def test_run_oracle_refuses_without_flag():
    r = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "run_oracle.py"), "--mode", "ignore",
         "--protocol", "x", "--split-dir", "x", "--start-checkpoint", "x",
         "--cache-dir", "x", "--thresholds", "x", "--hidden-ann", "x",
         "--work-dir", "x"],
        capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=120)
    assert r.returncode == 7, (r.returncode, r.stderr[-300:])


def test_build_hidden_old_refuses_without_flag():
    r = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "build_hidden_old_annotations.py"),
         "--protocol", "x", "--split-dir", "x", "--stage", "2"],
        capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=120)
    assert r.returncode == 7, (r.returncode, r.stderr[-300:])


def test_main_configs_reject_oracle_transform_and_hidden_path():
    import yaml
    from src.multistage_gradient_audit.checks_ms import validate_main_config
    for name in ("yolov12s_world_multistage_no_repair.yaml",
                 "yolov12s_world_multistage_rolling_repair.yaml"):
        cfg = yaml.safe_load(open(os.path.join(
            PROJECT_ROOT, "configs/continual", name)))
        # injecting a hidden-training-annotation path must be rejected
        cfg["hidden_training_annotations"] = "data/.../instances_train_stage2_hidden_old.json"
        probs = validate_main_config(cfg)
        assert any("hidden_training_annotations" in p for p in probs), (name, probs)
