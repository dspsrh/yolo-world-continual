"""CPU tests: protocol freeze, 3-stage fixed eval, scoped configs, teacher vocab,
home-boundary path guard. No GPU / no mmengine model build.
"""
import json
import os

import pytest
import yaml

from conftest import PROJECT_ROOT  # type: ignore

PROTO_YAML = os.path.join(PROJECT_ROOT, "configs/continual/protocols/loco_coco_40_20_20.yaml")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data/continual_protocols/loco_coco_40_20_20")
MANIFEST = os.path.join(SPLIT_DIR, "protocol_manifest.yaml")
FIXED_DIR = os.path.join(SPLIT_DIR, "fixed_evaluation")
CFG_DIR = os.path.join(PROJECT_ROOT, "configs/continual")

EXPECTED_HASH = "a6bafcd0b7f7c7904d315308c0cb9327f1d26aaa908f33625d49cff34ff2f552"


# ---------------------------------------------------------------- paths / guard
def test_home_boundary_paths():
    from path_guard import assert_safe_write_path, is_safe_write_path  # type: ignore
    hr = os.path.realpath(os.environ["HOME_REAL"])
    pr = os.path.realpath(PROJECT_ROOT)
    iod = os.path.realpath(os.environ["YOLO_IOD_ROOT"])
    assert pr.startswith(hr + "/")
    assert iod.startswith(hr + "/")
    assert pr != iod
    # writable target inside PROJECT_ROOT is OK
    assert is_safe_write_path(os.path.join(pr, "runs/multistage_gradient_audit/x"))
    # writes into YOLO_IOD_ROOT and outside HOME must be rejected
    assert not is_safe_write_path(os.path.join(iod, "x"))
    assert not is_safe_write_path("/tmp/x")
    assert not is_safe_write_path("/etc/x")
    with pytest.raises(Exception):
        assert_safe_write_path(os.path.join(iod, "x"))


# ---------------------------------------------------------------- protocol
def test_protocol_manifest_frozen_and_verified():
    m = yaml.safe_load(open(MANIFEST))
    assert m["verification"]["passed"] is True
    assert m["verification"]["problems"] == []
    assert m["pairwise_disjoint"] is True
    assert all(v == 0 for v in m["pairwise_train_image_overlap"].values())
    assert m["complete_protocol_hash"] == EXPECTED_HASH
    assert [len(m["task_groups"][k]) for k in ("T0", "T1", "T2")] == [40, 20, 20]


def test_task_groups_disjoint_union_80():
    m = yaml.safe_load(open(MANIFEST))
    all_names, seen = [], set()
    for k in ("T0", "T1", "T2"):
        for n in m["task_groups"][k]:
            assert n not in seen, f"{n} duplicated across task groups"
            seen.add(n)
            all_names.append(n)
    assert len(all_names) == 80
    assert len(seen) == 80


def test_hidden_old_counts_present_and_aged():
    m = yaml.safe_load(open(MANIFEST))
    t = m["hidden_old_object_counts_by_transition"]
    assert t["T0->T1"]["hidden_old_gt_boxes_total"] > 0
    # at T1->T2 the hidden old objects span age 1 (T1) AND age 2 (T0)
    ages = t["T1->T2"]["by_class_age"]
    assert set(ages.keys()) == {"1", "2"}
    assert ages["1"] > 0 and ages["2"] > 0


def test_protocol_class_order_matches_iod_g_40_20():
    """Recovered order must equal yolo_iod g_40_20 (read-only, ast-parsed)."""
    from freeze_protocol_manifest import extract_group_from_iod  # type: ignore
    iod = os.path.join(os.environ["YOLO_IOD_ROOT"], "YOLO-IOD/script/loco_coco_split.py")
    if not os.path.exists(iod):
        pytest.skip("yolo_iod not present")
    groups = extract_group_from_iod(iod, "g_40_20")
    m = yaml.safe_load(open(MANIFEST))
    assert m["task_groups"]["T0"] == list(groups[0])
    assert m["task_groups"]["T1"] == list(groups[1])
    assert m["task_groups"]["T2"] == list(groups[2])


# ---------------------------------------------------------------- fixed eval
def test_fixed_eval_sets_exist_and_consistent():
    man = json.load(open(os.path.join(FIXED_DIR, "fixed_evaluation_manifest.json")))
    files = man["files"]
    for f in ("val_task0_fixed.json", "val_task1_fixed.json", "val_task2_fixed.json",
              "val_seen_after_t0_fixed.json", "val_seen_after_t1_fixed.json",
              "val_all80_fixed.json"):
        assert f in files, f
        assert os.path.exists(os.path.join(FIXED_DIR, f))
    # task0 == seen_after_t0 (both are the 40 T0 classes)
    assert files["val_task0_fixed.json"]["sha256"] == files["val_seen_after_t0_fixed.json"]["sha256"]
    # class counts per set
    assert len(files["val_seen_after_t1_fixed.json"]["category_contiguous_ids"]) == 60
    assert len(files["val_all80_fixed.json"]["category_contiguous_ids"]) == 80
    # every subset is a subset of all80
    assert all(man["image_set_checks"].values())


def test_fixed_eval_categories_have_contiguous_ids():
    d = json.load(open(os.path.join(FIXED_DIR, "val_seen_after_t1_fixed.json")))
    for c in d["categories"]:
        assert "contiguous_id" in c
    ids = sorted(int(c["contiguous_id"]) for c in d["categories"])
    assert ids == list(range(60))


# ---------------------------------------------------------------- configs
MAIN_CFGS = [
    "yolov12s_world_multistage_no_repair.yaml",
    "yolov12s_world_multistage_rolling_repair.yaml",
    "yolov12s_world_multistage_joint_upper_bound.yaml",
]
DIAG_CFGS = [
    "diagnostics/yolov12s_world_oracle_ignore.yaml",
    "diagnostics/yolov12s_world_oracle_positive.yaml",
    "diagnostics/gradient_audit_v2.yaml",
]


@pytest.mark.parametrize("name", MAIN_CFGS + DIAG_CFGS)
def test_configs_validate(name):
    from src.multistage_gradient_audit.checks_ms import validate_config_file
    probs = validate_config_file(os.path.join(CFG_DIR, name))
    assert probs == [], probs


def test_main_config_rejects_oracle_key():
    from src.multistage_gradient_audit.checks_ms import validate_main_config
    cfg = yaml.safe_load(open(os.path.join(CFG_DIR, MAIN_CFGS[0])))
    cfg["oracle"] = {"hidden_gt_treatment": "ignore_only"}
    probs = validate_main_config(cfg)
    assert any("oracle" in p for p in probs)


def test_main_config_rejects_enabled_replay():
    from src.multistage_gradient_audit.checks_ms import validate_main_config
    cfg = yaml.safe_load(open(os.path.join(CFG_DIR, MAIN_CFGS[1])))
    cfg["replay"] = {"enabled": True}
    probs = validate_main_config(cfg)
    assert any("replay" in p for p in probs)


def test_main_config_rejects_backbone_freeze_change():
    from src.multistage_gradient_audit.checks_ms import validate_main_config
    cfg = yaml.safe_load(open(os.path.join(CFG_DIR, MAIN_CFGS[0])))
    cfg["trainable_modules"]["vision_backbone"] = False   # unauthorized control change
    probs = validate_main_config(cfg)
    assert any("vision_backbone" in p for p in probs)


def test_protocol_hash_mismatch_detected():
    from src.multistage_gradient_audit.checks_ms import validate_main_config
    cfg = yaml.safe_load(open(os.path.join(CFG_DIR, MAIN_CFGS[0])))
    cfg["protocol_complete_hash"] = "deadbeef"
    probs = validate_main_config(cfg)
    assert any("protocol_complete_hash" in p for p in probs)
