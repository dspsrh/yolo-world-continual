"""Tests for run_stage_lr pipeline-insertion helpers (Section 14 items 25/36)."""
import importlib.util
import os

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))


def _load_driver():
    path = os.path.join(PROJECT_ROOT, "tools", "old_label_repair", "run_stage_lr.py")
    spec = importlib.util.spec_from_file_location("run_stage_lr", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


D = _load_driver()
LR = {"type": "OldObjectLabelRepair"}


def test_insert_after_loadann_flat():
    pipe = [{"type": "LoadImageFromFile"}, {"type": "LoadAnnotations"},
            {"type": "RandomLoadText"}]
    D._insert_after_loadann(pipe, LR)
    types = [t["type"] for t in pipe]
    assert types == ["LoadImageFromFile", "LoadAnnotations",
                     "OldObjectLabelRepair", "RandomLoadText"]


def test_insert_after_loadann_recurses_into_pre_transform():
    pipe = [
        {"type": "LoadImageFromFile"},
        {"type": "LoadAnnotations"},
        {"type": "MultiModalMosaic", "pre_transform": [
            {"type": "LoadImageFromFile"}, {"type": "LoadAnnotations"}]},
    ]
    D._insert_after_loadann(pipe, LR)
    # main pipeline
    assert pipe[2]["type"] == "OldObjectLabelRepair"
    # mosaic sub-pipeline
    mosaic = [t for t in pipe if t["type"] == "MultiModalMosaic"][0]
    sub_types = [t["type"] for t in mosaic["pre_transform"]]
    assert sub_types == ["LoadImageFromFile", "LoadAnnotations", "OldObjectLabelRepair"]


def test_insert_after_loadann_no_double_insert():
    pipe = [{"type": "LoadAnnotations"}, {"type": "OldObjectLabelRepair"}]
    D._insert_after_loadann(pipe, LR)
    assert [t["type"] for t in pipe].count("OldObjectLabelRepair") == 1


def test_find_idx_and_set_randomloadtext():
    pipe = [{"type": "RandomLoadText", "num_neg_samples": (1, 1),
             "max_num_samples": 1}]
    assert D._find_idx(pipe, "RandomLoadText") == 0
    D._set_randomloadtext(pipe, 80)
    assert pipe[0]["num_neg_samples"] == (80, 80)
    assert pipe[0]["max_num_samples"] == 80


def test_conditions_constant():
    assert D.CONDITIONS == ("label_repair", "object_replay_label_repair")
