"""Unit tests for the fixed evaluation builder (Section 14 items 5, 6)."""
import json
import os

import pytest

from src.old_label_repair import fixed_eval as F

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
PROTO = os.path.join(PROJECT_ROOT, "configs", "continual", "protocols",
                     "loco_coco_40_40.yaml")
FIXED_DIR = os.path.join(PROJECT_ROOT, "data", "continual_protocols",
                         "loco_coco_40_40", "fixed_evaluation")

pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(FIXED_DIR, "fixed_evaluation_manifest.json")),
    reason="fixed evaluation sets not generated yet")


def _manifest():
    with open(os.path.join(FIXED_DIR, "fixed_evaluation_manifest.json")) as f:
        return json.load(f)


def test_three_files_exist():  # item 5
    for name in ("val_old_fixed.json", "val_new_fixed.json", "val_all_fixed.json",
                 "fixed_evaluation_manifest.json"):
        assert os.path.exists(os.path.join(FIXED_DIR, name)), name


def test_manifest_sha256_matches_files():  # item 5 (deterministic hashes)
    man = _manifest()
    for fname, meta in man["files"].items():
        payload = open(os.path.join(FIXED_DIR, fname), "rb").read()
        assert F._sha256_bytes(payload) == meta["sha256"], fname


def test_old_image_set_is_subset_of_all():  # item 6
    man = _manifest()
    old = set(man["files"]["val_old_fixed.json"]["image_ids"])
    new = set(man["files"]["val_new_fixed.json"]["image_ids"])
    allids = set(man["files"]["val_all_fixed.json"]["image_ids"])
    assert old.issubset(allids)
    assert new.issubset(allids)
    assert allids == (old | new)
    assert man["image_set_overlaps"]["all_equals_old_union_new"] is True


def test_old_and_new_classes_disjoint_and_40_each():
    man = _manifest()
    old = set(man["class_lists"]["old"]["coco_ids"])
    new = set(man["class_lists"]["new"]["coco_ids"])
    assert len(old) == 40 and len(new) == 40
    assert old.isdisjoint(new)


def test_original_coco_ids_preserved():
    # old fixed set must only contain the 40 old coco ids as categories
    man = _manifest()
    with open(os.path.join(FIXED_DIR, "val_old_fixed.json")) as f:
        coco = json.load(f)
    cat_ids = {c["id"] for c in coco["categories"]}
    assert cat_ids == set(man["class_lists"]["old"]["coco_ids"])
    # every annotation belongs to an old category
    for a in coco["annotations"][:1000]:
        assert a["category_id"] in cat_ids


def test_pycocotools_can_load_fixed_sets():
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    for name in ("val_old_fixed.json", "val_new_fixed.json", "val_all_fixed.json"):
        c = COCO(os.path.join(FIXED_DIR, name))
        assert len(c.getImgIds()) > 0
        assert len(c.getCatIds()) > 0


def test_regeneration_is_deterministic(tmp_path):  # item 5
    man = _manifest()
    ok, diffs = F.verify_determinism(PROTO, str(tmp_path / "regen"), man, stage=1)
    assert ok, diffs


def test_leakage_statement_present():
    man = _manifest()
    assert "training" in man["leakage_statement"].lower()
    assert man["source_val_sha256"]
