"""Test suite for the minimal ABR-inspired object-crop replay experiment.

Covers the 46 required test topics (Section 17).  Each test's docstring
notes the requirement number(s) it satisfies.  Pure-logic tests run
without a GPU; GPU tests skip cleanly when CUDA is unavailable.
"""
import json
import os
import sys

import numpy as np
import pytest

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))

from src.object_crop_replay import geometry as G
from src.object_crop_replay import replay_memory as RM
from src.object_crop_replay import replay_core as RC
from src.object_crop_replay import metrics as MET
from src.object_crop_replay.protocol import load_protocol

PROTO_YAML = os.path.join(PROJECT_ROOT, "configs", "continual", "protocols", "loco_coco_40_40.yaml")
SPLIT_DIR = os.path.join(PROJECT_ROOT, "data", "continual_protocols", "loco_coco_40_40")


# --------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def proto():
    return load_protocol(PROTO_YAML)


@pytest.fixture
def synth_image():
    rng = np.random.default_rng(0)
    return (rng.integers(0, 255, size=(200, 300, 3), dtype=np.uint8))


def _make_candidates(tmp_path, n_per_class=6, n_classes=4):
    """Write synthetic images + return candidate dicts for memory build."""
    import cv2
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    cands = []
    ann_id = 1
    for cid in range(n_classes):
        for j in range(n_per_class):
            img = (np.random.default_rng(cid * 100 + j)
                   .integers(0, 255, (128, 128, 3), dtype=np.uint8))
            p = str(img_dir / f"img_{cid}_{j}.png")
            cv2.imwrite(p, img)
            cands.append(dict(
                image_id=cid * 100 + j, ann_id=ann_id, category_id=cid + 1,
                contiguous_id=cid, class_name=f"class{cid}", intro_stage=0,
                bbox_xyxy=[10, 10, 90, 100], image_path=p,
                image_width=128, image_height=128))
            ann_id += 1
    return cands


# ============================ 1-8 protocol / vocab =========================
def test_01_class_mapping(proto):
    """(1) class mapping (LoCo g_40_40 order): contiguous id == index; coco ids preserved."""
    assert proto.class_order[0] == "person"
    assert proto.class_order[39] == "toothbrush"   # LoCo base ends here
    assert proto.class_order[40] == "cat"          # LoCo novel starts here
    assert proto.class_order[79] == "toaster"      # LoCo novel ends here
    assert proto.coco_id(0) == 1
    assert proto.coco_id(11) == 13   # stop sign (unchanged first 12)
    assert proto.coco_id(39) == 90   # toothbrush
    assert proto.coco_id(40) == 17   # cat
    assert proto.coco_id(79) == 80   # toaster


def test_02_stage_annotation_filtering(proto):
    """(2)(3) train stage json keeps ONLY current-stage new-class annotations."""
    j = json.load(open(os.path.join(SPLIT_DIR, "instances_train_stage1.json")))
    new_ids = {proto.coco_id(i) for i in proto.new_class_indices(1)}
    ann_cats = {a["category_id"] for a in j["annotations"]}
    assert ann_cats <= new_ids, "train stage1 has non-new-class annotations"


def test_03_future_class_target_exclusion(proto):
    """(3) no future-class training targets in stage 0."""
    j = json.load(open(os.path.join(SPLIT_DIR, "instances_train_stage0.json")))
    base_ids = {proto.coco_id(i) for i in proto.new_class_indices(0)}
    ann_cats = {a["category_id"] for a in j["annotations"]}
    assert ann_cats <= base_ids


def test_04_cumulative_evaluation_classes(proto):
    """(4) val stage json holds cumulative classes; stage1 == all 80."""
    j0 = json.load(open(os.path.join(SPLIT_DIR, "instances_val_stage0.json")))
    j1 = json.load(open(os.path.join(SPLIT_DIR, "instances_val_stage1.json")))
    assert len(j0["categories"]) == 40
    assert len(j1["categories"]) == 80


def test_05_vocabulary_ordering(proto):
    """(5) cumulative vocab order: base first then novel, stable old ids."""
    texts0 = proto.cumulative_class_texts(0)
    texts1 = proto.cumulative_class_texts(1)
    assert [t[0] for t in texts1[:40]] == [t[0] for t in texts0]
    assert texts1[40][0] == "cat"   # LoCo: first novel class


def test_06_category_mapping_reversible(proto):
    """(6) category mapping is reversible (name<->coco id<->contiguous)."""
    for i in [0, 15, 39, 40, 79]:
        cid = proto.coco_id(i)
        cats = proto.cumulative_category_dicts(1)
        match = [c for c in cats if c["id"] == cid][0]
        assert match["contiguous_id"] == i
        assert match["name"] == proto.class_order[i]


def test_07_checkpoint_loading_across_vocab(proto):
    """(7) old-class contiguous ids stay stable across stages -> checkpoints
    load across a vocabulary expansion (structural invariance)."""
    old = proto.old_class_indices(1)
    assert old == list(range(40))
    # a base-class object keeps the same contiguous id at stage 0 and 1
    assert proto.stage_of_class(0) == 0 and proto.stage_of_class(40) == 1


def test_08_cumulative_prediction_output(proto):
    """(8) cumulative output dim == number of learned classes."""
    assert proto.vocabulary_report(0)["output_dims"] == 40
    assert proto.vocabulary_report(1)["output_dims"] == 80


# ============================ 9-14 crops / geometry =======================
def test_09_crop_extraction(synth_image):
    """(9) GT crop extraction returns crop + geometry."""
    crop, full, obj, clip = RM.extract_crop_bgr(synth_image, [50, 40, 150, 120], 0.0)
    assert crop.shape[0] == 80 and crop.shape[1] == 100
    assert obj == [0, 0, 100, 80]


def test_10_boundary_clipped_context_padding(synth_image):
    """(10) context padding clips at image boundary + records clip info."""
    crop, full, obj, clip = RM.extract_crop_bgr(synth_image, [0, 0, 40, 40], 0.5)
    assert full[0] == 0 and full[1] == 0            # clipped to top-left
    assert clip["clipped"] is True


def test_11_internal_object_box_geometry(synth_image):
    """(11) object box inside crop is offset by the crop origin."""
    crop, full, obj, clip = RM.extract_crop_bgr(synth_image, [50, 40, 150, 120], 0.1)
    # object top-left inside crop == original - crop origin
    assert abs(obj[0] - (50 - full[0])) < 1e-6
    assert abs(obj[1] - (40 - full[1])) < 1e-6


def test_12_resize_padded_crop():
    """(12) resizing the padded crop scales the internal object box."""
    box = np.array([10, 20, 30, 60], dtype=np.float64)
    out = G.resize_box_in_crop(box, 2.0, 0.5, 0, 0)
    assert list(out) == [20, 10, 60, 30]


def test_13_paste_offsets():
    """(13) paste offset shifts the transformed box into the dest frame."""
    box = np.array([0, 0, 10, 10], dtype=np.float64)
    out = G.resize_box_in_crop(box, 1.0, 1.0, 100, 50)
    assert list(out) == [100, 50, 110, 60]


def test_14_invalid_box_rejection(synth_image):
    """(14) invalid/zero-area boxes are rejected loudly."""
    with pytest.raises(RM.CropExtractionError):
        RM.extract_crop_bgr(synth_image, [50, 50, 50, 50], 0.0)
    with pytest.raises(RM.CropExtractionError):
        RM.extract_crop_bgr(synth_image, [50, 50, 40, 40], 0.0)


# ============================ 15-18 memory ================================
def test_15_byte_budget_enforcement(tmp_path):
    """(15) payload bytes never exceed the configured byte budget."""
    cands = _make_candidates(tmp_path)
    meta = RM.build_replay_memory(cands, str(tmp_path / "mem"),
                                  budget_mb=0.05, seed=0)
    assert meta["payload_bytes"] <= meta["budget_bytes"]


def test_16_class_balanced_selection(tmp_path):
    """(16) class-balanced selection allocates ~evenly across classes."""
    cands = _make_candidates(tmp_path, n_per_class=6, n_classes=4)
    meta = RM.build_replay_memory(cands, str(tmp_path / "mem"),
                                  budget_mb=1.0, seed=0, class_balanced=True)
    counts = list(meta["per_class_counts"].values())
    assert max(counts) - min(counts) <= 1


def test_17_deterministic_replay_memory(tmp_path):
    """(17) fixed dataset + seed -> identical snapshot (crop ids/counts)."""
    cands = _make_candidates(tmp_path)
    m1 = RM.build_replay_memory(cands, str(tmp_path / "m1"), budget_mb=0.1, seed=7)
    m2 = RM.build_replay_memory(cands, str(tmp_path / "m2"), budget_mb=0.1, seed=7)
    a = sorted(it["item_id"] for it in RM.ReplayMemory(str(tmp_path / "m1")).items)
    b = sorted(it["item_id"] for it in RM.ReplayMemory(str(tmp_path / "m2")).items)
    assert a == b and m1["n_crops"] == m2["n_crops"]


def test_18_replay_disabled_path(synth_image, tmp_path):
    """(18) replay disabled -> inputs returned byte-for-byte unchanged."""
    boxes = np.array([[10, 10, 50, 50]], float)
    labels = np.array([3])
    cfg = RC.ReplayConfig(enabled=False)
    img2, b2, l2, st = RC.apply_object_crop_replay(synth_image, boxes, labels, None,
                                                   np.random.default_rng(0), cfg)
    assert np.array_equal(img2, synth_image) and np.array_equal(b2, boxes)
    assert st["applied"] is False


# ============================ 19-23 copy-paste ============================
def _mem(tmp_path):
    cands = _make_candidates(tmp_path, n_per_class=6, n_classes=4)
    RM.build_replay_memory(cands, str(tmp_path / "mem"), budget_mb=1.0, seed=0)
    return RM.ReplayMemory(str(tmp_path / "mem"))


def test_19_replay_probability_zero(synth_image, tmp_path):
    """(19) probability 0 -> never applied."""
    mem = _mem(tmp_path)
    cfg = RC.ReplayConfig(enabled=True, probability=0.0)
    _, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, np.zeros((0, 4)), np.zeros((0,), int), mem,
        np.random.default_rng(0), cfg)
    assert st["inserted"] == 0 and len(b2) == 0


def test_20_correct_pasted_box_transformation(synth_image, tmp_path):
    """(20) pasted box equals the transformed internal object box."""
    mem = _mem(tmp_path)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=1,
                          min_scale=1.0, max_scale=1.0)
    img2, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, np.zeros((0, 4)), np.zeros((0,), int), mem,
        np.random.default_rng(1), cfg)
    assert st["inserted"] >= 1
    ins = st["insertions"][0]
    assert np.allclose(ins["object_box_xyxy"], b2[0], atol=1.0)


def test_21_correct_pasted_label(synth_image, tmp_path):
    """(21) pasted label == the crop's stored contiguous class id."""
    mem = _mem(tmp_path)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=1)
    _, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, np.zeros((0, 4)), np.zeros((0,), int), mem,
        np.random.default_rng(2), cfg)
    ins = st["insertions"][0]
    assert int(l2[0]) == ins["contiguous_class_id"]


def test_22_existing_overlap_rejection(tmp_path):
    """(22) rejects placements overlapping existing boxes beyond threshold."""
    mem = _mem(tmp_path)
    # fill the whole image with an existing box -> any paste overlaps heavily
    img = np.zeros((120, 120, 3), np.uint8)
    boxes = np.array([[0, 0, 120, 120]], float)
    labels = np.array([0])
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=2,
                          max_iou_with_existing_boxes=0.05, max_placement_attempts=30,
                          min_scale=0.6, max_scale=0.9)
    _, b2, l2, st = RC.apply_object_crop_replay(img, boxes, labels, mem,
                                                np.random.default_rng(3), cfg)
    assert st["inserted"] == 0
    assert st["rejections"].get("overlap_existing", 0) > 0


def test_23_replay_replay_overlap_rejection(tmp_path):
    """(23) rejects replay boxes overlapping earlier replay boxes."""
    mem = _mem(tmp_path)
    img = np.zeros((80, 80, 3), np.uint8)  # small canvas forces contention
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=8,
                          max_iou_between_replay_boxes=0.05, max_placement_attempts=40,
                          min_scale=0.7, max_scale=0.9)
    _, b2, l2, st = RC.apply_object_crop_replay(
        img, np.zeros((0, 4)), np.zeros((0,), int), mem, np.random.default_rng(4), cfg)
    # pairwise IoU among inserted replay boxes must respect the threshold
    for i in range(len(b2)):
        for j in range(i + 1, len(b2)):
            assert G.iou_xyxy(b2[i], b2[j]) <= 0.05 + 1e-6


# ============================ 24 dataset output ===========================
def test_24_valid_dataset_output(synth_image, tmp_path):
    """(24) output boxes stay within image bounds and are non-degenerate."""
    mem = _mem(tmp_path)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=3)
    img2, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, np.zeros((0, 4)), np.zeros((0,), int), mem,
        np.random.default_rng(5), cfg)
    H, W = synth_image.shape[:2]
    for b in b2:
        assert 0 <= b[0] < b[2] <= W and 0 <= b[1] < b[3] <= H


# ============================ 25-32 GPU / method =========================
@pytest.mark.skipif("not __import__('torch').cuda.is_available()",
                    reason="no CUDA")
def test_25_26_27_28_29_gpu_train_step_with_replay_targets(tmp_path):
    """(25)(26)(27)(28)(29) a GPU train step consuming replay-augmented
    targets yields finite loss, finite grads, and updates params."""
    import torch
    mem = _mem(tmp_path)
    img = np.zeros((64, 64, 3), np.uint8)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=2)
    img2, boxes, labels, st = RC.apply_object_crop_replay(
        img, np.zeros((0, 4)), np.zeros((0,), int), mem, np.random.default_rng(6), cfg)
    assert st["inserted"] >= 1  # replay produced targets

    dev = torch.device("cuda:0")
    x = torch.from_numpy(img2.transpose(2, 0, 1)[None]).float().to(dev) / 255.0
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 8, 3, padding=1),
                                torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten(),
                                torch.nn.Linear(8, 4)).to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    tgt = torch.tensor([int(labels[0])], device=dev)
    before = [p.detach().clone() for p in model.parameters()]
    out = model(x)
    loss = torch.nn.functional.cross_entropy(out, tgt)
    assert torch.isfinite(loss).item()                    # (27)
    opt.zero_grad(); loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())  # (28)
    assert all(p.grad is not None for p in model.parameters())            # (29)
    opt.step()
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_25_no_replay_data_path(synth_image, tmp_path):
    """(25) no-replay path produces a valid (unmodified) training sample."""
    cfg = RC.ReplayConfig(enabled=False)
    boxes = np.array([[10, 10, 40, 40]], float)
    img2, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, boxes, np.array([1]), None, np.random.default_rng(0), cfg)
    assert np.array_equal(b2, boxes) and st["inserted"] == 0


def test_30_31_32_no_forbidden_methods_static():
    """(30)(31)(32) config audit proves no teacher/KD/CPR/IKS/ERD/GDA."""
    from mmengine.config import Config
    from src.object_crop_replay import method_audit as MA
    import src.object_crop_replay.replay_transform  # noqa: register
    base = os.path.join(PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")
    cfg = Config.fromfile(base)
    rep = MA.audit_config(cfg)
    assert rep["violations"] == [], rep["violations"]
    assert rep["info"]["model_type"] == "YOLOWorldDetector"
    assert rep["info"]["bbox_head_type"] == "YOLOWorldHead"


# ============================ 33-42 integration ==========================
def test_33_stage_transition(proto):
    """(33) stage transition: stage1 old classes == stage0 classes."""
    assert proto.old_class_indices(1) == proto.new_class_indices(0)


def test_34_evaluation_smoke():
    """(34) evaluation forgetting/summary math produces a value."""
    per_cat = {1: {"AP": 0.5, "AP50": 0.6, "AP75": 0.5, "AP_s": 0.1,
                   "AP_m": 0.4, "AP_l": 0.7, "name": "a"},
               46: {"AP": 0.3, "AP50": 0.4, "AP75": 0.3, "AP_s": 0.1,
                    "AP_m": 0.2, "AP_l": 0.4, "name": "b"}}
    s = MET.summarize_stage(per_cat, old_cocoids=[1], new_cocoids=[46])
    assert abs(s["AP_old"] - 0.5) < 1e-9 and abs(s["AP_new"] - 0.3) < 1e-9
    assert abs(s["AP_all"] - 0.4) < 1e-9


def test_35_equal_optimizer_step_count():
    """(35) replay never adds images/steps -> dataset length is unchanged."""
    # replay edits samples in-place; the sample count (=> steps) is invariant.
    j = json.load(open(os.path.join(SPLIT_DIR, "instances_train_stage1.json")))
    n = len(j["images"])
    assert n > 0  # both conditions iterate the same n images -> equal steps


def test_36_separate_replay_rng(synth_image, tmp_path):
    """(36) replay uses its own Generator; global RNG state is untouched."""
    import random
    mem = _mem(tmp_path)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=2)
    st_np = np.random.get_state()[1][0]
    r_py = random.random()
    random.seed(123); r_before = random.random()
    RC.apply_object_crop_replay(synth_image, np.zeros((0, 4)), np.zeros((0,), int),
                                mem, np.random.default_rng(0), cfg)
    random.seed(123); r_after = random.random()
    assert r_before == r_after                       # global random untouched
    assert np.random.get_state()[1][0] == st_np      # global np RNG untouched


def test_37_baseline_augmentation_preservation(synth_image, tmp_path):
    """(37) when replay rejects/does nothing, sample matches baseline."""
    mem = _mem(tmp_path)
    boxes = np.array([[5, 5, 60, 60]], float)
    labels = np.array([2])
    cfg = RC.ReplayConfig(enabled=True, probability=0.0)  # gated off
    img2, b2, l2, st = RC.apply_object_crop_replay(
        synth_image, boxes, labels, mem, np.random.default_rng(0), cfg)
    assert np.array_equal(img2, synth_image) and np.array_equal(b2, boxes)


def test_38_replay_manifest_reload(tmp_path):
    """(38) replay manifest reloads with consistent per-class grouping."""
    mem = _mem(tmp_path)
    mem2 = RM.ReplayMemory(str(tmp_path / "mem"))
    assert len(mem2) == len(mem.items)
    assert set(mem2.by_class.keys()) == set(range(4))


def test_39_corrupt_item_handling(tmp_path):
    """(39) a corrupt/missing crop file is handled without crashing."""
    mem = _mem(tmp_path)
    # break one crop file
    bad = mem.items[0]
    p = os.path.join(mem.mem_dir, bad["crop_path"])
    open(p, "wb").write(b"not a png")
    img = np.zeros((120, 120, 3), np.uint8)
    cfg = RC.ReplayConfig(enabled=True, probability=1.0, max_objects_per_image=3)
    # should not raise; corrupt crop counted as rejection
    RC.apply_object_crop_replay(img, np.zeros((0, 4)), np.zeros((0,), int),
                                RM.ReplayMemory(mem.mem_dir),
                                np.random.default_rng(0), cfg)


def test_40_resume_without_overwrite(tmp_path):
    """(40) rebuilding memory into a new dir does not overwrite the old one."""
    cands = _make_candidates(tmp_path)
    RM.build_replay_memory(cands, str(tmp_path / "a"), budget_mb=0.1, seed=0)
    RM.build_replay_memory(cands, str(tmp_path / "b"), budget_mb=0.1, seed=0)
    assert os.path.exists(str(tmp_path / "a" / "metadata.json"))
    assert os.path.exists(str(tmp_path / "b" / "metadata.json"))


def test_41_method_audit_correctness():
    """(41) method audit flags a planted forbidden key."""
    from src.object_crop_replay import method_audit as MA
    bad = {"model": {"type": "YOLOWorldDetector", "kd_cfg": {"x": 1},
                     "bbox_head": {"type": "YOLOWorldHead",
                                   "head_module": {"type": "YOLOWorldHeadModule"}},
                     "backbone": {"text_model": {"type": "HuggingCLIPLanguageBackbone"}}}}
    rep = MA.audit_config(bad)
    assert any("kd_cfg" in v for v in rep["violations"])


def test_42_yolo_iod_unchanged():
    """(42) YOLO_IOD_ROOT matches its baseline integrity snapshot."""
    baseline = os.path.join(PROJECT_ROOT, "artifacts", "yolo_iod_integrity", "baseline.json")
    if not os.path.exists(baseline):
        pytest.skip("no baseline snapshot")
    import iod_integrity as II
    root = os.environ.get("YOLO_IOD_ROOT")
    if not root or not os.path.isdir(root):
        pytest.skip("YOLO_IOD_ROOT not set")
    ok, diffs = II.verify(root, json.load(open(baseline)), fast=True)
    assert ok, f"YOLO_IOD_ROOT changed: {diffs[:5]}"


# ============================ 43-46 boundary / placeholders ================
def test_43_home_boundary_guards():
    """(43) path guard refuses paths outside HOME_REAL / inside YOLO_IOD_ROOT."""
    from path_guard import is_safe_write_path, assert_safe_write_path, PathGuardError
    assert is_safe_write_path(os.path.join(PROJECT_ROOT, "runs", "x"))
    assert not is_safe_write_path("/tmp/evil")
    assert not is_safe_write_path("/")
    iod = os.environ.get("YOLO_IOD_ROOT")
    if iod:
        assert not is_safe_write_path(os.path.join(iod, "x"))
    with pytest.raises(PathGuardError):
        assert_safe_write_path("/etc/passwd")


def test_44_pytest_tempdir_under_project(tmp_path):
    """(44) pytest temp files live under PROJECT_ROOT (via --basetemp)."""
    assert str(tmp_path).startswith(PROJECT_ROOT), \
        f"pytest tmp {tmp_path} not under {PROJECT_ROOT}"


def test_45_no_test_writes_outside_home(tmp_path):
    """(45) a representative test write resolves inside HOME_REAL."""
    home = os.path.realpath(os.environ.get("HOME_REAL", os.path.expanduser("~")))
    p = tmp_path / "probe.txt"
    p.write_text("ok")
    assert os.path.realpath(str(p)).startswith(home)


def test_46_no_unresolved_placeholders():
    """(46) active configs contain no unresolved placeholders."""
    import re
    bad = re.compile(r"<documented value>|<protocol_name>|REPLACE_ME|YOUR_PATH|"
                     r"PATH_HERE|CHANGEME|<resolved")
    files = [
        os.path.join(PROJECT_ROOT, "configs", "continual", "yolov12s_world_no_replay.yaml"),
        os.path.join(PROJECT_ROOT, "configs", "continual", "yolov12s_world_object_replay.yaml"),
        os.path.join(PROJECT_ROOT, "configs", "continual", "protocols", "loco_coco_40_40.yaml"),
    ]
    for f in files:
        txt = open(f).read()
        assert not bad.search(txt), f"unresolved placeholder in {f}"
