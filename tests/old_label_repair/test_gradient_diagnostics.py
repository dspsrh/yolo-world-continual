"""Tests for gradient-diagnostics pure logic (Section 14 items 43/44)."""
import torch

from src.old_label_repair import gradient_diagnostics as G


def test_classify_param_late_backbone():
    assert G._classify_param("backbone.image_model.backbone_layers.4.conv.weight") == "late_backbone"
    assert G._classify_param("backbone.image_model.backbone_layers.8.x") == "late_backbone"
    assert G._classify_param("backbone.image_model.backbone_layers.2.x") == "other"


def test_classify_param_heads():
    assert G._classify_param("bbox_head.head_module.cls_contrasts.0.logit_scale") == "cls_head"
    assert G._classify_param("bbox_head.head_module.cls_preds.1.0.conv.weight") == "cls_head"
    assert G._classify_param("bbox_head.head_module.reg_preds.2.2.weight") == "box_dfl_head"


def test_classify_param_neck_levels():
    assert G._classify_param("neck.top_down_layers.1.main_conv.conv.weight") == "neck_p3"
    assert G._classify_param("neck.top_down_layers.0.x") == "neck_p4"
    assert G._classify_param("neck.bottom_up_layers.1.x") == "neck_p5"
    assert G._classify_param("neck.reduce_layers.0.x") == "neck_shared"


def test_no_objectness_group():
    # the head has no objectness branch; the grouping must not invent one
    groups = ("late_backbone", "neck_p3", "neck_p4", "neck_p5", "neck_shared",
              "cls_head", "box_dfl_head", "other")
    for name in ("bbox_head.head_module.cls_preds.0.x",
                 "bbox_head.head_module.reg_preds.0.x"):
        assert G._classify_param(name) in groups


def test_pair_record_null_for_absent_source():  # item 44
    ga = torch.randn(10)
    rec = G._pair_record("cls_head", "L_pseudo", "L_replay", ga, None, 123)
    assert rec["status"] == "null"
    assert rec["cosine"] is None
    assert rec["reason"] == "missing_source_gradient"
    assert rec["norm_a"] is not None and rec["norm_b"] is None


def test_pair_record_cosine_and_conflict():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([-1.0, 0.0, 0.0])       # opposite -> conflict
    rec = G._pair_record("cls_head", "L_new", "L_pseudo", a, b, 3)
    assert rec["status"] == "ok"
    assert abs(rec["cosine"] - (-1.0)) < 1e-6
    assert rec["conflict"] is True
    c = torch.tensor([1.0, 0.0, 0.0])
    rec2 = G._pair_record("cls_head", "L_new", "L_pseudo", a, c, 3)
    assert rec2["conflict"] is False
    assert abs(rec2["cosine"] - 1.0) < 1e-6


def test_gt_source_padded():
    bboxes_labels = torch.tensor([[0, 5, 1, 1, 2, 2], [0, 6, 3, 3, 4, 4],
                                  [1, 7, 5, 5, 6, 6]], dtype=torch.float32)
    gt_source = torch.tensor([0, 1, 2], dtype=torch.long)
    pad = G._gt_source_padded(bboxes_labels, gt_source, num_imgs=2, max_gt=3)
    assert pad.shape == (2, 3)
    assert list(pad[0, :2].tolist()) == [0, 1]     # image 0: new_gt, pseudo
    assert pad[1, 0].item() == 2                    # image 1: replay
    assert pad[0, 2].item() == -1                   # padding
