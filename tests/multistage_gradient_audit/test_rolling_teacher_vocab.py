"""Regression + extension test for the stage-aware teacher prompt vocabulary.

Proves the minimal teacher.py edit is backward compatible (default old_through_stage=0
reproduces the completed 40+40 teacher prompt) and correct for the rolling case
(T1 -> 40 T0 classes / stage0 texts; T2 -> 60 T0+T1 classes / stage1 texts).

Builds the mmengine Config (CPU) but loads NO checkpoint and touches NO GPU.
Corresponds to prompt tests 6, 12, 13.
"""
import os

from conftest import PROJECT_ROOT  # type: ignore

P4040 = os.path.join(PROJECT_ROOT, "configs/continual/protocols/loco_coco_40_40.yaml")
P402020 = os.path.join(PROJECT_ROOT, "configs/continual/protocols/loco_coco_40_20_20.yaml")


def _build(protocol, old_through_stage):
    from src.old_label_repair.teacher import build_teacher_cfg
    # image_ann just needs to be a path string; cfg build does not open it.
    cfg, proto, old_idx, names, class_texts = build_teacher_cfg(
        protocol, checkpoint="/dev/null", image_ann="/dev/null",
        work_dir=os.path.join(PROJECT_ROOT, ".local_runtime/tmp/teacher_cfg_test"),
        old_through_stage=old_through_stage)
    return proto, old_idx, names, class_texts, cfg


def test_default_reproduces_4040_stage0_prompt():
    _, old_idx, names, class_texts, cfg = _build(P4040, 0)
    assert len(old_idx) == 40
    assert list(old_idx) == list(range(40))
    assert names[0] == "person" and names[-1] == "toothbrush"
    assert os.path.basename(class_texts) == "coco_class_texts_stage0.json"
    assert cfg.model.num_test_classes == 40


def test_rolling_t1_prompt_is_40_t0():
    _, old_idx, names, class_texts, cfg = _build(P402020, 0)   # repairing stage 1
    assert len(old_idx) == 40
    assert os.path.basename(class_texts) == "coco_class_texts_stage0.json"
    assert cfg.model.num_test_classes == 40


def test_rolling_t2_prompt_is_60_t0_t1():
    proto, old_idx, names, class_texts, cfg = _build(P402020, 1)  # repairing stage 2
    assert len(old_idx) == 60
    assert list(old_idx) == list(range(60))
    # last old class is the final T1 class ('banana' per g_40_20[1][-1])
    assert names[-1] == "banana"
    assert os.path.basename(class_texts) == "coco_class_texts_stage1.json"
    assert cfg.model.num_test_classes == 60
