"""Extended runtime/config method audit for the label-repair conditions (Section 10).

Builds on ``src.object_crop_replay.method_audit`` but ALLOWS exactly the two new,
narrowly-scoped mechanisms this prompt enables:
  * the OFFLINE frozen-teacher cache consumed by the ``OldObjectLabelRepair``
    transform (there is NO runtime teacher module -> the runtime stays clean);
  * the decomposed/ignore-aware head ``YOLOWorldHeadLabelRepair``.

Everything else remains forbidden and fails loudly: online/EMA teachers, KD /
distillation, CPR / IKS / ERD / GDA / GPS, prototype / herding / unknown head,
pseudo-label refresh during training, confidence-weighted positive loss, and any
gradient projection/correction.
"""
from __future__ import annotations

import sys
import os

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.object_crop_replay.method_audit import (  # noqa: E402
    FORBIDDEN_MODULE_SUBSTR, FORBIDDEN_TRANSFORMS, FORBIDDEN_LOOP_TYPES,
    _walk_keys, assert_clean,
)

ALLOWED_HEAD_TYPES = ("YOLOWorldHead", "YOLOWorldHeadLabelRepair")
ALLOWED_LABEL_REPAIR_TRANSFORM = "OldObjectLabelRepair"
ALLOWED_LABEL_REPAIR_HOOKS = ("LabelRepairEpochHook",)
# these OCR keys/transforms are legitimately present for B/D and must NOT trip audit
ALLOWED_OCR_TRANSFORM = "ObjectCropReplay"
# label-repair config invariants (v1)
REQUIRED_LR_INVARIANTS = {
    "online_teacher": False,
    "refresh_cache_during_training": False,
    "confidence_weighted_loss": False,
    "positive_loss_weight": 1.0,
}


def audit_config_lr(cfg, label_repair_cfg: dict | None = None) -> dict:
    """Static audit of an mmengine Config for a C/D/J run."""
    report = {"level": "config_lr", "violations": [], "info": {}}
    try:
        cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    except Exception:
        cfg = dict(cfg)

    model = cfg.get("model", {})
    mtype = model.get("type")
    report["info"]["model_type"] = mtype
    if mtype != "YOLOWorldDetector":
        report["violations"].append(f"model.type={mtype} (expected YOLOWorldDetector)")

    head = model.get("bbox_head", {})
    htype = head.get("type")
    report["info"]["bbox_head_type"] = htype
    if htype not in ALLOWED_HEAD_TYPES:
        report["violations"].append(
            f"bbox_head.type={htype} not in allowed {ALLOWED_HEAD_TYPES}")

    # text backbone must be the plain frozen CLIP backbone
    tb = model.get("backbone", {}).get("text_model", {})
    report["info"]["text_model_type"] = tb.get("type")
    if tb.get("type") not in ("HuggingCLIPLanguageBackbone",):
        report["violations"].append(f"text_model.type={tb.get('type')}")

    # forbidden model keys (allow 'teacher_mode' value string; forbid real teacher cfgs)
    keys = []
    _walk_keys(model, keys)
    for fk in ("kd_cfg", "distiller", "teacher", "distill", "prototype",
               "pseudo_label", "importance_save_path"):
        if fk in keys:
            report["violations"].append(f"forbidden model key present: {fk}")

    # train loop type
    tcfg = cfg.get("train_cfg", {})
    if tcfg.get("type") in FORBIDDEN_LOOP_TYPES:
        report["violations"].append(f"forbidden train loop: {tcfg.get('type')}")

    # transforms
    transforms = []
    try:
        for t in cfg["train_dataloader"]["dataset"]["pipeline"]:
            transforms.append(t.get("type"))
    except Exception:
        pass
    # pre_transform (where label repair lives) may be nested; scan mosaic too
    report["info"]["train_transforms"] = transforms
    for ft in FORBIDDEN_TRANSFORMS:
        if ft in transforms:
            report["violations"].append(f"forbidden transform: {ft}")
    report["info"]["label_repair_transform_present"] = any(
        ALLOWED_LABEL_REPAIR_TRANSFORM in str(t) for t in _all_transform_types(cfg))
    report["info"]["object_crop_replay_present"] = any(
        ALLOWED_OCR_TRANSFORM in str(t) for t in _all_transform_types(cfg))

    # custom hooks: forbid teacher/distill hooks
    hooks = [h.get("type") for h in cfg.get("custom_hooks", []) if isinstance(h, dict)]
    report["info"]["custom_hooks"] = hooks
    for h in hooks:
        for sub in FORBIDDEN_MODULE_SUBSTR:
            if sub.lower() in str(h).lower():
                report["violations"].append(f"forbidden hook: {h}")

    # label-repair invariants
    lr = label_repair_cfg or {}
    report["info"]["label_repair_cfg"] = lr
    if lr:
        for k, want in REQUIRED_LR_INVARIANTS.items():
            got = lr.get(k, want)
            if got != want:
                report["violations"].append(
                    f"label_repair.{k}={got} (must be {want})")
    return report


def _all_transform_types(cfg):
    """Collect transform type names across train pipeline + nested pre_transforms."""
    out = []

    def _scan(seq):
        if not isinstance(seq, (list, tuple)):
            return
        for t in seq:
            if isinstance(t, dict):
                out.append(t.get("type"))
                for v in t.values():
                    if isinstance(v, (list, tuple)):
                        _scan(v)
    try:
        _scan(cfg["train_dataloader"]["dataset"]["pipeline"])
    except Exception:
        pass
    for h in cfg.get("custom_hooks", []) if isinstance(cfg, dict) else []:
        if isinstance(h, dict) and isinstance(h.get("switch_pipeline"), (list, tuple)):
            _scan(h["switch_pipeline"])
    return out


def audit_runner_lr(runner) -> dict:
    """Runtime audit of a built C/D/J runner (model instantiated)."""
    report = {"level": "runtime_lr", "violations": [], "info": {}}
    model = getattr(runner, "model", None)
    if model is None:
        report["violations"].append("no model on runner")
        return report
    m = getattr(model, "module", model)
    report["info"]["model_class"] = type(m).__name__
    if type(m).__name__ != "YOLOWorldDetector":
        report["violations"].append(f"model class {type(m).__name__} != YOLOWorldDetector")

    # NO runtime teacher / distiller / prototypes (teacher is OFFLINE cache only)
    for attr in ("teacher", "teacher_model", "distiller", "kd", "ori_model",
                 "cur_model", "prototypes", "ema_teacher"):
        if hasattr(m, attr) and getattr(m, attr) is not None:
            report["violations"].append(f"forbidden runtime attribute: {attr}")

    bad = []
    for name, sub in m.named_modules():
        cn = type(sub).__name__
        for s in FORBIDDEN_MODULE_SUBSTR:
            if s in cn:
                bad.append(f"{name}:{cn}")
    if bad:
        report["violations"].append(f"forbidden submodules: {bad[:8]}")

    # CLIP text encoder frozen
    text_total = text_train = 0
    for name, p in m.named_parameters():
        if "text_model" in name:
            text_total += p.numel()
            if p.requires_grad:
                text_train += p.numel()
    report["info"]["text_model_trainable_params"] = int(text_train)
    if text_total > 0 and text_train > 0:
        report["violations"].append(
            f"CLIP text encoder not fully frozen: {text_train} trainable")

    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    report["info"]["total_params"] = int(total)
    report["info"]["trainable_params"] = int(trainable)

    head = getattr(m, "bbox_head", None)
    if head is not None:
        report["info"]["head_class"] = type(head).__name__
        losses = [type(getattr(head, ln)).__name__
                  for ln in ("loss_cls", "loss_bbox", "loss_dfl")
                  if hasattr(head, ln)]
        report["info"]["head_losses"] = losses
        for ln in losses:
            if "KD" in ln or "Distill" in ln:
                report["violations"].append(f"forbidden KD loss: {ln}")
        # label-repair head must not carry a confidence-weighted flag set true
        if getattr(head, "confidence_weighted_loss", False):
            report["violations"].append("head.confidence_weighted_loss is True")
        if getattr(head, "online_teacher", False):
            report["violations"].append("head.online_teacher is True")
    return report
