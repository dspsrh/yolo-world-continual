"""Runtime method audit (Section 13).

Proves that ONLY plain sequential fine-tuning (+ optional object-crop
replay) is active: no knowledge distillation, teacher, pseudo-labels,
CPR / IKS / ERD / GDA / GPS, prototype / hard-example replay, unknown
head, or any other continual-learning mechanism.

Fails loudly (raises) when an unintended method is detected.
"""
from __future__ import annotations

import json

# class-name substrings that would indicate a forbidden mechanism
FORBIDDEN_MODULE_SUBSTR = [
    "Teacher", "Distill", "KDQuality", "KnowledgeD", "Prototype",
    "UnHead", "Unknown", "ERD", "GDA", "CPR", "GPS", "Herding",
]
# forbidden config keys anywhere under model
FORBIDDEN_MODEL_KEYS = [
    "kd_cfg", "ori_setting", "cur_setting", "load_from_weight", "teacher",
    "distill", "distiller", "prototype", "pseudo_label", "importance_save_path",
]
FORBIDDEN_TRANSFORMS = ["RandomLoadTextUnknown", "CPRPseudoLabel", "PseudoLabel"]
FORBIDDEN_LOOP_TYPES = ["EpochBasedTrainGPSLoop", "GPSLoop"]


def _walk_keys(d, found, prefix=""):
    if isinstance(d, dict):
        for k, v in d.items():
            found.append(str(k))
            _walk_keys(v, found, prefix + "/" + str(k))
    elif isinstance(d, (list, tuple)):
        for v in d:
            _walk_keys(v, found, prefix)


def audit_config(cfg) -> dict:
    """Static audit of an mmengine Config (dict-like)."""
    report = {"level": "config", "violations": [], "info": {}}
    try:
        cfg = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(cfg)
    except Exception:
        cfg = dict(cfg)

    model = cfg.get("model", {})
    mtype = model.get("type")
    report["info"]["model_type"] = mtype
    if mtype != "YOLOWorldDetector":
        report["violations"].append(f"model.type={mtype} (expected YOLOWorldDetector)")

    # forbidden model keys
    keys = []
    _walk_keys(model, keys)
    for fk in FORBIDDEN_MODEL_KEYS:
        if fk in keys:
            report["violations"].append(f"forbidden model key present: {fk}")

    head = model.get("bbox_head", {})
    report["info"]["bbox_head_type"] = head.get("type")
    if head.get("type") not in ("YOLOWorldHead",):
        report["violations"].append(f"bbox_head.type={head.get('type')} (expected YOLOWorldHead)")
    hm = head.get("head_module", {})
    if hm.get("type") not in ("YOLOWorldHeadModule",):
        report["violations"].append(f"head_module.type={hm.get('type')}")

    # text backbone must be the plain frozen CLIP backbone
    tb = model.get("backbone", {}).get("text_model", {})
    report["info"]["text_model_type"] = tb.get("type")
    if tb.get("type") not in ("HuggingCLIPLanguageBackbone",):
        report["violations"].append(f"text_model.type={tb.get('type')} (expected HuggingCLIPLanguageBackbone)")

    # train loop type
    tcfg = cfg.get("train_cfg", {})
    ttype = tcfg.get("type")
    report["info"]["train_loop_type"] = ttype
    if ttype in FORBIDDEN_LOOP_TYPES:
        report["violations"].append(f"forbidden train loop: {ttype}")

    # transforms in pipeline
    transforms = []
    try:
        for t in cfg["train_dataloader"]["dataset"]["pipeline"]:
            transforms.append(t.get("type"))
    except Exception:
        pass
    report["info"]["train_transforms"] = transforms
    for ft in FORBIDDEN_TRANSFORMS:
        if ft in transforms:
            report["violations"].append(f"forbidden transform: {ft}")
    report["info"]["object_crop_replay_present"] = "ObjectCropReplay" in transforms

    # custom hooks
    hooks = [h.get("type") for h in cfg.get("custom_hooks", []) if isinstance(h, dict)]
    report["info"]["custom_hooks"] = hooks
    for h in hooks:
        for sub in FORBIDDEN_MODULE_SUBSTR:
            if sub.lower() in str(h).lower():
                report["violations"].append(f"forbidden hook: {h}")

    return report


def audit_runner(runner) -> dict:
    """Runtime audit of a built mmengine Runner (model instantiated)."""
    report = {"level": "runtime", "violations": [], "info": {}}
    model = getattr(runner, "model", None)
    if model is None:
        report["violations"].append("no model on runner")
        return report
    # unwrap possible EMA/DDP wrappers
    m = getattr(model, "module", model)
    report["info"]["model_class"] = type(m).__name__
    if type(m).__name__ != "YOLOWorldDetector":
        report["violations"].append(f"model class {type(m).__name__} != YOLOWorldDetector")

    # forbidden attributes
    for attr in ("teacher", "teacher_model", "distiller", "kd", "ori_model",
                 "cur_model", "prototypes"):
        if hasattr(m, attr) and getattr(m, attr) is not None:
            report["violations"].append(f"forbidden attribute present: {attr}")

    # forbidden submodule classes
    bad_modules = []
    for name, sub in m.named_modules():
        cn = type(sub).__name__
        for sstr_ in FORBIDDEN_MODULE_SUBSTR:
            if sstr_ in cn:
                bad_modules.append(f"{name}:{cn}")
    if bad_modules:
        report["violations"].append(f"forbidden submodules: {bad_modules[:8]}")
    report["info"]["num_modules"] = sum(1 for _ in m.named_modules())

    # param groups: trainable vs frozen; CLIP text encoder must be frozen
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    report["info"]["total_params"] = int(total)
    report["info"]["trainable_params"] = int(trainable)
    report["info"]["frozen_params"] = int(total - trainable)
    text_trainable = 0
    text_total = 0
    for name, p in m.named_parameters():
        if "text_model" in name:
            text_total += p.numel()
            if p.requires_grad:
                text_trainable += p.numel()
    report["info"]["text_model_total_params"] = int(text_total)
    report["info"]["text_model_trainable_params"] = int(text_trainable)
    if text_total > 0 and text_trainable > 0:
        report["violations"].append(
            f"CLIP text encoder is not fully frozen: {text_trainable} trainable")

    # losses referenced by the head
    head = getattr(m, "bbox_head", None)
    if head is not None:
        losses = [type(getattr(head, ln)).__name__
                  for ln in ("loss_cls", "loss_bbox", "loss_dfl")
                  if hasattr(head, ln)]
        report["info"]["head_losses"] = losses
        for ln in losses:
            if "KD" in ln or "Distill" in ln:
                report["violations"].append(f"forbidden KD loss: {ln}")
    return report


def assert_clean(*reports):
    violations = []
    for r in reports:
        violations += r.get("violations", [])
    if violations:
        raise RuntimeError("METHOD AUDIT FAILED:\n  " + "\n  ".join(violations))


def _main():
    import argparse
    from mmengine.config import Config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = Config.fromfile(args.config)
    rep = audit_config(cfg)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return 0 if not rep["violations"] else 1


if __name__ == "__main__":
    raise SystemExit(_main())
