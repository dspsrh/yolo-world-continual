"""Config assertion layer for the multi-stage experiment (Sections 12, 14).

Every field in the scoped configs is consumed here (no decorative keys). This is a
CONFIG-level assertion; it is complemented (not replaced) by the runtime
method_audit.json. Pure stdlib + PyYAML.
"""
from __future__ import annotations

import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))

import yaml  # noqa: E402

MAIN_CONDITIONS = {"MS-A", "MS-C", "MS-J"}
ORACLE_CONDITIONS = {"O-IGNORE", "O-POSITIVE"}
# keys/markers that must NOT appear anywhere in a valid main (non-oracle) config
FORBIDDEN_MAIN_KEYS = ("oracle", "hidden_training_annotations", "requires_oracle_flag")


def load_ms_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _frozen_protocol_hash(protocol_yaml_path: str) -> str | None:
    """Read the complete_protocol_hash from the frozen manifest next to the split."""
    proto_name = None
    try:
        with open(protocol_yaml_path) as f:
            proto_name = yaml.safe_load(f).get("name")
    except Exception:
        return None
    man = os.path.join(_PROJECT_ROOT, "data", "continual_protocols", proto_name,
                       "protocol_manifest.yaml")
    if not os.path.exists(man):
        return None
    with open(man) as f:
        return yaml.safe_load(f).get("complete_protocol_hash")


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def _assert_all_false(block: dict, prefix: str, problems: list):
    for k, v in (block or {}).items():
        if v not in (False, None):
            problems.append(f"{prefix}.{k} must be false/absent, got {v!r}")


def validate_main_config(cfg: dict, *, project_root: str = _PROJECT_ROOT) -> list:
    problems: list = []
    cid = cfg.get("condition_id")
    if cid not in MAIN_CONDITIONS:
        problems.append(f"condition_id {cid!r} not a main condition {MAIN_CONDITIONS}")

    # canonical protocol hash matches the frozen manifest
    proto = os.path.join(project_root, cfg.get("protocol", ""))
    want = _frozen_protocol_hash(proto)
    got = cfg.get("protocol_complete_hash")
    if want is None:
        problems.append(f"cannot read frozen protocol hash for {proto}")
    elif got != want:
        problems.append(f"protocol_complete_hash mismatch: config={got} frozen={want}")

    # no replay
    if (cfg.get("replay") or {}).get("enabled", False):
        problems.append("replay.enabled must be false")

    # prohibited methods all inactive
    _assert_all_false(cfg.get("prohibited_methods"), "prohibited_methods", problems)

    # gradient diagnostics do not alter optimization
    gd = cfg.get("gradient_diagnostics") or {}
    if gd.get("alter_optimization", False):
        problems.append("gradient_diagnostics.alter_optimization must be false")
    if not gd.get("non_interventional", False):
        problems.append("gradient_diagnostics.non_interventional must be true")

    # trainable/frozen modules preserve the VERIFIED completed setting
    tm = cfg.get("trainable_modules") or {}
    if tm.get("clip_text_encoder", True) is not False:
        problems.append("clip_text_encoder must be frozen (false)")
    if tm.get("vision_backbone") is not True:
        problems.append("vision_backbone must be trainable=true (matches completed configs)")

    # fixed evaluation identity present
    fed = os.path.join(project_root, cfg.get("fixed_evaluation_dir", ""))
    if not cfg.get("fixed_evaluation_dir"):
        problems.append("fixed_evaluation_dir missing")

    # teacher policy consistent with condition
    tp = cfg.get("teacher_policy")
    if cid == "MS-A" and tp not in (None, "none"):
        problems.append(f"MS-A teacher_policy must be none, got {tp!r}")
    if cid == "MS-C" and tp != "rolling_frozen_previous_stage_cached":
        problems.append(f"MS-C teacher_policy must be rolling_frozen_previous_stage_cached, got {tp!r}")
    if cid == "MS-C" and not (cfg.get("label_repair") or {}).get("enabled", False):
        problems.append("MS-C must have label_repair.enabled=true")
    if cid in ("MS-A", "MS-J") and (cfg.get("label_repair") or {}).get("enabled", False):
        problems.append(f"{cid} must have label_repair disabled")

    # validity/oracle flags
    if cid in ("MS-A", "MS-C") and not cfg.get("valid_incremental_method", False):
        problems.append(f"{cid} must be valid_incremental_method=true")
    if cid == "MS-J" and cfg.get("valid_incremental_method", True):
        problems.append("MS-J must be valid_incremental_method=false (non-incremental upper bound)")
    if cfg.get("oracle_diagnostic", False):
        problems.append(f"{cid} must not be an oracle diagnostic")
    if cfg.get("uses_hidden_training_annotations", False):
        problems.append(f"{cid} must not use hidden training annotations")

    # MAIN configs must contain NO oracle / hidden-annotation keys anywhere
    keys = set(_walk_keys(cfg))
    for bad in FORBIDDEN_MAIN_KEYS:
        if bad in keys:
            # MS-J may reference oracle_module_keys ONLY inside prohibited_methods (=false)
            if bad == "oracle" and cid == "MS-J":
                continue
            problems.append(f"main config must not contain key {bad!r}")
    if cfg.get("hidden_label_access") not in ("forbidden", None) and cid != "MS-J":
        problems.append("hidden_label_access must be forbidden for MS-A/MS-C")
    return problems


def validate_oracle_config(cfg: dict, *, project_root: str = _PROJECT_ROOT) -> list:
    problems: list = []
    cid = cfg.get("condition_id")
    if cid not in ORACLE_CONDITIONS:
        problems.append(f"condition_id {cid!r} not an oracle condition {ORACLE_CONDITIONS}")
    for key, want in (("oracle_diagnostic", True),
                      ("valid_incremental_method", False),
                      ("uses_hidden_training_annotations", True),
                      ("requires_oracle_flag", True),
                      ("excluded_from_valid_method_aggregation", True)):
        if cfg.get(key) != want:
            problems.append(f"oracle config {key} must be {want}, got {cfg.get(key)!r}")
    if "ORACLE DIAGNOSTIC" not in (cfg.get("watermark") or ""):
        problems.append("oracle config missing 'ORACLE DIAGNOSTIC' watermark")
    if cfg.get("seed") != 0:
        problems.append("oracle diagnostics run seed 0 only")
    if cfg.get("stage") != 2:
        problems.append("oracle diagnostics run final transition (stage 2) only")
    oc = cfg.get("oracle") or {}
    treat = oc.get("hidden_gt_treatment")
    if cid == "O-IGNORE" and treat != "ignore_only":
        problems.append("O-IGNORE hidden_gt_treatment must be ignore_only")
    if cid == "O-IGNORE" and oc.get("add_as_positive", True) is not False:
        problems.append("O-IGNORE must not add positives")
    if cid == "O-POSITIVE" and treat != "positive_gt":
        problems.append("O-POSITIVE hidden_gt_treatment must be positive_gt")
    if cid == "O-POSITIVE" and oc.get("add_as_positive") is not True:
        problems.append("O-POSITIVE must add positives")
    if not cfg.get("hidden_training_annotations"):
        problems.append("oracle config must declare its hidden_training_annotations path")
    return problems


def validate_gradient_audit_config(cfg: dict) -> list:
    problems: list = []
    if not cfg.get("diagnostic_only", False):
        problems.append("gradient_audit_v2 must be diagnostic_only=true")
    if cfg.get("intervenes_in_training", True) is not False:
        problems.append("gradient_audit_v2 must not intervene in training")
    ni = cfg.get("no_intervention_guarantee") or {}
    for k, v in ni.items():
        if k == "uses_autograd_grad_or_stateless":
            if v is not True:
                problems.append("must use autograd.grad or stateless")
        elif v is not False:
            problems.append(f"no_intervention_guarantee.{k} must be false, got {v!r}")
    vu = cfg.get("virtual_update") or {}
    if vu.get("approximate_with_sgd", True) is not False:
        problems.append("virtual_update must not approximate AdamW with SGD")
    if vu.get("fail_on_any_mutation") is not True:
        problems.append("virtual_update must fail_on_any_mutation")
    return problems


def validate_config_file(path: str) -> list:
    cfg = load_ms_config(path)
    cid = cfg.get("condition_id")
    if cfg.get("experiment") == "gradient_audit_v2":
        return validate_gradient_audit_config(cfg)
    if cid in ORACLE_CONDITIONS:
        return validate_oracle_config(cfg)
    return validate_main_config(cfg)


def _main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    args = ap.parse_args()
    bad = 0
    for c in args.configs:
        probs = validate_config_file(c)
        if probs:
            bad += 1
            print(f"FAIL {c}")
            for p in probs:
                print("   - " + p)
        else:
            print(f"OK   {c}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_main())
