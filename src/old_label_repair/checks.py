"""Small reusable checks for the label-repair experiment (Sections 10, 14).

* scan_placeholders: block smoke/full launch if any active unresolved placeholder
  remains in configs / scripts / manifests / launch commands.
* load_condition_config / assert_label_repair_invariants: validate the C/D/J YAMLs.
"""
from __future__ import annotations

import os
import re

PLACEHOLDER_TOKENS = ["TODO", "FIXME", "REPLACE_ME", "YOUR_PATH", "PATH_HERE",
                      "CHANGEME"]
# angle-bracket template values like <master-run-dir> or <discovered-path>
_ANGLE = re.compile(r"<[a-zA-Z][a-zA-Z0-9 _\-./]*>")
_TOKEN = re.compile(r"\b(" + "|".join(PLACEHOLDER_TOKENS) + r")\b")

SCAN_EXTS = {".yaml", ".yml", ".json", ".sh", ".py", ".txt", ".cfg", ".ini"}


_CONFIG_EXTS = {".yaml", ".yml", ".json", ".txt", ".cfg", ".ini"}
_CODE_EXTS = {".py", ".sh"}


def scan_placeholders(paths, *, exclude_basenames=("checks.py",)):
    """Scan configs/scripts/manifests for ACTIVE unresolved placeholders.

    Rules to avoid false positives:
      * skip comment lines (stripped starts with '#') and lines inside triple-
        quoted Python docstrings;
      * angle-bracket templates (<foo>) are flagged only in CONFIG/manifest files
        (.yaml/.yml/.json/.txt/...), not in .py/.sh help/usage docstrings;
      * the scanner module itself is excluded.
    Returns list of {file, line, kind, text}.
    """
    hits = []
    files = []
    for p in paths:
        if os.path.isdir(p):
            for root, _, fns in os.walk(p):
                for fn in fns:
                    if os.path.splitext(fn)[1].lower() in SCAN_EXTS:
                        files.append(os.path.join(root, fn))
        elif os.path.isfile(p):
            files.append(p)
    for f in files:
        if os.path.basename(f) in exclude_basenames:
            continue
        ext = os.path.splitext(f)[1].lower()
        is_code = ext in _CODE_EXTS
        in_doc = False
        try:
            with open(f, errors="ignore") as fh:
                for i, line in enumerate(fh, 1):
                    stripped = line.strip()
                    # crude triple-quote docstring toggle (py)
                    if is_code:
                        tq = stripped.count('"""') + stripped.count("'''")
                        if in_doc:
                            if tq % 2 == 1:
                                in_doc = False
                            continue
                        if tq % 2 == 1:
                            in_doc = True
                            continue
                        if stripped.startswith("#"):
                            continue
                    else:
                        if stripped.startswith("#"):
                            continue
                    m = _TOKEN.search(line)
                    if m:
                        hits.append({"file": f, "line": i, "kind": m.group(1),
                                     "text": stripped[:200]})
                    if ext in _CONFIG_EXTS:
                        a = _ANGLE.search(line)
                        if a:
                            hits.append({"file": f, "line": i,
                                         "kind": "angle_template",
                                         "text": stripped[:200]})
        except OSError:
            continue
    return hits


def load_condition_config(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


REQUIRED_LR_INVARIANTS = {
    "enabled": True,
    "teacher_mode": "frozen_stage0_cached",
    "candidate_floor": 0.05,
    "nms_iou": 0.60,
    "positive_loss_weight": 1.0,
    "confidence_weighted_loss": False,
    "online_teacher": False,
    "refresh_cache_during_training": False,
}


def assert_label_repair_invariants(cfg):
    """Raise if the label_repair block violates the v1 scientific invariants."""
    lr = cfg.get("label_repair", {})
    problems = []
    for k, want in REQUIRED_LR_INVARIANTS.items():
        got = lr.get(k)
        if got != want:
            problems.append(f"label_repair.{k}={got} (must be {want})")
    if problems:
        raise ValueError("label_repair invariant violation:\n  " + "\n  ".join(problems))
    return True
