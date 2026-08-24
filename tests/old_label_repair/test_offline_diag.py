"""Offline missing-label diagnostic leakage audit (Section 14 item 47)."""
import importlib.util
import os

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))


def _load():
    path = os.path.join(PROJECT_ROOT, "tools", "old_label_repair",
                        "offline_missing_label_diag.py")
    spec = importlib.util.spec_from_file_location("offline_missing_label_diag", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()


def test_leakage_audit_training_split_has_no_old_annotations():
    """The stage-1 TRAIN split must contain zero old-class annotations, and no
    training module may reference the hidden-complete annotation path."""
    findings = M.leakage_audit(PROJECT_ROOT)
    assert findings["ok"], findings["violations"]
    # if the split has been generated, it must have 0 old-class anns
    if "stage1_train_old_class_annotations" in findings:
        assert findings["stage1_train_old_class_annotations"] == 0


def test_training_files_do_not_reference_hidden_ann():
    findings = M.leakage_audit(PROJECT_ROOT)
    for tf in findings["training_files_checked"]:
        if os.path.exists(tf):
            assert M.HIDDEN_ANN_BASENAME not in open(tf, errors="ignore").read()


def test_hidden_ann_basename_is_source_train():
    assert M.HIDDEN_ANN_BASENAME == "instances_train2017.json"
