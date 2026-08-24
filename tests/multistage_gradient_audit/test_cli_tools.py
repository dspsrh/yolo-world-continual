"""CPU tests: all new pipeline CLIs import cleanly and expose main(); aggregation
is robust to an empty master run (produces headers, records missingness)."""
import importlib
import os
import subprocess
import sys

import pytest

from conftest import PROJECT_ROOT  # type: ignore

TOOLS = os.path.join(PROJECT_ROOT, "tools", "multistage_gradient_audit")
CLI_MODULES = [
    "freeze_protocol_manifest", "build_fixed_eval_ms", "build_rolling_teacher_cache",
    "calibrate_thresholds_ms", "init_reuse_audit", "build_hidden_old_annotations",
    "evaluate_fixed_ms", "run_gradient_audit_v2", "run_joint_ms",
    "aggregate_results_ms", "gradient_ap_linkage", "gpu_smoke_gradient_audit",
]


@pytest.mark.parametrize("mod", CLI_MODULES)
def test_cli_module_imports_and_has_main(mod):
    if TOOLS not in sys.path:
        sys.path.insert(0, TOOLS)
    m = importlib.import_module(mod)
    assert hasattr(m, "main") or hasattr(m, "_main"), mod


@pytest.mark.parametrize("mod", CLI_MODULES)
def test_cli_shows_help(mod):
    # argparse --help must succeed (exit 0) -> proves the parser builds
    r = subprocess.run([sys.executable, os.path.join(TOOLS, mod + ".py"), "--help"],
                       capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=120)
    assert r.returncode == 0, (mod, r.stderr[-400:])


def test_aggregate_robust_on_empty_master(tmp_path):
    master = tmp_path / "master_empty"
    (master / "fixed_eval").mkdir(parents=True)
    (master / "gradient_audit").mkdir()
    (master / "oracle").mkdir()
    out = tmp_path / "results"
    env = dict(os.environ)
    env.setdefault("HOME_REAL", os.path.realpath(os.environ.get("HOME", "/home/huanghai")))
    r = subprocess.run(
        [sys.executable, os.path.join(TOOLS, "aggregate_results_ms.py"),
         "--master-run-dir", str(master), "--out-dir", str(out), "--seeds", "0"],
        capture_output=True, text=True, cwd=PROJECT_ROOT, timeout=120, env=env)
    assert r.returncode == 0, r.stderr[-400:]
    for f in ("main_summary.csv", "main_summary_by_seed.csv",
              "gradient_audit_v2_summary.csv", "oracle_residual_attribution.csv",
              "comparison.md"):
        assert (out / f).exists(), f
