import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT,
          os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(_PROJECT_ROOT, "tools", "old_label_repair"),
          os.path.join(_PROJECT_ROOT, "tools", "multistage_gradient_audit")):
    if p not in sys.path:
        sys.path.insert(0, p)

# Ensure HOME_REAL / YOLO_IOD_ROOT are set for the path guard during tests.
os.environ.setdefault("HOME_REAL", os.path.realpath(os.environ.get("HOME", "/home/huanghai")))
os.environ.setdefault("YOLO_IOD_ROOT",
                      os.path.join(os.environ["HOME_REAL"], "cv_proj", "yolo_iod"))

PROJECT_ROOT = _PROJECT_ROOT
