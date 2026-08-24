import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (PROJECT_ROOT,
          os.path.join(PROJECT_ROOT, "scripts", "object_crop_replay"),
          os.path.join(PROJECT_ROOT, "tools", "continual")):
    if p not in sys.path:
        sys.path.insert(0, p)
