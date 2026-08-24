"""Old-object label-repair × object-crop-replay factorial experiment.

Pure-logic / lightweight modules for the label-repair pilot (conditions C/D)
and the fixed publication-controlled evaluation (Phase 1). Heavy mmyolo/torch
integration lives in the transform/head/diagnostics submodules and is imported
lazily so the CPU-testable logic (fixed_eval, calibration, label_repair_core)
can be unit-tested without the detection stack.

All code here writes ONLY inside PROJECT_ROOT (Section 1.1) and never touches the
read-only YOLO_IOD_ROOT or the completed object_crop_replay run directory.
"""

__all__ = [
    "fixed_eval",
    "label_repair_core",
    "calibration",
]

SCHEMA_VERSION = 1
