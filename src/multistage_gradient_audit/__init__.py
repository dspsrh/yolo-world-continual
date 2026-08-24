"""Multi-stage rolling-teacher durability + oracle residual-gap + Gradient Audit v2.

New, isolated package for the 40->60->80 experiment. Reuses the validated
`old_label_repair` and `object_crop_replay` libraries; adds only the multi-stage
orchestration, 3-stage fixed evaluation, teacher-aging metrics, oracle isolation,
and the non-interventional Gradient Audit v2. Importing this package has no side
effects and pulls in no torch/mmyolo at import time.
"""

SCHEMA_VERSION = 1
