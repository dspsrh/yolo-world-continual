"""Minimal ABR-inspired object-crop replay for class-incremental YOLO-World.

This package implements ONLY the minimal object-crop replay baseline
(Section 12) plus the supporting protocol / metric / audit helpers.  It
deliberately contains NO knowledge distillation, teacher, pseudo-label,
CPR/IKS/ERD/GDA, prototype-, uncertainty- or hard-example selection, or
any other continual-learning mechanism.

Method origin (see docs/object_crop_replay/method_origin.md):
  * Ideas taken from Augmented Box Replay (Liu et al., ICCV 2023):
    store foreground GT object crops from old classes, paste them into
    current-stage images with transformed old-class boxes + labels, keep
    a bounded replay memory to reduce foreground shift vs whole-image
    replay.
  * This is a *minimal ABR-inspired baseline*, NOT a reproduction of ABR.
    Excluded: prototype box selection, class-feature prototypes,
    beta-MixUp box replay, four-box Mosaic replay, Attentive RoI
    Distillation, RoI distillation, Faster R-CNN components.
"""

__all__ = [
    "geometry",
    "replay_memory",
    "replay_core",
    "protocol",
    "metrics",
]

__version__ = "0.1.0"
