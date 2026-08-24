"""Class-incremental protocol logic (Sections 9, 10, 15).

Pure Python (json + yaml + stdlib).  Encapsulates the recovered COCO
40+40 protocol but is written generically for N stages.

Contiguous class id == index in `class_order` (base classes first, new
classes appended) so OLD-class ids stay stable across stages -- this is
what lets replay-memory crops built after stage t-1 remain valid at
stage t (Section 12) and lets checkpoints load across a vocabulary
expansion (Section 10).
"""
from __future__ import annotations

import json
import os

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def load_protocol(path: str) -> "Protocol":
    with open(path) as f:
        if yaml is not None:
            cfg = yaml.safe_load(f)
        else:  # minimal fallback
            raise RuntimeError("PyYAML required to load protocol config")
    return Protocol(cfg, source_path=path)


class Protocol:
    def __init__(self, cfg: dict, source_path: str | None = None):
        self.cfg = cfg
        self.source_path = source_path
        self.name = cfg["name"]
        self.dataset = cfg.get("dataset", "coco")
        self.data_root = cfg["data_root"]
        self.train_ann = cfg["train_ann"]
        self.val_ann = cfg["val_ann"]
        self.train_img_prefix = cfg.get("train_img_prefix", "train2017/")
        self.val_img_prefix = cfg.get("val_img_prefix", "val2017/")
        self.class_order = list(cfg["class_order"])
        self.stage_sizes = list(cfg["stage_sizes"])
        assert sum(self.stage_sizes) == len(self.class_order), (
            f"stage_sizes sum {sum(self.stage_sizes)} != "
            f"num classes {len(self.class_order)}")
        self.schedule = cfg.get("schedule", {})
        self.evaluation = cfg.get("evaluation", {})
        self.seeds = cfg.get("seeds", [0, 1, 2])
        self._name2cocoid: dict[str, int] | None = None

    # ---- stage / class helpers ----------------------------------------
    @property
    def num_stages(self) -> int:
        return len(self.stage_sizes)

    @property
    def num_classes(self) -> int:
        return len(self.class_order)

    def cumulative_count(self, stage: int) -> int:
        return sum(self.stage_sizes[: stage + 1])

    def new_class_indices(self, stage: int) -> list[int]:
        start = sum(self.stage_sizes[:stage])
        return list(range(start, start + self.stage_sizes[stage]))

    def old_class_indices(self, stage: int) -> list[int]:
        return list(range(0, sum(self.stage_sizes[:stage])))

    def cumulative_indices(self, stage: int) -> list[int]:
        return list(range(0, self.cumulative_count(stage)))

    def stage_of_class(self, idx: int) -> int:
        acc = 0
        for s, n in enumerate(self.stage_sizes):
            acc += n
            if idx < acc:
                return s
        raise IndexError(idx)

    def names(self, indices) -> list[str]:
        return [self.class_order[i] for i in indices]

    # ---- COCO category mapping ----------------------------------------
    def _load_name2cocoid(self) -> dict[str, int]:
        if self._name2cocoid is None:
            ann = os.path.join(self.data_root, self.val_ann)
            with open(ann) as f:
                cats = json.load(f)["categories"]
            self._name2cocoid = {c["name"]: int(c["id"]) for c in cats}
        return self._name2cocoid

    def coco_id(self, class_index: int) -> int:
        return self._load_name2cocoid()[self.class_order[class_index]]

    def cumulative_category_dicts(self, stage: int) -> list[dict]:
        """COCO category dicts (original id + name) for the cumulative set,
        ordered by contiguous id (Section 9.1 / 15)."""
        n2i = self._load_name2cocoid()
        out = []
        for cid in self.cumulative_indices(stage):
            name = self.class_order[cid]
            out.append({"id": n2i[name], "name": name,
                        "supercategory": name, "contiguous_id": cid})
        return out

    def cumulative_class_texts(self, stage: int) -> list[list[str]]:
        """[[name], ...] index-aligned with contiguous ids (Section 10)."""
        return [[self.class_order[i]] for i in self.cumulative_indices(stage)]

    def vocabulary_report(self, stage: int) -> dict:
        """Explicit per-stage vocabulary description (Section 10)."""
        new = self.new_class_indices(stage)
        old = self.old_class_indices(stage)
        cum = self.cumulative_indices(stage)
        n2i = self._load_name2cocoid()
        return {
            "stage": stage,
            "new_class_indices": new,
            "new_class_names": self.names(new),
            "new_class_coco_ids": [n2i[self.class_order[i]] for i in new],
            "old_class_indices": old,
            "old_class_names": self.names(old),
            "cumulative_indices": cum,
            "cumulative_names": self.names(cum),
            "cumulative_coco_ids": [n2i[self.class_order[i]] for i in cum],
            "num_new": len(new),
            "num_old": len(old),
            "num_cumulative": len(cum),
            "classifier_is_text_conditioned": True,
            "output_dims": len(cum),
            "text_embedding_dims": 512,
            "embeddings_frozen": True,  # CLIP text encoder frozen
        }
