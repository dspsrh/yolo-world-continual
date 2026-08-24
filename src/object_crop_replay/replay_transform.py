"""mmyolo transform + hooks for minimal ABR-inspired object-crop replay.

This is a THIN wrapper around the pure logic in ``replay_core`` /
``replay_memory``; all scientific behaviour lives there.  Registered into
the mmyolo TRANSFORMS registry so it can be dropped into the existing
YOLO-World data pipeline via ``custom_imports`` (Section 12.8).

Insertion point (Section 12.8): AFTER geometric composition (Mosaic ->
CopyPaste -> RandomAffine -> MixUp -> Albu -> HSV -> RandomFlip) and
BEFORE ``RandomLoadText`` / ``PackDetInputs``.  At that point:
  * ``results['img']``            : HWC uint8 BGR (not yet normalised);
  * ``results['gt_bboxes']``      : HorizontalBoxes or ndarray, pixel xyxy;
  * ``results['gt_bboxes_labels']``: contiguous class ids (cumulative vocab);
  * ``results['gt_ignore_flags']``: bool ndarray.
Replay appends OLD-class boxes with their contiguous ids; ``RandomLoadText``
then includes them as positives.

RNG separation (Section 12.7): a DEDICATED numpy Generator is created per
``__call__`` from (experiment_seed, stage, epoch, worker_id, img_id); the
global ``random`` / ``np.random`` state is never touched, so normal
augmentation decisions are byte-identical to the no-replay baseline.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

import numpy as np

from mmyolo.registry import TRANSFORMS
from mmyolo.registry import HOOKS
from mmengine.hooks import Hook

from .replay_core import ReplayConfig, apply_object_crop_replay
from .replay_memory import ReplayMemory


def _seed_from(base_seed, stage, epoch, worker_id, img_id) -> int:
    key = f"{int(base_seed)}|{int(stage)}|{int(epoch)}|{int(worker_id)}|{int(img_id)}"
    h = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(h[:8], "little")


@TRANSFORMS.register_module()
class ObjectCropReplay:
    """Insert bounded old-class object crops into current-stage images."""

    def __init__(self,
                 memory_dir: str | None = None,
                 stage: int = 1,
                 experiment_seed: int = 0,
                 stats_dir: str | None = None,
                 stats_flush_every: int = 50,
                 **replay_cfg):
        self.memory_dir = memory_dir
        self.stage = int(stage)
        self.experiment_seed = int(experiment_seed)
        self.cfg = ReplayConfig.from_dict(replay_cfg)
        # stats_dir may also come from env (set by the training driver)
        self.stats_dir = stats_dir or os.environ.get("OCR_REPLAY_STATS_DIR")
        self.stats_flush_every = int(stats_flush_every)

        self._memory = None          # lazy, per worker
        self._memory_loaded = False
        self._lock = threading.Lock()
        self._agg = _new_agg()
        self._apply_count = 0

    # ---- lazy per-worker memory load ----------------------------------
    def _get_memory(self):
        if not self._memory_loaded:
            with self._lock:
                if not self._memory_loaded:
                    if (self.cfg.enabled and self.memory_dir
                            and os.path.isdir(self.memory_dir)):
                        try:
                            self._memory = ReplayMemory(self.memory_dir)
                        except Exception as e:  # loud, but do not crash training
                            print(f"[ObjectCropReplay] failed to load memory "
                                  f"{self.memory_dir}: {e}", flush=True)
                            self._memory = None
                    self._memory_loaded = True
        return self._memory

    @staticmethod
    def _worker_id() -> int:
        try:
            import torch.utils.data as tud
            info = tud.get_worker_info()
            return int(info.id) if info is not None else 0
        except Exception:
            return 0

    # ---- box helpers (support HorizontalBoxes or ndarray) -------------
    @staticmethod
    def _boxes_to_np(gt_bboxes):
        if hasattr(gt_bboxes, "tensor"):
            return gt_bboxes.tensor.detach().cpu().numpy().astype(np.float64).reshape(-1, 4)
        return np.asarray(gt_bboxes, dtype=np.float64).reshape(-1, 4)

    @staticmethod
    def _np_to_boxes_like(arr, template):
        arr = np.asarray(arr, dtype=np.float32).reshape(-1, 4)
        if hasattr(template, "tensor"):
            import torch
            return type(template)(torch.from_numpy(arr))
        return arr.astype(np.float64)

    def __call__(self, results: dict):
        if not self.cfg.enabled:
            return results
        memory = self._get_memory()
        if memory is None or len(memory) == 0:
            return results

        img = results.get("img")
        if img is None or "gt_bboxes" not in results:
            return results

        gt_bboxes = results["gt_bboxes"]
        labels = results.get("gt_bboxes_labels")
        if labels is None:
            return results

        boxes_np = self._boxes_to_np(gt_bboxes)
        labels_np = np.asarray(labels).reshape(-1).astype(np.int64)
        n_before = boxes_np.shape[0]

        epoch = int(os.environ.get("OCR_REPLAY_EPOCH", "0"))
        worker_id = self._worker_id()
        img_id = results.get("img_id", 0) or 0
        seed = _seed_from(self.experiment_seed, self.stage, epoch, worker_id, img_id)
        rng = np.random.default_rng(seed)

        new_img, new_boxes, new_labels, stats = apply_object_crop_replay(
            np.ascontiguousarray(img), boxes_np, labels_np, memory, rng, self.cfg)

        n_after = new_boxes.shape[0]
        if n_after != n_before:
            results["img"] = new_img
            results["gt_bboxes"] = self._np_to_boxes_like(new_boxes, gt_bboxes)
            results["gt_bboxes_labels"] = new_labels.astype(labels_np.dtype)
            # extend ignore flags (new boxes are NOT ignored)
            if "gt_ignore_flags" in results and results["gt_ignore_flags"] is not None:
                extra = n_after - n_before
                results["gt_ignore_flags"] = np.concatenate([
                    np.asarray(results["gt_ignore_flags"]).reshape(-1).astype(bool),
                    np.zeros(extra, dtype=bool)])

        self._accumulate(stats, available=len(memory))
        return results

    # ---- stats --------------------------------------------------------
    def _accumulate(self, stats, available):
        a = self._agg
        a["available_crops"] = available
        a["applied"] += 1 if stats.get("applied") else 0
        a["sampled"] += stats.get("sampled", 0)
        a["inserted"] += stats.get("inserted", 0)
        a["placement_attempts"] += stats.get("placement_attempts", 0)
        for k, v in stats.get("rejections", {}).items():
            a["rejections"][k] = a["rejections"].get(k, 0) + v
        for k, v in stats.get("per_class_inserted", {}).items():
            a["per_class_inserted"][str(k)] = a["per_class_inserted"].get(str(k), 0) + v
        for k, v in stats.get("per_size_inserted", {}).items():
            a["per_size_inserted"][k] = a["per_size_inserted"].get(k, 0) + v
        a["resize_scales"].extend(stats.get("resize_scales", []))
        a["object_areas"].extend(stats.get("object_areas", []))
        a["overlaps_existing"].extend(stats.get("overlaps_existing", []))
        a["overlaps_replay"].extend(stats.get("overlaps_replay", []))
        # cap the sample lists to keep memory bounded
        for k in ("resize_scales", "object_areas", "overlaps_existing", "overlaps_replay"):
            if len(a[k]) > 5000:
                a[k] = a[k][-5000:]
        self._apply_count += 1
        if self.stats_dir and (self._apply_count % self.stats_flush_every == 0):
            self._flush()

    def _flush(self):
        if not self.stats_dir:
            return
        try:
            os.makedirs(self.stats_dir, exist_ok=True)
            wid = self._worker_id()
            path = os.path.join(self.stats_dir, f"worker_{wid}.json")
            tmp = path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(_summarize_agg(self._agg), f)
            os.replace(tmp, path)
        except Exception:
            pass

    def __del__(self):
        try:
            self._flush()
        except Exception:
            pass


def _new_agg():
    return dict(available_crops=0, applied=0, sampled=0, inserted=0,
                placement_attempts=0, rejections={}, per_class_inserted={},
                per_size_inserted={"small": 0, "medium": 0, "large": 0},
                resize_scales=[], object_areas=[], overlaps_existing=[],
                overlaps_replay=[])


def _stat_summary(xs):
    if not xs:
        return {"n": 0, "mean": 0.0, "min": 0.0, "max": 0.0}
    a = np.asarray(xs, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()),
            "min": float(a.min()), "max": float(a.max())}


def _summarize_agg(a):
    return dict(
        available_crops=a["available_crops"],
        applied=a["applied"], sampled=a["sampled"], inserted=a["inserted"],
        placement_attempts=a["placement_attempts"],
        rejections=dict(a["rejections"]),
        per_class_inserted=dict(a["per_class_inserted"]),
        per_size_inserted=dict(a["per_size_inserted"]),
        resize_scale_stats=_stat_summary(a["resize_scales"]),
        object_area_stats=_stat_summary(a["object_areas"]),
        overlap_existing_stats=_stat_summary(a["overlaps_existing"]),
        overlap_replay_stats=_stat_summary(a["overlaps_replay"]),
    )


def aggregate_replay_stats(stats_dir: str) -> dict | None:
    """Sum all per-worker replay stat files into one aggregate dict."""
    if not stats_dir or not os.path.isdir(stats_dir):
        return None
    total = None
    for fn in sorted(os.listdir(stats_dir)):
        if not (fn.startswith("worker_") and fn.endswith(".json")):
            continue
        try:
            d = json.load(open(os.path.join(stats_dir, fn)))
        except Exception:
            continue
        if total is None:
            total = {k: (dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
        else:
            for k, v in d.items():
                if isinstance(v, (int, float)) and isinstance(total.get(k), (int, float)):
                    total[k] += v
                elif isinstance(v, dict):
                    td = total.setdefault(k, {})
                    for kk, vv in v.items():
                        if isinstance(vv, (int, float)):
                            td[kk] = td.get(kk, 0) + vv
    return total


@HOOKS.register_module()
class ReplayEpochHook(Hook):
    """Publish the current epoch to workers via env (Section 12.7).

    Requires ``persistent_workers=False`` so freshly spawned workers read
    the updated ``OCR_REPLAY_EPOCH`` each epoch -> deterministic per-epoch
    replay seeds.
    """
    priority = "NORMAL"

    def before_train_epoch(self, runner):
        os.environ["OCR_REPLAY_EPOCH"] = str(int(runner.epoch))


@HOOKS.register_module()
class ReplayStatsLoggerHook(Hook):
    """Aggregate per-worker replay stats once per epoch (Section 22)."""

    def __init__(self, stats_dir: str | None = None, out_jsonl: str | None = None):
        self.stats_dir = stats_dir or os.environ.get("OCR_REPLAY_STATS_DIR")
        self.out_jsonl = out_jsonl or os.environ.get("OCR_REPLAY_STATS_JSONL")

    def _aggregate(self):
        if not self.stats_dir or not os.path.isdir(self.stats_dir):
            return None
        total = None
        for fn in sorted(os.listdir(self.stats_dir)):
            if not fn.startswith("worker_") or not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.stats_dir, fn)) as f:
                    d = json.load(f)
            except Exception:
                continue
            if total is None:
                total = {k: (dict(v) if isinstance(v, dict) else v)
                         for k, v in d.items()}
            else:
                for k, v in d.items():
                    if isinstance(v, (int, float)) and k in total and isinstance(total[k], (int, float)):
                        total[k] += v
                    elif isinstance(v, dict):
                        td = total.setdefault(k, {})
                        for kk, vv in v.items():
                            if isinstance(vv, (int, float)):
                                td[kk] = td.get(kk, 0) + vv
        return total

    def after_train_epoch(self, runner):
        agg = self._aggregate()
        if agg is None:
            return
        agg["epoch"] = int(runner.epoch)
        runner.logger.info(
            f"[replay] epoch={runner.epoch} applied={agg.get('applied')} "
            f"inserted={agg.get('inserted')} sampled={agg.get('sampled')} "
            f"rejections={agg.get('rejections')}")
        if self.out_jsonl:
            try:
                os.makedirs(os.path.dirname(self.out_jsonl), exist_ok=True)
                with open(self.out_jsonl, "a") as f:
                    f.write(json.dumps(agg) + "\n")
            except Exception:
                pass
