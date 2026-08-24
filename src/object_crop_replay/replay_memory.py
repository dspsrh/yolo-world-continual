"""Bounded object-crop replay memory (Sections 12.1-12.5).

Pure logic (cv2 + numpy + stdlib), no mmyolo/torch, so it is fully unit
testable.  Responsibilities:

  * extract GT foreground crops (with a small context pad) from source
    training images, storing BOTH the full crop rectangle AND the object
    box *inside* the crop (padded-crop geometry, Section 12.4);
  * enforce a byte budget defined ONLY over the serialized crop-image
    payload (PNG bytes), Section 12.3;
  * random *class-balanced* selection (no prototype / herding /
    uncertainty / hard-example selection);
  * deterministic item IDs + per-crop checksums;
  * write an immutable snapshot: metadata.json + manifest.jsonl +
    crops/class_<id>/<item>.png.

All randomness uses a dedicated numpy Generator seeded by the replay
seed -> a fixed dataset + seed yields an identical snapshot.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict, field
from typing import Callable, Optional

import cv2
import numpy as np

from .geometry import clip_box_xyxy, box_area

# COCO area thresholds (areaRng in COCOeval): small < 32^2, large >= 96^2.
COCO_SMALL_MAX = 32 * 32       # 1024
COCO_MEDIUM_MAX = 96 * 96      # 9216


def size_category(area: float) -> str:
    if area < COCO_SMALL_MAX:
        return "small"
    if area < COCO_MEDIUM_MAX:
        return "medium"
    return "large"


def deterministic_item_id(image_id, ann_id, category_id) -> str:
    """Stable ID from source identifiers (Section 12.1)."""
    key = f"img{image_id}|ann{ann_id}|cat{category_id}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


@dataclass
class CropItem:
    item_id: str
    original_category_id: int
    contiguous_class_id: int
    class_name: str
    introduction_stage: int
    source_image_id: int
    source_annotation_id: int
    # original object box in the SOURCE image frame
    original_box_xyxy: list          # [x1,y1,x2,y2]
    source_image_width: int
    source_image_height: int
    # full crop rectangle in the SOURCE image frame (after padding+clip)
    full_crop_xyxy: list
    full_crop_width: int
    full_crop_height: int
    # object box INSIDE the crop frame (origin at crop top-left)
    object_box_in_crop_xyxy: list
    context_padding: float
    clipped: bool
    clip_amounts: list               # [left, top, right, bottom] pixels clipped by padding
    object_area: float
    coco_size: str
    serialized_bytes: int
    crop_sha256: str
    crop_path: str                   # relative to memory dir

    def to_json(self) -> dict:
        return asdict(self)


class CropExtractionError(ValueError):
    pass


def extract_crop_bgr(image_bgr: np.ndarray, box_xyxy, context_padding: float):
    """Extract a padded crop and the object box inside it.

    Returns (crop_bgr, full_crop_xyxy, object_box_in_crop_xyxy, clip_info).
    Raises CropExtractionError on invalid/degenerate input (never silent).
    """
    if image_bgr is None or image_bgr.size == 0:
        raise CropExtractionError("corrupt/empty source image")
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    if not all(np.isfinite([x1, y1, x2, y2])):
        raise CropExtractionError("non-finite box")
    if x2 <= x1 or y2 <= y1:
        raise CropExtractionError(f"non-positive box area: {box_xyxy}")

    bw = x2 - x1
    bh = y2 - y1
    pad_x = context_padding * bw
    pad_y = context_padding * bh
    px1 = x1 - pad_x
    py1 = y1 - pad_y
    px2 = x2 + pad_x
    py2 = y2 + pad_y

    # clip padded rectangle to the image
    cx1 = int(np.floor(max(0.0, px1)))
    cy1 = int(np.floor(max(0.0, py1)))
    cx2 = int(np.ceil(min(float(w), px2)))
    cy2 = int(np.ceil(min(float(h), py2)))
    if cx2 <= cx1 or cy2 <= cy1:
        raise CropExtractionError("zero-area crop after clipping")

    clip_left = max(0.0, cx1 - px1)
    clip_top = max(0.0, cy1 - py1)
    clip_right = max(0.0, px2 - cx2)
    clip_bottom = max(0.0, py2 - cy2)
    clipped = any(v > 1e-6 for v in (clip_left, clip_top, clip_right, clip_bottom)) \
        or (px1 < 0 or py1 < 0 or px2 > w or py2 > h)

    crop = image_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        raise CropExtractionError("empty crop slice")

    # object box inside the crop frame (clip the original object box to the crop)
    ox1 = float(np.clip(x1 - cx1, 0, cx2 - cx1))
    oy1 = float(np.clip(y1 - cy1, 0, cy2 - cy1))
    ox2 = float(np.clip(x2 - cx1, 0, cx2 - cx1))
    oy2 = float(np.clip(y2 - cy1, 0, cy2 - cy1))
    if ox2 <= ox1 or oy2 <= oy1:
        raise CropExtractionError("degenerate object box inside crop")

    full_crop_xyxy = [float(cx1), float(cy1), float(cx2), float(cy2)]
    obj_box_in_crop = [ox1, oy1, ox2, oy2]
    clip_info = dict(clipped=clipped,
                     clip_amounts=[clip_left, clip_top, clip_right, clip_bottom])
    return crop, full_crop_xyxy, obj_box_in_crop, clip_info


def encode_png(crop_bgr: np.ndarray) -> bytes:
    """Encode a BGR crop to PNG bytes (round-trips via cv2.imread as BGR)."""
    ok, buf = cv2.imencode(".png", crop_bgr)
    if not ok:
        raise CropExtractionError("cv2.imencode failed")
    return buf.tobytes()


class _ImageCache:
    """Tiny bounded BGR image cache to avoid re-reading multi-object images."""

    def __init__(self, maxsize: int = 96):
        self.maxsize = maxsize
        self._d: dict[str, np.ndarray] = {}
        self._order: list[str] = []

    def get(self, path: str) -> Optional[np.ndarray]:
        if path in self._d:
            return self._d[path]
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
        if img is None:
            return None
        self._d[path] = img
        self._order.append(path)
        if len(self._order) > self.maxsize:
            old = self._order.pop(0)
            self._d.pop(old, None)
        return img


@dataclass
class BuildStats:
    budget_bytes: int = 0
    payload_bytes: int = 0
    metadata_bytes: int = 0
    total_bytes: int = 0
    n_crops: int = 0
    per_class_counts: dict = field(default_factory=dict)
    per_stage_counts: dict = field(default_factory=dict)
    size_counts: dict = field(default_factory=lambda: {"small": 0, "medium": 0, "large": 0})
    crop_bytes: list = field(default_factory=list)
    rejections: dict = field(default_factory=dict)
    allocation: dict = field(default_factory=dict)  # per-class final counts

    def note_rejection(self, reason: str):
        self.rejections[reason] = self.rejections.get(reason, 0) + 1


def build_replay_memory(
    candidates: list[dict],
    out_dir: str,
    *,
    budget_mb: float,
    seed: int,
    context_padding: float = 0.05,
    class_balanced: bool = True,
    image_loader: Optional[Callable[[str], Optional[np.ndarray]]] = None,
    lineage: Optional[dict] = None,
) -> dict:
    """Build an immutable replay-memory snapshot.

    `candidates`: list of dicts, each describing one eligible OLD-class GT
    object with keys:
        image_id, ann_id, category_id, contiguous_id, class_name,
        intro_stage, bbox_xyxy (source frame), image_path,
        image_width, image_height
    Byte budget is applied to the PNG payload ONLY (Section 12.3).
    Returns the metadata dict (also written to out_dir/metadata.json).
    """
    os.makedirs(out_dir, exist_ok=True)
    crops_root = os.path.join(out_dir, "crops")
    os.makedirs(crops_root, exist_ok=True)

    budget_bytes = int(round(budget_mb * 1024 * 1024))
    rng = np.random.default_rng(seed)
    cache = _ImageCache()
    if image_loader is None:
        image_loader = cache.get

    stats = BuildStats(budget_bytes=budget_bytes)

    # group candidates by contiguous class id
    by_class: dict[int, list[dict]] = {}
    for c in candidates:
        by_class.setdefault(int(c["contiguous_id"]), []).append(c)

    # deterministic per-class shuffle with the replay RNG
    class_ids = sorted(by_class.keys())
    for cid in class_ids:
        lst = by_class[cid]
        perm = rng.permutation(len(lst))
        by_class[cid] = [lst[i] for i in perm]

    iters = {cid: iter(by_class[cid]) for cid in class_ids}
    manifest_items: list[CropItem] = []
    payload = 0

    def try_add(cand: dict) -> Optional[int]:
        """Extract+encode one candidate; write if it fits. Returns bytes added or None."""
        nonlocal payload
        img = image_loader(cand["image_path"])
        if img is None:
            stats.note_rejection("corrupt_or_missing_image")
            return None
        try:
            crop, full_xyxy, obj_in_crop, clip_info = extract_crop_bgr(
                img, cand["bbox_xyxy"], context_padding)
            png = encode_png(crop)
        except CropExtractionError as e:
            stats.note_rejection(str(e).split(":")[0].strip().replace(" ", "_"))
            return None

        nbytes = len(png)
        if payload + nbytes > budget_bytes:
            return -1  # signal "does not fit" (distinct from error None)

        cid = int(cand["contiguous_id"])
        item_id = deterministic_item_id(
            cand["image_id"], cand["ann_id"], cand["category_id"])
        rel_dir = os.path.join("crops", f"class_{cid}")
        os.makedirs(os.path.join(out_dir, rel_dir), exist_ok=True)
        rel_path = os.path.join(rel_dir, f"{item_id}.png")
        with open(os.path.join(out_dir, rel_path), "wb") as f:
            f.write(png)

        area = box_area(cand["bbox_xyxy"])
        item = CropItem(
            item_id=item_id,
            original_category_id=int(cand["category_id"]),
            contiguous_class_id=cid,
            class_name=str(cand["class_name"]),
            introduction_stage=int(cand["intro_stage"]),
            source_image_id=int(cand["image_id"]),
            source_annotation_id=int(cand["ann_id"]),
            original_box_xyxy=[float(v) for v in cand["bbox_xyxy"]],
            source_image_width=int(cand["image_width"]),
            source_image_height=int(cand["image_height"]),
            full_crop_xyxy=[float(v) for v in full_xyxy],
            full_crop_width=int(round(full_xyxy[2] - full_xyxy[0])),
            full_crop_height=int(round(full_xyxy[3] - full_xyxy[1])),
            object_box_in_crop_xyxy=[float(v) for v in obj_in_crop],
            context_padding=float(context_padding),
            clipped=bool(clip_info["clipped"]),
            clip_amounts=[float(v) for v in clip_info["clip_amounts"]],
            object_area=float(area),
            coco_size=size_category(area),
            serialized_bytes=nbytes,
            crop_sha256=hashlib.sha256(png).hexdigest(),
            crop_path=rel_path,
        )
        manifest_items.append(item)
        payload += nbytes
        stats.n_crops += 1
        stats.per_class_counts[cid] = stats.per_class_counts.get(cid, 0) + 1
        stats.per_stage_counts[item.introduction_stage] = \
            stats.per_stage_counts.get(item.introduction_stage, 0) + 1
        stats.size_counts[item.coco_size] += 1
        stats.crop_bytes.append(nbytes)
        return nbytes

    # ------- selection --------------------------------------------------
    if class_balanced and class_ids:
        # round-robin across classes -> as even as possible; deterministic
        active = list(class_ids)
        stalled_passes = 0
        while active and payload < budget_bytes:
            progressed = False
            for cid in list(active):
                if payload >= budget_bytes:
                    break
                added = None
                # try candidates from this class until one is added or class exhausted
                while True:
                    cand = next(iters[cid], None)
                    if cand is None:
                        active.remove(cid)
                        break
                    res = try_add(cand)
                    if res is None:
                        continue          # extraction error, try next in class
                    if res == -1:
                        # does not fit; put class aside for this budget
                        active.remove(cid)
                        break
                    added = res
                    progressed = True
                    break
            if not progressed:
                stalled_passes += 1
                if stalled_passes >= 1:
                    break
    else:
        # non-balanced: single global shuffled stream
        allc = [c for cid in class_ids for c in by_class[cid]]
        perm = rng.permutation(len(allc))
        for i in perm:
            if payload >= budget_bytes:
                break
            try_add(allc[i])

    stats.allocation = dict(stats.per_class_counts)
    stats.payload_bytes = payload

    # ------- write manifest + metadata ---------------------------------
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    with open(manifest_path, "w") as f:
        for it in manifest_items:
            f.write(json.dumps(it.to_json()) + "\n")
    meta_bytes_manifest = os.path.getsize(manifest_path)

    crop_bytes_arr = np.array(stats.crop_bytes) if stats.crop_bytes else np.array([0])
    metadata = {
        "version": 1,
        "seed": int(seed),
        "context_padding": float(context_padding),
        "class_balanced": bool(class_balanced),
        "budget_mb": float(budget_mb),
        "budget_bytes": int(budget_bytes),
        "payload_bytes": int(payload),
        "n_crops": int(stats.n_crops),
        "per_class_counts": {str(k): v for k, v in sorted(stats.per_class_counts.items())},
        "per_stage_counts": {str(k): v for k, v in sorted(stats.per_stage_counts.items())},
        "size_counts": stats.size_counts,
        "allocation": {str(k): v for k, v in sorted(stats.allocation.items())},
        "rejections": stats.rejections,
        "crop_size_stats": {
            "min": int(crop_bytes_arr.min()),
            "max": int(crop_bytes_arr.max()),
            "mean": float(crop_bytes_arr.mean()),
            "median": float(np.median(crop_bytes_arr)),
        },
        "lineage": lineage or {},
    }
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    # byte accounting (Section 12.3): metadata = manifest + metadata.json
    metadata_bytes = meta_bytes_manifest + os.path.getsize(meta_path)
    metadata["metadata_bytes"] = int(metadata_bytes)
    metadata["total_on_disk_bytes"] = int(payload + metadata_bytes)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    return metadata


# ------------------------------------------------------------------ reader
class ReplayMemory:
    """Read-only accessor for an immutable replay-memory snapshot."""

    def __init__(self, mem_dir: str):
        self.mem_dir = mem_dir
        meta_path = os.path.join(mem_dir, "metadata.json")
        with open(meta_path) as f:
            self.metadata = json.load(f)
        self.items: list[dict] = []
        manifest = os.path.join(mem_dir, "manifest.jsonl")
        with open(manifest) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        self.by_class: dict[int, list[dict]] = {}
        for it in self.items:
            self.by_class.setdefault(int(it["contiguous_class_id"]), []).append(it)
        self.class_ids = sorted(self.by_class.keys())
        self._crop_cache: dict[str, np.ndarray] = {}

    def __len__(self):
        return len(self.items)

    @property
    def num_classes(self):
        return len(self.class_ids)

    def sample(self, rng: np.random.Generator, k: int, class_balanced: bool = True):
        """Sample up to k items using the provided dedicated RNG."""
        if not self.items or k <= 0:
            return []
        out = []
        if class_balanced and self.class_ids:
            # pick classes uniformly at random with replacement, then a crop within
            chosen_classes = rng.choice(self.class_ids, size=k, replace=True)
            for cid in chosen_classes:
                lst = self.by_class[int(cid)]
                idx = int(rng.integers(0, len(lst)))
                out.append(lst[idx])
        else:
            idxs = rng.integers(0, len(self.items), size=k)
            out = [self.items[int(i)] for i in idxs]
        return out

    def load_crop_bgr(self, item: dict, verify: bool = False) -> Optional[np.ndarray]:
        path = os.path.join(self.mem_dir, item["crop_path"])
        if path in self._crop_cache:
            return self._crop_cache[path]
        if not os.path.exists(path):
            return None
        img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR, round-trips encode_png
        if img is None:
            return None
        if verify:
            with open(path, "rb") as f:
                if hashlib.sha256(f.read()).hexdigest() != item.get("crop_sha256"):
                    return None
        self._crop_cache[path] = img
        return img
