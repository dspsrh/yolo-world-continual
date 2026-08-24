"""Phase 2 -- frozen stage-0 teacher pseudo-label cache (per seed).

For each seed, the frozen stage-0 checkpoint is used as the teacher for conditions
C/D. The teacher is run ONCE (offline, before any stage-1 training) on the raw
stage-1 training images and its old-class candidates are cached to disk. There is
NO runtime teacher module -- training only reads cached boxes, so the runtime
method audit stays clean (no online teacher / KD / distillation).

Teacher requirements (Section 6):
  * all parameters frozen; deterministic eval; TTA off;
  * prompt with exactly the 40 OLD classes in the recovered stage-0 order;
  * never include the 40 new classes in teacher prompts;
  * same preprocessing/geometry as the trained detector (test_pipeline);
  * candidate_floor = 0.05; class-aware NMS iou = 0.60 (native mmcv batched_nms,
    which is per-class == class-aware; documented);
  * boxes stored in RAW-image xyxy coordinates (predict rescale=True).

The builder is deterministic: cudnn.deterministic, fp32 inference, no shuffle, and
numeric values are rounded before hashing so a re-run yields a stable content hash
(excluding the explicitly non-semantic timestamp).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")
SCHEMA_VERSION = 1
CANDIDATE_FLOOR = 0.05
NMS_IOU = 0.60
BOX_ROUND = 2
SCORE_ROUND = 5


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def build_teacher_cfg(protocol_path, checkpoint, image_ann, work_dir,
                      *, candidate_floor=CANDIDATE_FLOOR, nms_iou=NMS_IOU,
                      num_workers=2, batch_size=8, img_prefix=None,
                      old_through_stage=0):
    """Build a frozen-teacher eval cfg.

    ``old_through_stage`` selects the teacher's prompt vocabulary = the CUMULATIVE
    classes learned up to and including that stage. Default 0 reproduces the
    completed 40+40 behavior EXACTLY (prompt = the 40 stage-0 classes,
    class_texts = coco_class_texts_stage0.json). For the rolling multi-stage
    teacher, when repairing stage ``t`` pass ``old_through_stage = t - 1`` so the
    teacher is prompted with all classes learned before stage ``t`` in cumulative
    order (T1: 40 T0 classes; T2: 60 T0+T1 classes). No future/current classes.
    """
    from mmengine.config import Config
    from src.object_crop_replay.protocol import load_protocol

    proto = load_protocol(protocol_path)
    # cumulative classes learned up to `old_through_stage` (== 40 T0 classes when 0)
    old_idx = list(proto.cumulative_indices(int(old_through_stage)))
    names = tuple(proto.names(old_idx))
    class_texts = os.path.join(_PROJECT_ROOT, "data", "continual_protocols",
                               proto.name,
                               f"coco_class_texts_stage{int(old_through_stage)}.json")
    n = len(names)

    cfg = Config.fromfile(BASE_CONFIG)
    cfg.model.num_train_classes = n
    cfg.model.num_test_classes = n
    cfg.model.bbox_head.head_module.num_classes = n
    if cfg.model.get("train_cfg"):
        cfg.model.train_cfg.assigner.num_classes = n
    # teacher NMS / floor semantics (native class-aware batched_nms)
    tc = dict(cfg.model.get("test_cfg", {}))
    tc["score_thr"] = float(candidate_floor)
    tc.setdefault("nms", {})
    tc["nms"] = dict(tc["nms"]); tc["nms"]["iou_threshold"] = float(nms_iou)
    tc["multi_label"] = True
    cfg.model.test_cfg = tc

    vd = cfg.val_dataloader.dataset
    vd.class_text_path = class_texts
    vd.dataset.ann_file = os.path.abspath(image_ann)
    vd.dataset.data_root = proto.data_root
    vd.dataset.data_prefix = dict(img=img_prefix or proto.train_img_prefix)
    vd.dataset.metainfo = dict(classes=names)
    vd.dataset.filter_cfg = dict(filter_empty_gt=False, min_size=0)
    cfg.val_dataloader.num_workers = num_workers
    cfg.val_dataloader.batch_size = batch_size
    cfg.val_dataloader.persistent_workers = False
    cfg.test_dataloader = cfg.val_dataloader
    # eval-only wiring; we iterate the dataloader ourselves (no evaluator).
    cfg.load_from = os.path.abspath(checkpoint)
    cfg.work_dir = os.path.abspath(work_dir)
    cfg.randomness = dict(seed=0, deterministic=True, diff_rank_seed=False)
    return cfg, proto, old_idx, names, class_texts


def _freeze_and_verify(model):
    """Freeze every parameter; return (n_params, n_trainable) for the audit."""
    n_params = 0
    n_train = 0
    for p in model.parameters():
        p.requires_grad_(False)
        n_params += p.numel()
        if p.requires_grad:
            n_train += p.numel()
    model.eval()
    return int(n_params), int(n_train)


def build_teacher_cache(protocol_path, checkpoint, seed, out_dir, image_ann,
                        *, candidate_floor=CANDIDATE_FLOOR, nms_iou=NMS_IOU,
                        max_images=None, num_workers=2, batch_size=8, guard=None,
                        img_prefix=None, old_through_stage=0):
    """Run the frozen teacher over `image_ann` images and cache old-class
    candidates. Returns the manifest dict; writes candidates.jsonl + manifest.json.

    img_prefix selects the image folder ('train2017/' for the stage-1 train cache;
    'val2017/' for the calibration/validation predictions).

    old_through_stage: teacher prompt = cumulative classes learned up to this stage
    (default 0 == the completed 40+40 behavior). See build_teacher_cfg.
    """
    import torch
    from mmengine.runner import Runner, load_checkpoint

    out_dir = os.path.abspath(out_dir)
    if guard is not None:
        guard(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    cfg, proto, old_idx, names, class_texts = build_teacher_cfg(
        protocol_path, checkpoint, image_ann, out_dir,
        candidate_floor=candidate_floor, nms_iou=nms_iou,
        num_workers=num_workers, batch_size=batch_size, img_prefix=img_prefix,
        old_through_stage=old_through_stage)

    runner = Runner.from_cfg(cfg)
    model = runner.model
    # load teacher weights explicitly and freeze (fp32 eval)
    load_checkpoint(model, os.path.abspath(checkpoint), map_location="cpu",
                    strict=False)
    model = model.to("cuda:0").float()
    n_params, n_train = _freeze_and_verify(model)
    assert n_train == 0, f"teacher not fully frozen: {n_train} trainable params"

    n2i = proto._load_name2cocoid()  # noqa: SLF001
    # predicted label k (0..39) -> old class index k -> names/ids
    label_to_meta = {}
    for k in old_idx:
        name = proto.class_order[k]
        label_to_meta[k] = {
            "class_name": name,
            "original_category_id": int(n2i[name]),
            "internal_stage0_id": int(k),
            "cumulative_id": int(k),      # old classes are first in cumulative vocab
        }

    dataloader = runner.test_dataloader
    records = []            # one dict per image (only images with >=1 candidate)
    n_images = 0
    n_candidates = 0
    t0 = time.time()

    with torch.no_grad():
        for data in dataloader:
            outputs = model.test_step(data)   # list[DetDataSample], raw coords
            for ds in outputs:
                n_images += 1
                if max_images is not None and n_images > max_images:
                    break
                pi = ds.pred_instances
                img_id = int(ds.get("img_id", ds.metainfo.get("img_id")))
                ori_h, ori_w = ds.metainfo.get("ori_shape", (0, 0))
                img_path = ds.metainfo.get("img_path", "")
                path_id = os.path.basename(img_path)
                bboxes = pi.bboxes.detach().cpu().numpy()
                scores = pi.scores.detach().cpu().numpy()
                labels = pi.labels.detach().cpu().numpy()
                cands = []
                for b, s, l in zip(bboxes, scores, labels):
                    s = float(s)
                    if s < candidate_floor:
                        continue
                    lk = int(l)
                    meta = label_to_meta.get(lk)
                    if meta is None:
                        continue
                    x1 = round(float(b[0]), BOX_ROUND); y1 = round(float(b[1]), BOX_ROUND)
                    x2 = round(float(b[2]), BOX_ROUND); y2 = round(float(b[3]), BOX_ROUND)
                    cands.append({
                        "box_xyxy": [x1, y1, x2, y2],
                        "score": round(s, SCORE_ROUND),
                        **meta,
                    })
                if cands:
                    # deterministic order within an image
                    cands.sort(key=lambda c: (-c["score"], c["internal_stage0_id"],
                                              c["box_xyxy"][0], c["box_xyxy"][1]))
                    records.append({
                        "image_id": img_id,
                        "image_path_id": path_id,
                        "width": int(ori_w), "height": int(ori_h),
                        "num_candidates": len(cands),
                        "candidates": cands,
                    })
                    n_candidates += len(cands)
            if max_images is not None and n_images > max_images:
                break

    records.sort(key=lambda r: r["image_id"])
    dt = time.time() - t0

    # write candidates.jsonl (semantic payload) + compute content hash
    cand_path = os.path.join(out_dir, "candidates.jsonl")
    if guard is not None:
        guard(cand_path)
    lines = [json.dumps(r, sort_keys=True, separators=(",", ":")) for r in records]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    with open(cand_path, "wb") as f:
        f.write(payload)
    content_hash = _sha256_bytes(payload)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "seed": int(seed),
        "protocol": proto.name,
        "teacher_checkpoint": os.path.abspath(checkpoint),
        "teacher_checkpoint_sha256": _sha256_file(checkpoint),
        "teacher_config_base": BASE_CONFIG,
        "class_text_path": class_texts,
        "class_text_sha256": _sha256_file(class_texts),
        "prompt_names": list(names),
        "prompt_order_contiguous_ids": [int(i) for i in old_idx],
        "num_prompt_classes": len(names),
        "old_through_stage": int(old_through_stage),
        "teacher_prompt_class_texts": os.path.basename(class_texts),
        "candidate_floor": float(candidate_floor),
        "nms": {"type": "native_batched_nms_class_aware", "iou_threshold": float(nms_iou),
                "note": "mmcv batched_nms keyed by label == per-class NMS"},
        "preprocessing": {"pipeline": ["LoadImageFromFile", "YOLOv5KeepRatioResize(640)",
                          "LetterResize(640,pad114,no_scale_up)"], "rescale_to_raw": True},
        "box_round_decimals": BOX_ROUND, "score_round_decimals": SCORE_ROUND,
        "image_ann": os.path.abspath(image_ann),
        "img_prefix": img_prefix or proto.train_img_prefix,
        "num_images_processed": n_images if max_images is None else min(n_images, max_images),
        "num_images_with_candidates": len(records),
        "num_candidates": n_candidates,
        "teacher_total_params": n_params,
        "teacher_trainable_params": n_train,
        "candidates_file": cand_path,
        "candidates_sha256_no_timestamp": content_hash,
        "candidates_bytes": len(payload),
        "creation_command": "python -m tools.old_label_repair.build_teacher_cache ...",
        "python": sys.executable, "seed_recorded": int(seed),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_seconds": dt,
        "smoke_max_images": max_images,
    }
    man_path = os.path.join(out_dir, "manifest.json")
    if guard is not None:
        guard(man_path)
    with open(man_path, "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest


# ------------------------------------------------------------------ reader
class TeacherCache:
    """Read-only accessor for a teacher candidate cache (keyed by image id)."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        with open(os.path.join(cache_dir, "manifest.json")) as f:
            self.manifest = json.load(f)
        self.by_image: dict[int, dict] = {}
        cpath = os.path.join(cache_dir, "candidates.jsonl")
        with open(cpath) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                self.by_image[int(r["image_id"])] = r
        # integrity: verify content hash of the on-disk payload
        with open(cpath, "rb") as f:
            got = _sha256_bytes(f.read())
        self.content_ok = (got == self.manifest.get("candidates_sha256_no_timestamp"))

    def candidates_for(self, image_id: int):
        r = self.by_image.get(int(image_id))
        return r["candidates"] if r else []

    def __len__(self):
        return len(self.by_image)
