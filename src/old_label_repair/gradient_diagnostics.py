"""Section 12 -- branch/scale-aware gradient diagnostics (NO correction).

Non-interventional analysis: decompose the head loss by TARGET SOURCE and measure,
per parameter group, the direction/magnitude/conflict of each source's gradient.
This changes NOTHING about training: no optimizer step, no `.grad` accumulation,
no optimizer/scaler/EMA/BN/RNG mutation. Diagnostics run on FIXED probe batches at
epochs 0/5/10/19 via ``torch.autograd.grad``.

Source decomposition (reconstructs the exact head total within tolerance):
    L_new         positives assigned to current-stage authoritative GT
    L_pseudo      positives assigned to old pseudo-positive targets
    L_replay      positives assigned to replayed old-crop targets
    L_background   remaining unmasked negative classification supervision
    (ignore regions contribute no positive loss and remove only the corresponding
     negative classification elements)

For classification, positives are split by assigned target source and the remaining
non-positive, non-ignored priors form L_background. For box + DFL, foreground
elements are split by assigned target source. Each component uses the SAME
normalization (assigned_scores_sum) and scaling (num_imgs*world_size) as the base
head, so L_new+L_pseudo+L_replay+L_background == base total (tested).
"""
from __future__ import annotations

import numpy as np
import torch

from src.old_label_repair.label_repair_core import (
    SOURCE_NEW_GT, SOURCE_PSEUDO_OLD, SOURCE_REPLAY_OLD, SOURCE_NAMES,
)

SOURCES = (SOURCE_NEW_GT, SOURCE_PSEUDO_OLD, SOURCE_REPLAY_OLD)


# --------------------------------------------------------------------------
# Parameter groups (Section 12). The neck is a shared bidirectional graph, so
# per-stride P3/P4/P5 attribution is APPROXIMATE (documented). No objectness
# group is created (the head has no objectness branch).
# --------------------------------------------------------------------------
def build_param_groups(model) -> dict:
    m = getattr(model, "module", model)
    groups = {
        "late_backbone": [], "neck_p3": [], "neck_p4": [], "neck_p5": [],
        "neck_shared": [], "cls_head": [], "box_dfl_head": [], "other": [],
    }
    names = {k: [] for k in groups}
    for name, p in m.named_parameters():
        if not p.requires_grad:
            continue
        g = _classify_param(name)
        groups[g].append(p)
        names[g].append(name)
    counts = {k: int(sum(x.numel() for x in v)) for k, v in groups.items()}
    return {"params": groups, "names": names, "counts": counts}


def _classify_param(name: str) -> str:
    if "backbone.image_model.backbone_layers." in name:
        try:
            idx = int(name.split("backbone_layers.")[1].split(".")[0])
            return "late_backbone" if idx >= 4 else "other"
        except Exception:
            return "other"
    if name.startswith("bbox_head.head_module.cls_preds") or \
       name.startswith("bbox_head.head_module.cls_contrasts"):
        return "cls_head"
    if name.startswith("bbox_head.head_module.reg_preds"):
        return "box_dfl_head"
    if name.startswith("neck."):
        # best-effort per-stride attribution (approximate; documented)
        if "top_down_layers.1" in name or "bottom_up_layers.0" in name:
            return "neck_p3"
        if "top_down_layers.0" in name or "downsample_layers.0" in name:
            return "neck_p4"
        if "bottom_up_layers.1" in name or "downsample_layers.1" in name:
            return "neck_p5"
        return "neck_shared"
    return "other"


# --------------------------------------------------------------------------
# Source-decomposed loss
# --------------------------------------------------------------------------
def _gt_source_padded(bboxes_labels, gt_source, num_imgs, max_gt):
    """Build [B, max_gt] source ids aligned with gt_instances_preprocess order."""
    out = torch.full((num_imgs, max_gt), -1, dtype=torch.long,
                     device=bboxes_labels.device)
    for b in range(num_imgs):
        sel = bboxes_labels[:, 0] == b
        s = gt_source[sel]
        n = min(len(s), max_gt)
        if n > 0:
            out[b, :n] = s[:n]
    return out


def source_decomposed_losses(head, cls_scores, bbox_preds, bbox_dist_preds,
                             batch_text_masks, bboxes_labels, gt_source,
                             ignore_bboxes_labels, img_metas):
    """Return dict of per-source scalar losses that sum to the base head total.

    gt_source: [N] long tensor aligned with bboxes_labels rows (source id per GT).
    """
    from mmyolo.models.utils import gt_instances_preprocess
    from mmengine.dist import get_dist_info

    num_imgs = len(img_metas)
    featmap_sizes = [c.shape[2:] for c in cls_scores]
    if featmap_sizes != head.featmap_sizes_train:
        head.featmap_sizes_train = featmap_sizes
        mlvl = head.prior_generator.grid_priors(
            featmap_sizes, dtype=cls_scores[0].dtype, device=cls_scores[0].device,
            with_stride=True)
        head.num_level_priors = [len(n) for n in mlvl]
        head.flatten_priors_train = torch.cat(mlvl, dim=0)
        head.stride_tensor = head.flatten_priors_train[..., [2]]

    gt_info = gt_instances_preprocess(bboxes_labels, num_imgs)
    gt_labels = gt_info[:, :, :1]
    gt_bboxes = gt_info[:, :, 1:]
    max_gt = gt_bboxes.shape[1]
    pad_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()
    src_pad = _gt_source_padded(bboxes_labels, gt_source, num_imgs, max_gt)

    flatten_cls = torch.cat([c.permute(0, 2, 3, 1).reshape(num_imgs, -1, head.num_classes)
                             for c in cls_scores], dim=1)
    flatten_box = torch.cat([b.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
                             for b in bbox_preds], dim=1)
    flatten_dist = torch.cat([b.reshape(num_imgs, -1, head.head_module.reg_max * 4)
                              for b in bbox_dist_preds], dim=1)
    flatten_box = head.bbox_coder.decode(head.flatten_priors_train[..., :2],
                                         flatten_box, head.stride_tensor[..., 0])

    assigned = head.assigner((flatten_box.detach()).type(gt_bboxes.dtype),
                             flatten_cls.detach().sigmoid(), head.flatten_priors_train,
                             gt_labels, gt_bboxes, pad_flag)
    assigned_bboxes = assigned["assigned_bboxes"]
    assigned_scores = assigned["assigned_scores"]
    fg = assigned["fg_mask_pre_prior"].bool()
    ass_sum = assigned_scores.sum().clamp(min=1)

    # map positive prior -> gt idx -> source
    src_per_prior = torch.full(fg.shape, -1, dtype=torch.long, device=fg.device)
    for b in range(num_imgs):
        fb = fg[b]
        if not bool(fb.any()):
            continue
        ab = assigned_bboxes[b][fb]                       # (P,4)
        d = (ab[:, None, :] - gt_bboxes[b][None, :, :]).abs().sum(-1)  # (P,max_gt)
        gt_idx = d.argmin(1)
        src_per_prior[b][fb] = src_pad[b][gt_idx]

    # ignore mask (negative-only)
    ignore_mask = _ignore_prior_mask(head, ignore_bboxes_labels, num_imgs,
                                     flatten_cls.device, flatten_cls.dtype)
    neg_ignore = ignore_mask & (~fg)
    keep = (~neg_ignore)

    # ---- classification per-prior ----
    if batch_text_masks is not None:
        cls_w = batch_text_masks.view(num_imgs, 1, -1).expand(
            -1, flatten_cls.shape[1], -1).to(flatten_cls)
        per_prior_cls = (head.loss_cls(flatten_cls, assigned_scores) * cls_w).sum(-1)
    else:
        per_prior_cls = head.loss_cls(flatten_cls, assigned_scores).sum(-1)

    comps = {}
    scale = num_imgs * (get_dist_info()[1] if head.world_size == -1 else head.world_size)

    # background = non-positive, non-ignored
    bg_mask = (~fg) & keep
    comps["L_background"] = (per_prior_cls * bg_mask).sum() / ass_sum * scale

    # box/dfl positives (shared prep)
    assigned_bboxes_s = assigned_bboxes / head.stride_tensor
    flatten_box_s = flatten_box / head.stride_tensor
    assigned_ltrb = head.bbox_coder.encode(
        head.flatten_priors_train[..., :2] / head.stride_tensor, assigned_bboxes_s,
        max_dis=head.head_module.reg_max - 1, eps=0.01) if fg.any() else None

    for s in SOURCES:
        name = f"L_{SOURCE_NAMES[s]}"
        src_mask = fg & (src_per_prior == s)                      # (B,N)
        # cls positives of this source
        l_cls = (per_prior_cls * src_mask).sum() / ass_sum
        l_box = flatten_box.sum() * 0.0
        l_dfl = flatten_box.sum() * 0.0
        if bool(src_mask.any()):
            m4 = src_mask.unsqueeze(-1).repeat(1, 1, 4)
            pred_pos = torch.masked_select(flatten_box_s, m4).reshape(-1, 4)
            tgt_pos = torch.masked_select(assigned_bboxes_s, m4).reshape(-1, 4)
            w = torch.masked_select(assigned_scores.sum(-1), src_mask).unsqueeze(-1)
            l_box = head.loss_bbox(pred_pos, tgt_pos, weight=w) / ass_sum
            dist_pos = flatten_dist[src_mask]
            ltrb_pos = torch.masked_select(assigned_ltrb, m4).reshape(-1, 4)
            l_dfl = head.loss_dfl(dist_pos.reshape(-1, head.head_module.reg_max),
                                  ltrb_pos.reshape(-1),
                                  weight=w.expand(-1, 4).reshape(-1),
                                  avg_factor=ass_sum)
        comps[name] = (l_cls + l_box + l_dfl) * scale

    # bookkeeping counts
    counts = {SOURCE_NAMES[s]: int((fg & (src_per_prior == s)).sum().item())
              for s in SOURCES}
    counts["background_priors"] = int(bg_mask.sum().item())
    counts["ignored_negative_priors"] = int(neg_ignore.sum().item())
    return comps, counts


def _ignore_prior_mask(head, ignore_bboxes_labels, num_imgs, device, dtype):
    N = head.flatten_priors_train.shape[0]
    mask = torch.zeros((num_imgs, N), dtype=torch.bool, device=device)
    ig = ignore_bboxes_labels
    if ig is None or (hasattr(ig, "numel") and ig.numel() == 0):
        return mask
    ig = ig.to(device)
    px = head.flatten_priors_train[:, 0].unsqueeze(1)
    py = head.flatten_priors_train[:, 1].unsqueeze(1)
    for b in range(num_imgs):
        sel = ig[:, 0] == b
        if not bool(sel.any()):
            continue
        boxes = ig[sel][:, 2:6].to(dtype)
        inside = ((px >= boxes[:, 0]) & (px < boxes[:, 2]) &
                  (py >= boxes[:, 1]) & (py < boxes[:, 3]))
        mask[b] = inside.any(dim=1)
    return mask


# --------------------------------------------------------------------------
# Gradient probing (no optimizer step, no state mutation)
# --------------------------------------------------------------------------
class _ModeGuard:
    """Put the model in train() (so the head emits dist preds) but freeze all
    BatchNorm running stats; snapshot/restore training flags + RNG."""

    def __init__(self, model):
        self.model = getattr(model, "module", model)

    def __enter__(self):
        self._flags = {id(m): m.training for m in self.model.modules()}
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = (torch.cuda.get_rng_state_all()
                          if torch.cuda.is_available() else None)
        self._np_rng = np.random.get_state()
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d,
                              torch.nn.BatchNorm3d, torch.nn.SyncBatchNorm)):
                m.eval()   # do not update running stats
        return self

    def __exit__(self, *exc):
        for m in self.model.modules():
            m.training = self._flags.get(id(m), m.training)
        torch.set_rng_state(self._cpu_rng)
        if self._cuda_rng is not None:
            torch.cuda.set_rng_state_all(self._cuda_rng)
        np.random.set_state(self._np_rng)
        return False


def _flat_grad(loss, params):
    grads = torch.autograd.grad(loss, params, retain_graph=True,
                                allow_unused=True, create_graph=False)
    flat = []
    for g in grads:
        if g is None:
            continue
        flat.append(g.reshape(-1))
    if not flat:
        return None
    return torch.cat(flat)


def probe_gradients(model, batch, param_groups, *, count_norm_counts=None):
    """Compute per-source, per-group gradient stats for one probe batch.

    batch: dict with 'inputs' (B,3,H,W) preprocessed, and 'data_samples' dict with
           bboxes_labels, texts, img_metas, ignore_bboxes_labels, gt_source.
    Returns a list of record dicts (one per group x source-pair) + raw norms.
    """
    m = getattr(model, "module", model)
    inputs = batch["inputs"]
    ds = batch["data_samples"]
    gt_source = ds["gt_source"]

    records = []
    with _ModeGuard(model):
        img_feats, txt_feats, txt_masks = m.extract_feat(inputs, ds)
        m.bbox_head.num_classes = m.num_train_classes
        outs = m.bbox_head(img_feats, txt_feats, txt_masks)
        cls_scores, bbox_preds, bbox_dist_preds = outs
        comps, counts = source_decomposed_losses(
            m.bbox_head, cls_scores, bbox_preds, bbox_dist_preds, txt_masks,
            ds["bboxes_labels"], gt_source, ds.get("ignore_bboxes_labels"),
            ds["img_metas"])

        # reconstruction check vs the head's ACTUAL total (ignore-aware)
        total_recon = sum(comps.values())
        base_total = None
        if hasattr(m.bbox_head, "loss_by_feat"):
            try:
                m.bbox_head._ignore_bboxes_labels = ds.get("ignore_bboxes_labels")
                base = m.bbox_head.loss_by_feat(
                    cls_scores, bbox_preds, bbox_dist_preds, txt_masks,
                    ds["bboxes_labels"], ds["img_metas"])
                base_total = float(sum(v.detach() for v in base.values()))
            except Exception:
                base_total = None

        # per (group, source) raw gradient vectors
        grp = param_groups["params"]
        grads = {}   # (group, source) -> flat tensor
        for gname, params in grp.items():
            if not params:
                continue
            for sname, loss in comps.items():
                fg = _flat_grad(loss, params)
                grads[(gname, sname)] = fg

        # pairs of interest per group. NOTE: component keys carry the source
        # suffix (L_new_gt / L_pseudo_old / L_replay_old / L_background) exactly
        # as produced by source_decomposed_losses -- they MUST match here.
        L_NEW = f"L_{SOURCE_NAMES[SOURCE_NEW_GT]}"        # L_new_gt
        L_PSE = f"L_{SOURCE_NAMES[SOURCE_PSEUDO_OLD]}"    # L_pseudo_old
        L_REP = f"L_{SOURCE_NAMES[SOURCE_REPLAY_OLD]}"    # L_replay_old
        pairs = [(L_NEW, L_PSE), (L_NEW, L_REP), (L_PSE, L_REP)]
        for gname in grp:
            if not grp[gname]:
                continue
            g_bg = grads.get((gname, "L_background"))
            g_pse = grads.get((gname, L_PSE))
            g_rep = grads.get((gname, L_REP))
            # cos(background, pseudo+replay)
            if g_bg is not None and (g_pse is not None or g_rep is not None):
                g_pr = _safe_add(g_pse, g_rep)
                records.append(_pair_record(gname, "L_background", "L_pseudo+L_replay",
                                            g_bg, g_pr, param_groups["counts"][gname]))
            for a, b in pairs:
                ga = grads.get((gname, a))
                gb = grads.get((gname, b))
                records.append(_pair_record(gname, a, b, ga, gb,
                                            param_groups["counts"][gname]))

    recon = float(total_recon.detach())
    return {
        "components": {k: float(v.detach()) for k, v in comps.items()},
        "total_reconstructed": recon,
        "base_total": base_total,
        "reconstruction_abs_err": (None if base_total is None
                                   else abs(recon - base_total)),
        "counts": counts,
        "records": records,
    }


def _safe_add(a, b):
    if a is None:
        return b
    if b is None:
        return a
    n = min(a.numel(), b.numel())
    return a[:n] + b[:n]


# --------------------------------------------------------------------------
# Fixed probe-batch construction (deterministic letterbox geometry; explicit
# source tracking). Uses only training-permitted inputs + the frozen teacher
# cache/thresholds. Replay (source=replay_old) probes are optional; absent
# sources are reported as structured nulls, not zero cosines.
# --------------------------------------------------------------------------
def _letterbox(img_bgr, size=640, pad_val=114):
    import cv2
    h, w = img_bgr.shape[:2]
    scale = min(size / h, size / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas = np.full((size, size, 3), pad_val, dtype=np.uint8)
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, scale, left, top


def _xform_boxes(boxes, scale, left, top):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    b = b * scale
    b[:, [0, 2]] += left
    b[:, [1, 3]] += top
    return b


def build_probe_batch(protocol_path, image_ann, image_ids, cache_dir,
                      thresholds_path, *, img_prefix="train2017/", size=640,
                      candidate_floor=0.05):
    """Build ONE fixed probe batch (new_gt + pseudo_old + ignore) with sources.

    Returns a dict {inputs, data_samples:{bboxes_labels, gt_source, texts,
    img_metas, ignore_bboxes_labels}, manifest}. Deterministic given the inputs.
    """
    import json
    import os
    import cv2
    from src.object_crop_replay.protocol import load_protocol
    from src.old_label_repair.label_repair_core import repair_image
    from src.old_label_repair.teacher import TeacherCache

    proto = load_protocol(protocol_path)
    cum_idx = proto.cumulative_indices(proto.num_stages - 1)
    cum_names = [proto.class_order[i] for i in cum_idx]
    n2i = proto._load_name2cocoid()  # noqa: SLF001
    cocoid2contig = {int(n2i[proto.class_order[i]]): i for i in range(proto.num_classes)}

    with open(image_ann) as f:
        coco = json.load(f)
    imgs = {int(im["id"]): im for im in coco["images"]}
    anns_by_img = {}
    for a in coco["annotations"]:
        anns_by_img.setdefault(int(a["image_id"]), []).append(a)

    tc = TeacherCache(cache_dir)
    with open(thresholds_path) as f:
        tf = json.load(f)
    thresholds = {
        "tau_pos": {int(k): v for k, v in tf.get("tau_pos", {}).items()},
        "tau_ignore": {int(k): v for k, v in tf.get("tau_ignore", {}).items()},
        "global_tau_pos": tf.get("global_tau_pos"),
        "global_tau_ignore": tf.get("global_tau_ignore"),
    }
    data_root = proto.data_root

    batch_imgs = []
    rows = []           # [batch_idx, label, x1,y1,x2,y2]
    sources = []
    ignore_rows = []
    for bi, iid in enumerate(image_ids):
        im = imgs[iid]
        path = os.path.join(data_root, img_prefix, im["file_name"])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError(f"probe image missing: {path}")
        H, W = img.shape[:2]
        # current-stage (new) GT
        cur_boxes = []
        cur_labels = []
        for a in anns_by_img.get(iid, []):
            x, y, w, h = a["bbox"]
            if w <= 0 or h <= 0:
                continue
            cid = cocoid2contig.get(int(a["category_id"]))
            if cid is None:
                continue
            cur_boxes.append([x, y, x + w, y + h])
            cur_labels.append(cid)
        cur_boxes_np = np.asarray(cur_boxes, dtype=np.float64).reshape(-1, 4)
        # teacher pseudo/ignore
        cands = [{"contiguous_id": int(c["cumulative_id"]), "score": float(c["score"]),
                  "box_xyxy": c["box_xyxy"]} for c in tc.candidates_for(iid)]
        rep = repair_image(cands, cur_boxes_np, (W, H), thresholds,
                           candidate_floor=candidate_floor)
        # letterbox
        canvas, scale, left, top = _letterbox(img, size=size)
        batch_imgs.append(canvas)
        # new GT
        if cur_boxes_np.shape[0]:
            tb = _xform_boxes(cur_boxes_np, scale, left, top)
            for b4, lab in zip(tb, cur_labels):
                rows.append([bi, lab, *b4]); sources.append(SOURCE_NEW_GT)
        # pseudo
        if rep.pseudo_boxes.shape[0]:
            tb = _xform_boxes(rep.pseudo_boxes, scale, left, top)
            for b4, lab in zip(tb, rep.pseudo_labels):
                rows.append([bi, int(lab), *b4]); sources.append(SOURCE_PSEUDO_OLD)
        # ignore
        if rep.ignore_boxes.shape[0]:
            tb = _xform_boxes(rep.ignore_boxes, scale, left, top)
            for b4, lab in zip(tb, rep.ignore_labels):
                ignore_rows.append([bi, int(lab), *b4])

    import torch as _t
    inputs = np.stack([c[:, :, ::-1].transpose(2, 0, 1) for c in batch_imgs], 0)  # BGR->RGB,CHW
    inputs = _t.from_numpy(np.ascontiguousarray(inputs)).float() / 255.0
    bboxes_labels = _t.tensor(rows, dtype=_t.float32) if rows else _t.zeros((0, 6))
    gt_source = _t.tensor(sources, dtype=_t.long) if sources else _t.zeros((0,), dtype=_t.long)
    ignore_bboxes_labels = (_t.tensor(ignore_rows, dtype=_t.float32)
                            if ignore_rows else _t.zeros((0, 6)))
    texts = [[nm for nm in cum_names] for _ in image_ids]   # per-image list of strings
    img_metas = [{"batch_input_shape": (size, size), "img_id": int(iid)}
                 for iid in image_ids]
    manifest = {"image_ids": [int(i) for i in image_ids], "size": size,
                "num_new": int((gt_source == SOURCE_NEW_GT).sum()),
                "num_pseudo": int((gt_source == SOURCE_PSEUDO_OLD).sum()),
                "num_ignore": int(ignore_bboxes_labels.shape[0]),
                "cache": cache_dir, "thresholds": thresholds_path}
    return {"inputs": inputs,
            "data_samples": {"bboxes_labels": bboxes_labels, "gt_source": gt_source,
                             "texts": texts, "img_metas": img_metas,
                             "ignore_bboxes_labels": ignore_bboxes_labels},
            "manifest": manifest}


def to_cuda(batch, device="cuda:0"):
    batch["inputs"] = batch["inputs"].to(device)
    ds = batch["data_samples"]
    for k in ("bboxes_labels", "gt_source", "ignore_bboxes_labels"):
        if k in ds and hasattr(ds[k], "to"):
            ds[k] = ds[k].to(device)
    return batch


def _pair_record(group, sa, sb, ga, gb, group_param_count):
    rec = {"group": group, "source_a": sa, "source_b": sb,
           "param_count": group_param_count}
    if ga is None or gb is None:
        rec.update({"status": "null", "reason": "missing_source_gradient",
                    "norm_a": None if ga is None else float(ga.norm()),
                    "norm_b": None if gb is None else float(gb.norm()),
                    "dot": None, "cosine": None, "norm_ratio": None,
                    "conflict": None})
        return rec
    n = min(ga.numel(), gb.numel())
    ga, gb = ga[:n], gb[:n]
    na, nb = float(ga.norm()), float(gb.norm())
    dot = float((ga * gb).sum())
    cos = dot / (na * nb) if na > 0 and nb > 0 else None
    rec.update({"status": "ok", "norm_a": na, "norm_b": nb, "dot": dot,
                "cosine": cos, "norm_ratio": (na / nb) if nb > 0 else None,
                "conflict": (cos is not None and cos < 0)})
    return rec
