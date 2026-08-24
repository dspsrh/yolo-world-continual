"""Gradient Audit v2 -- YOLO-World integration layer (Section 10.2/10.3/10.6/10.7).

Builds on the validated v1 (`src.old_label_repair.gradient_diagnostics`) and the
model-agnostic core (`gradient_audit_v2_core`). Adds:

  * TRUE feature-scale attribution dL/dF_P3, dL/dF_P4, dL/dF_P5 computed w.r.t. the
    actual neck-output tensors consumed by the head (captured from `extract_feat`,
    which returns exactly those tensors -- an explicit diagnostic forward path, no
    persistent hooks). Strides/shapes are verified empirically.
  * AGE-RESOLVED source loss decomposition: pseudo_old split into pseudo_age1 /
    pseudo_age2 by class age, so the TRAINING components still reconstruct the exact
    scalar loss (age buckets partition the pseudo positives).
  * Optimizer-aware virtual update: pulls the REAL AdamW state (moments/step/betas/
    eps/wd/lr) from the live optimizer and applies the functional (stateless) delta
    from the core, then predicted + measured old-loss change, with a non-mutation
    proof. No `.step()` on the real optimizer; no `.grad` population.

Everything here is measurement-only. It never changes optimization.
"""
from __future__ import annotations

import torch

from src.old_label_repair import gradient_diagnostics as V1
from src.old_label_repair.label_repair_core import (
    SOURCE_NEW_GT, SOURCE_PSEUDO_OLD, SOURCE_REPLAY_OLD,
)
from src.multistage_gradient_audit import gradient_audit_v2_core as CORE

STRIDES = (8, 16, 32)   # P3, P4, P5

_BASE_CONFIG_REL = "configs/yoloworld_s_yolo12s_coco.py"


def build_labelrepair_model(num_classes, checkpoint, project_root):
    """Build the YOLO-World detector with the label-repair head and load a
    checkpoint (read-only). Returns the CUDA fp32 model. Shared by the GPU smoke
    and the v2 probe runner so both exercise the identical model path."""
    import os
    import torch  # noqa: F401
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmyolo.registry import MODELS
    import src.old_label_repair.label_repair_head   # noqa: F401 (register head)
    import src.old_label_repair.data_pipeline       # noqa: F401

    init_default_scope("mmyolo")
    cfg = Config.fromfile(os.path.join(project_root, _BASE_CONFIG_REL))
    cfg.model.num_train_classes = num_classes
    cfg.model.num_test_classes = num_classes
    cfg.model.bbox_head.type = "YOLOWorldHeadLabelRepair"
    cfg.model.bbox_head.confidence_weighted_loss = False
    cfg.model.bbox_head.online_teacher = False
    cfg.model.bbox_head.head_module.num_classes = num_classes
    if cfg.model.get("train_cfg"):
        cfg.model.train_cfg.assigner.num_classes = num_classes
    model = MODELS.build(cfg.model)
    if checkpoint and os.path.exists(checkpoint):
        load_checkpoint(model, checkpoint, map_location="cpu", strict=False)
    return model.to("cuda:0").float()


# --------------------------------------------------------------------------- #
# feature capture + verification                                              #
# --------------------------------------------------------------------------- #
def capture_features_and_outputs(model, inputs, ds, *, require_feat_grad=True):
    """Run extract_feat + head under the v1 _ModeGuard. Returns
    (img_feats, txt_feats, txt_masks, head_outputs). img_feats are the true
    per-stride neck outputs consumed by the head; they retain grad so dL/dF is
    computable. Caller stays inside the returned context is NOT needed -- the guard
    is applied internally per probe by the higher-level routine.
    """
    m = getattr(model, "module", model)
    img_feats, txt_feats, txt_masks = m.extract_feat(inputs, ds)
    if require_feat_grad:
        for f in img_feats:
            f.retain_grad() if f.requires_grad else f.requires_grad_(True)
    m.bbox_head.num_classes = m.num_train_classes
    outs = m.bbox_head(img_feats, txt_feats, txt_masks)
    return img_feats, txt_feats, txt_masks, outs


def verify_feature_scales(img_feats, input_hw) -> list:
    """Return per-scale {index, shape, inferred_stride, expected_stride, ok}."""
    H, W = input_hw
    out = []
    for i, f in enumerate(img_feats):
        _, C, h, w = f.shape
        stride = int(round(H / h))
        exp = STRIDES[i] if i < len(STRIDES) else None
        out.append({"index": i, "name": f"P{i+3}", "shape": list(f.shape),
                    "channels": int(C), "inferred_stride": stride,
                    "expected_stride": exp, "ok": (exp is None or stride == exp)})
    return out


# --------------------------------------------------------------------------- #
# age-resolved source decomposition (reconstructs the exact head total)        #
# --------------------------------------------------------------------------- #
def _prior_buckets(head, cls_scores, bbox_preds, bbox_dist_preds, bboxes_labels,
                   gt_source, num_imgs, proto, current_stage):
    """Compute, per positive prior, its bucket name; and the fg/keep/ass_sum needed
    to form per-bucket losses. Mirrors v1 source_decomposed_losses assignment.
    Returns dict with tensors and a {bucket_name: (B,N) bool mask}.
    """
    from mmyolo.models.utils import gt_instances_preprocess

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
    src_pad = V1._gt_source_padded(bboxes_labels, gt_source, num_imgs, max_gt)

    flatten_cls = torch.cat([c.permute(0, 2, 3, 1).reshape(num_imgs, -1, head.num_classes)
                             for c in cls_scores], dim=1)
    flatten_box = torch.cat([b.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4)
                             for b in bbox_preds], dim=1)
    flatten_dist = torch.cat([b.reshape(num_imgs, -1, head.head_module.reg_max * 4)
                              for b in bbox_dist_preds], dim=1)
    flatten_box = head.bbox_coder.decode(head.flatten_priors_train[..., :2],
                                         flatten_box, head.stride_tensor[..., 0])
    assigned = head.assigner(flatten_box.detach().type(gt_bboxes.dtype),
                             flatten_cls.detach().sigmoid(), head.flatten_priors_train,
                             gt_labels, gt_bboxes, pad_flag)
    assigned_bboxes = assigned["assigned_bboxes"]
    assigned_scores = assigned["assigned_scores"]
    fg = assigned["fg_mask_pre_prior"].bool()
    ass_sum = assigned_scores.sum().clamp(min=1)

    src_per_prior = torch.full(fg.shape, -1, dtype=torch.long, device=fg.device)
    label_per_prior = torch.full(fg.shape, -1, dtype=torch.long, device=fg.device)
    for b in range(num_imgs):
        fb = fg[b]
        if not bool(fb.any()):
            continue
        ab = assigned_bboxes[b][fb]
        d = (ab[:, None, :] - gt_bboxes[b][None, :, :]).abs().sum(-1)
        gt_idx = d.argmin(1)
        src_per_prior[b][fb] = src_pad[b][gt_idx]
        label_per_prior[b][fb] = gt_labels[b][gt_idx, 0].long()

    # bucket per positive prior
    buckets = {}

    def _add(name, mask):
        buckets[name] = buckets.get(name, torch.zeros_like(fg)) | mask

    for b in range(num_imgs):
        fb = fg[b]
        if not bool(fb.any()):
            continue
        for idx in torch.nonzero(fb, as_tuple=False).flatten().tolist():
            s = int(src_per_prior[b, idx].item())
            if s == SOURCE_NEW_GT:
                nm = "new_gt"
            elif s == SOURCE_PSEUDO_OLD:
                lab = int(label_per_prior[b, idx].item())
                age = current_stage - proto.stage_of_class(lab) if lab >= 0 else 0
                nm = f"pseudo_age{age}"
            elif s == SOURCE_REPLAY_OLD:
                nm = "replay_old"
            else:
                nm = "new_gt"
            mm = torch.zeros_like(fb)
            mm[idx] = True
            full = torch.zeros_like(fg)
            full[b] = mm
            _add(nm, full)

    return dict(flatten_cls=flatten_cls, flatten_box=flatten_box,
                flatten_dist=flatten_dist, assigned_bboxes=assigned_bboxes,
                assigned_scores=assigned_scores, fg=fg, ass_sum=ass_sum,
                bucket_masks=buckets)


def age_resolved_losses(head, cls_scores, bbox_preds, bbox_dist_preds,
                        batch_text_masks, bboxes_labels, gt_source,
                        ignore_bboxes_labels, img_metas, proto, current_stage):
    """Return {bucket_name: scalar loss} that SUM to the exact head total.
    Buckets: new_gt, pseudo_age1, pseudo_age2, ..., (replay_old), background.
    """
    from mmengine.dist import get_dist_info

    num_imgs = len(img_metas)
    P = _prior_buckets(head, cls_scores, bbox_preds, bbox_dist_preds, bboxes_labels,
                       gt_source, num_imgs, proto, current_stage)
    flatten_cls = P["flatten_cls"]; flatten_box = P["flatten_box"]
    flatten_dist = P["flatten_dist"]; assigned_bboxes = P["assigned_bboxes"]
    assigned_scores = P["assigned_scores"]; fg = P["fg"]; ass_sum = P["ass_sum"]

    ignore_mask = V1._ignore_prior_mask(head, ignore_bboxes_labels, num_imgs,
                                        flatten_cls.device, flatten_cls.dtype)
    neg_ignore = ignore_mask & (~fg)
    keep = ~neg_ignore

    if batch_text_masks is not None:
        cls_w = batch_text_masks.view(num_imgs, 1, -1).expand(
            -1, flatten_cls.shape[1], -1).to(flatten_cls)
        per_prior_cls = (head.loss_cls(flatten_cls, assigned_scores) * cls_w).sum(-1)
    else:
        per_prior_cls = head.loss_cls(flatten_cls, assigned_scores).sum(-1)

    scale = num_imgs * (get_dist_info()[1] if head.world_size == -1 else head.world_size)
    comps = {}
    bg_mask = (~fg) & keep
    comps["background_true"] = (per_prior_cls * bg_mask).sum() / ass_sum * scale

    stride_t = head.stride_tensor
    assigned_bboxes_s = assigned_bboxes / stride_t
    flatten_box_s = flatten_box / stride_t
    assigned_ltrb = head.bbox_coder.encode(
        head.flatten_priors_train[..., :2] / stride_t, assigned_bboxes_s,
        max_dis=head.head_module.reg_max - 1, eps=0.01) if fg.any() else None

    for name, src_mask in P["bucket_masks"].items():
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
                                  weight=w.expand(-1, 4).reshape(-1), avg_factor=ass_sum)
        comps[name] = (l_cls + l_box + l_dfl) * scale
    return comps


# --------------------------------------------------------------------------- #
# feature-scale gradients dL/dF_Pk                                             #
# --------------------------------------------------------------------------- #
def feature_scale_gradients(loss, img_feats):
    """dL/dF for each neck-output tensor (P3/P4/P5). Returns list of flat tensors
    (or None where unused). Uses autograd.grad; does not populate .grad."""
    grads = torch.autograd.grad(loss, list(img_feats), retain_graph=True,
                                allow_unused=True, create_graph=False)
    return [None if g is None else g.reshape(-1) for g in grads]


# --------------------------------------------------------------------------- #
# optimizer-aware virtual update from the LIVE AdamW optimizer                 #
# --------------------------------------------------------------------------- #
def read_adamw_hparams(optimizer):
    """Extract per-param-group AdamW hyperparameters from the live optimizer."""
    groups = []
    for g in optimizer.param_groups:
        betas = g.get("betas", (0.9, 0.999))
        groups.append({"lr": g["lr"], "beta1": betas[0], "beta2": betas[1],
                       "eps": g.get("eps", 1e-8), "weight_decay": g.get("weight_decay", 0.0),
                       "params": g["params"]})
    return groups


def functional_delta_for_model(model, optimizer, total_loss, *, trainable_only=True):
    """Compute delta_theta = one virtual AdamW step for EVERY trainable param, from
    the exact total training gradient + the live optimizer moments. No mutation.
    Returns {param_name: delta_tensor} and a flat concatenation aligned with the
    same param order.
    """
    m = getattr(model, "module", model)
    named = [(n, p) for n, p in m.named_parameters()
             if (p.requires_grad or not trainable_only)]
    params = [p for _, p in named]
    grads = torch.autograd.grad(total_loss, params, retain_graph=True,
                                allow_unused=True, create_graph=False)
    hp_by_param = {}
    for g in read_adamw_hparams(optimizer):
        for p in g["params"]:
            hp_by_param[id(p)] = g
    delta_by_name = {}
    for (n, p), grad in zip(named, grads):
        if grad is None:
            continue
        st = optimizer.state.get(p, {})
        exp_avg = st.get("exp_avg", torch.zeros_like(p))
        exp_avg_sq = st.get("exp_avg_sq", torch.zeros_like(p))
        step = st.get("step", 0)
        step = int(step.item()) if torch.is_tensor(step) else int(step)
        hp = hp_by_param.get(id(p))
        if hp is None:
            continue
        d = CORE.functional_adamw_delta(
            p.detach(), grad.detach(), exp_avg, exp_avg_sq, step,
            lr=hp["lr"], beta1=hp["beta1"], beta2=hp["beta2"],
            eps=hp["eps"], weight_decay=hp["weight_decay"])
        delta_by_name[n] = d.to(p.dtype)
    return delta_by_name


def old_reference_gradient(model, old_loss, *, trainable_only=True):
    """Flat g_old_ref over trainable params (aligned with functional_delta order)."""
    m = getattr(model, "module", model)
    named = [(n, p) for n, p in m.named_parameters()
             if (p.requires_grad or not trainable_only)]
    params = [p for _, p in named]
    grads = torch.autograd.grad(old_loss, params, retain_graph=True,
                                allow_unused=True, create_graph=False)
    return {n: (None if g is None else g.detach()) for (n, _), g in zip(named, grads)}


def predicted_old_loss_change(g_old_by_name, delta_by_name) -> float:
    """dot(g_old_ref, delta_theta) over the shared params. POSITIVE => harmful."""
    total = 0.0
    for n, d in delta_by_name.items():
        g = g_old_by_name.get(n)
        if g is None:
            continue
        total += float(torch.dot(g.reshape(-1).double(), d.reshape(-1).double()).item())
    return total
