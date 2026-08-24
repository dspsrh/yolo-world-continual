"""Ignore-aware YOLO-World head for label-repair conditions C/D (Section 8).

``YOLOWorldHeadLabelRepair`` is a drop-in subclass of ``YOLOWorldHead``. Its ONLY
behavioural change vs. the base head is:

  * medium-confidence teacher IGNORE regions (threaded as ``ignore_bboxes_labels``
    by the label-repair collate/preprocessor) remove ONLY the NEGATIVE
    classification / background supervision at priors whose center falls inside an
    ignore box AND that are NOT positive (positive supervision always wins).

Pseudo-positive boxes are ordinary positives (they arrive via the normal
``bboxes_labels`` path) -> normal TAL assignment, normal cls/box/DFL losses,
positive weight 1.0, no confidence weighting. Box/DFL losses are untouched.

When no ignore boxes are present the loss is BYTE-identical to the base head, so
A/B (and D vs C with the same cache/thresholds) stay comparable and the
reconstruction test L_orig == L(no-ignore) holds.

This head performs NO knowledge distillation, NO online teacher, NO gradient
correction. ``confidence_weighted_loss`` / ``online_teacher`` are recorded flags
that MUST be False (enforced by method_audit_ext).
"""
from __future__ import annotations

import torch
from mmengine.dist import get_dist_info
from mmyolo.models.utils import gt_instances_preprocess
from mmyolo.registry import MODELS

from yolo_world.models.dense_heads.yolo_world_head import YOLOWorldHead


@MODELS.register_module()
class YOLOWorldHeadLabelRepair(YOLOWorldHead):
    def __init__(self, *args, confidence_weighted_loss: bool = False,
                 online_teacher: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        # recorded invariants (audited; must stay False)
        self.confidence_weighted_loss = bool(confidence_weighted_loss)
        self.online_teacher = bool(online_teacher)
        self._ignore_bboxes_labels = None
        self.last_ignore_stats = {}

    def loss(self, img_feats, txt_feats, txt_masks, batch_data_samples):
        # stash ignore boxes (if provided by the LR collate/preprocessor)
        if isinstance(batch_data_samples, dict):
            self._ignore_bboxes_labels = batch_data_samples.get(
                "ignore_bboxes_labels", None)
        else:
            self._ignore_bboxes_labels = None
        return super().loss(img_feats, txt_feats, txt_masks, batch_data_samples)

    def _ignore_prior_mask(self, num_imgs, device, dtype):
        """(B, N) bool mask: prior centers inside any ignore box, per image."""
        priors_xy = self.flatten_priors_train[:, :2]          # (N,2) input-img px
        N = priors_xy.shape[0]
        mask = torch.zeros((num_imgs, N), dtype=torch.bool, device=device)
        ig = self._ignore_bboxes_labels
        if ig is None or (hasattr(ig, "numel") and ig.numel() == 0):
            return mask
        ig = ig.to(device)
        px = priors_xy[:, 0].unsqueeze(1)                     # (N,1)
        py = priors_xy[:, 1].unsqueeze(1)
        for b in range(num_imgs):
            sel = ig[:, 0] == b
            if not bool(sel.any()):
                continue
            boxes = ig[sel][:, 2:6].to(dtype)                 # (M,4) xyxy
            inside = ((px >= boxes[:, 0]) & (px < boxes[:, 2]) &
                      (py >= boxes[:, 1]) & (py < boxes[:, 3]))   # (N,M)
            mask[b] = inside.any(dim=1)
        return mask

    def loss_by_feat(self, cls_scores, bbox_preds, bbox_dist_preds,
                     batch_text_masks, batch_gt_instances, batch_img_metas,
                     batch_gt_instances_ignore=None):
        num_imgs = len(batch_img_metas)

        current_featmap_sizes = [c.shape[2:] for c in cls_scores]
        if current_featmap_sizes != self.featmap_sizes_train:
            self.featmap_sizes_train = current_featmap_sizes
            mlvl_priors_with_stride = self.prior_generator.grid_priors(
                self.featmap_sizes_train, dtype=cls_scores[0].dtype,
                device=cls_scores[0].device, with_stride=True)
            self.num_level_priors = [len(n) for n in mlvl_priors_with_stride]
            self.flatten_priors_train = torch.cat(mlvl_priors_with_stride, dim=0)
            self.stride_tensor = self.flatten_priors_train[..., [2]]

        gt_info = gt_instances_preprocess(batch_gt_instances, num_imgs)
        gt_labels = gt_info[:, :, :1]
        gt_bboxes = gt_info[:, :, 1:]
        pad_bbox_flag = (gt_bboxes.sum(-1, keepdim=True) > 0).float()

        flatten_cls_preds = [
            c.permute(0, 2, 3, 1).reshape(num_imgs, -1, self.num_classes)
            for c in cls_scores]
        flatten_pred_bboxes = [
            b.permute(0, 2, 3, 1).reshape(num_imgs, -1, 4) for b in bbox_preds]
        flatten_pred_dists = [
            b.reshape(num_imgs, -1, self.head_module.reg_max * 4)
            for b in bbox_dist_preds]

        flatten_dist_preds = torch.cat(flatten_pred_dists, dim=1)
        flatten_cls_preds = torch.cat(flatten_cls_preds, dim=1)
        flatten_pred_bboxes = torch.cat(flatten_pred_bboxes, dim=1)
        flatten_pred_bboxes = self.bbox_coder.decode(
            self.flatten_priors_train[..., :2], flatten_pred_bboxes,
            self.stride_tensor[..., 0])

        assigned_result = self.assigner(
            (flatten_pred_bboxes.detach()).type(gt_bboxes.dtype),
            flatten_cls_preds.detach().sigmoid(), self.flatten_priors_train,
            gt_labels, gt_bboxes, pad_bbox_flag)

        assigned_bboxes = assigned_result['assigned_bboxes']
        assigned_scores = assigned_result['assigned_scores']
        fg_mask_pre_prior = assigned_result['fg_mask_pre_prior'].bool()
        assigned_scores_sum = assigned_scores.sum().clamp(min=1)

        # ---- classification (with ignore masking) -----------------------
        ignore_mask = self._ignore_prior_mask(
            num_imgs, flatten_cls_preds.device, flatten_cls_preds.dtype)
        # positive supervision wins: only remove negatives inside ignore regions
        neg_ignore = ignore_mask & (~fg_mask_pre_prior)
        keep = (~neg_ignore).to(flatten_cls_preds.dtype)          # (B,N)
        n_ignored = int(neg_ignore.sum().item())
        self.last_ignore_stats = {
            "ignore_priors": int(ignore_mask.sum().item()),
            "ignored_negative_priors": n_ignored,
            "positive_priors": int(fg_mask_pre_prior.sum().item()),
        }

        if batch_text_masks is not None:
            cls_weight = batch_text_masks.view(num_imgs, 1, -1).expand(
                -1, flatten_cls_preds.shape[1], -1).to(flatten_cls_preds)
            loss_cls = self.loss_cls(flatten_cls_preds, assigned_scores)
            _loss_cls = (loss_cls * cls_weight).sum(dim=-1)         # (B,N)
            _loss_cls = _loss_cls * keep                            # mask neg ignores
            loss_cls = _loss_cls.sum()
        else:
            loss_cls = self.loss_cls(flatten_cls_preds, assigned_scores)  # (B,N,C)
            _loss_cls = loss_cls.sum(dim=-1) * keep
            loss_cls = _loss_cls.sum()
        loss_cls = loss_cls / assigned_scores_sum

        # ---- box + DFL (unchanged from base) ----------------------------
        assigned_bboxes /= self.stride_tensor
        flatten_pred_bboxes /= self.stride_tensor
        num_pos = fg_mask_pre_prior.sum()
        if num_pos > 0:
            prior_bbox_mask = fg_mask_pre_prior.unsqueeze(-1).repeat([1, 1, 4])
            pred_bboxes_pos = torch.masked_select(
                flatten_pred_bboxes, prior_bbox_mask).reshape([-1, 4])
            assigned_bboxes_pos = torch.masked_select(
                assigned_bboxes, prior_bbox_mask).reshape([-1, 4])
            bbox_weight = torch.masked_select(
                assigned_scores.sum(-1), fg_mask_pre_prior).unsqueeze(-1)
            loss_bbox = self.loss_bbox(
                pred_bboxes_pos, assigned_bboxes_pos,
                weight=bbox_weight) / assigned_scores_sum
            pred_dist_pos = flatten_dist_preds[fg_mask_pre_prior]
            assigned_ltrb = self.bbox_coder.encode(
                self.flatten_priors_train[..., :2] / self.stride_tensor,
                assigned_bboxes, max_dis=self.head_module.reg_max - 1, eps=0.01)
            assigned_ltrb_pos = torch.masked_select(
                assigned_ltrb, prior_bbox_mask).reshape([-1, 4])
            loss_dfl = self.loss_dfl(
                pred_dist_pos.reshape(-1, self.head_module.reg_max),
                assigned_ltrb_pos.reshape(-1),
                weight=bbox_weight.expand(-1, 4).reshape(-1),
                avg_factor=assigned_scores_sum)
        else:
            loss_bbox = flatten_pred_bboxes.sum() * 0
            loss_dfl = flatten_pred_bboxes.sum() * 0

        world_size = get_dist_info()[1] if self.world_size == -1 else self.world_size
        return dict(loss_cls=loss_cls * num_imgs * world_size,
                    loss_bbox=loss_bbox * num_imgs * world_size,
                    loss_dfl=loss_dfl * num_imgs * world_size)
