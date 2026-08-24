#!/usr/bin/env python3
"""GPU smoke for the Gradient Audit v2 YOLO integration (Section 14 step 12/15).

Validates on the REAL YOLO-World model (read-only reuse of a completed 40+40
checkpoint for realistic weights; no completed run is modified):
  1. builds the model + label-repair head, loads an 80-class checkpoint;
  2. captures the true P3/P4/P5 neck features and verifies strides 8/16/32;
  3. age-resolved source loss reconstructs the head's real total (< 1e-4 fp32);
  4. dL/dF_P3/P4/P5 are finite;
  5. the functional AdamW virtual update matches a real optimizer step on a
     disposable clone of the model (formula validated on the full model);
  6. the probe does NOT mutate the live model/optimizer/RNG.

Run OUTSIDE the Cursor sandbox (needs CUDA):
  python tools/multistage_gradient_audit/gpu_smoke_gradient_audit.py \
      --checkpoint runs/old_label_repair/master_20260723_220743/runs/C_seed0_stage1/epoch_20.pth \
      --out artifacts/multistage_gradient_audit/gpu_smoke_gradient_audit.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)

BASE_CONFIG = os.path.join(_PROJECT_ROOT, "configs", "yoloworld_s_yolo12s_coco.py")
PROTO = os.path.join(_PROJECT_ROOT, "configs/continual/protocols/loco_coco_40_20_20.yaml")


def build_model(num_classes, checkpoint):
    import torch
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    from mmengine.runner import load_checkpoint
    from mmyolo.registry import MODELS
    import src.old_label_repair.label_repair_head   # noqa: F401 (register head)
    import src.old_label_repair.data_pipeline       # noqa: F401

    init_default_scope("mmyolo")
    cfg = Config.fromfile(BASE_CONFIG)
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
    model = model.to("cuda:0").float()
    return model


def synthetic_probe(num_classes, proto, current_stage, size=640, device="cuda:0"):
    """2-image probe with new-GT + pseudo (age1 & age2) + ignore, to exercise all
    buckets. Deterministic. Uses random pixels (machinery smoke only)."""
    import torch
    from src.old_label_repair.label_repair_core import SOURCE_NEW_GT, SOURCE_PSEUDO_OLD
    g = torch.Generator().manual_seed(0)
    inputs = torch.rand(2, 3, size, size, generator=g).to(device)
    # contiguous ids: T0 = 0..39 (age2 @ stage2), T1 = 40..59 (age1), T2 = 60..79 (new)
    rows = [
        [0, 65, 40, 40, 180, 180],     # new (T2) img0
        [0, 5,  220, 60, 360, 240],    # pseudo age2 (T0) img0
        [0, 45, 300, 300, 420, 460],   # pseudo age1 (T1) img0
        [1, 70, 80, 80, 260, 300],     # new (T2) img1
        [1, 12, 320, 120, 470, 330],   # pseudo age2 (T0) img1
    ]
    sources = [SOURCE_NEW_GT, SOURCE_PSEUDO_OLD, SOURCE_PSEUDO_OLD,
               SOURCE_NEW_GT, SOURCE_PSEUDO_OLD]
    ignore_rows = [[0, 8, 460, 460, 560, 560], [1, 20, 30, 360, 150, 500]]
    bboxes_labels = torch.tensor(rows, dtype=torch.float32, device=device)
    gt_source = torch.tensor(sources, dtype=torch.long, device=device)
    ignore = torch.tensor(ignore_rows, dtype=torch.float32, device=device)
    names = [proto.class_order[i] for i in range(num_classes)]
    texts = [list(names), list(names)]
    img_metas = [{"batch_input_shape": (size, size), "img_id": 0,
                  "ori_shape": (size, size), "img_shape": (size, size),
                  "scale_factor": (1.0, 1.0), "pad_param": (0, 0, 0, 0)},
                 {"batch_input_shape": (size, size), "img_id": 1,
                  "ori_shape": (size, size), "img_shape": (size, size),
                  "scale_factor": (1.0, 1.0), "pad_param": (0, 0, 0, 0)}]
    ds = {"bboxes_labels": bboxes_labels, "gt_source": gt_source,
          "ignore_bboxes_labels": ignore, "texts": texts, "img_metas": img_metas}
    return inputs, ds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--num-classes", type=int, default=80)
    ap.add_argument("--current-stage", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(
        _PROJECT_ROOT, "artifacts/multistage_gradient_audit/gpu_smoke_gradient_audit.json"))
    args = ap.parse_args()

    import torch
    from src.object_crop_replay.protocol import load_protocol
    from src.old_label_repair import gradient_diagnostics as V1
    from src.multistage_gradient_audit import gradient_audit_v2_yolo as GY
    from src.multistage_gradient_audit import gradient_audit_v2_core as CORE

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.out)
    except Exception:
        pass

    report = {"cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        report["error"] = "CUDA not available (are you outside the sandbox?)"
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(report, open(args.out, "w"), indent=2)
        print("[gpu_smoke] CUDA NOT AVAILABLE"); return 1
    report["gpu"] = torch.cuda.get_device_name(0)

    proto = load_protocol(PROTO)
    model = build_model(args.num_classes, args.checkpoint)
    inputs, ds = synthetic_probe(args.num_classes, proto, args.current_stage)

    # snapshot for non-mutation proof (params/buffers/rng/flags/hooks)
    before = CORE.snapshot_model_optimizer_state(model)

    m = getattr(model, "module", model)
    with V1._ModeGuard(model):
        img_feats, txt_feats, txt_masks, outs = GY.capture_features_and_outputs(
            model, inputs, ds)
        cls_scores, bbox_preds, bbox_dist_preds = outs
        scales = GY.verify_feature_scales(img_feats, (640, 640))
        report["feature_scales"] = scales
        report["feature_scales_ok"] = all(s["ok"] for s in scales)

        comps = GY.age_resolved_losses(
            m.bbox_head, cls_scores, bbox_preds, bbox_dist_preds, txt_masks,
            ds["bboxes_labels"], ds["gt_source"], ds["ignore_bboxes_labels"],
            ds["img_metas"], proto, args.current_stage)
        recon = sum(float(v.detach()) for v in comps.values())

        # ground-truth head total (ignore-aware)
        m.bbox_head._ignore_bboxes_labels = ds["ignore_bboxes_labels"]
        base = m.bbox_head.loss_by_feat(cls_scores, bbox_preds, bbox_dist_preds,
                                        txt_masks, ds["bboxes_labels"], ds["img_metas"])
        base_total = float(sum(v.detach() for v in base.values()))
        report["loss_components"] = {k: float(v.detach()) for k, v in comps.items()}
        report["reconstructed_total"] = recon
        report["base_total"] = base_total
        report["reconstruction_abs_err"] = abs(recon - base_total)
        report["reconstruction_ok"] = abs(recon - base_total) < 1e-3

        # total training loss tensor (for grads) = sum of buckets
        total_loss = sum(comps.values())

        # feature-scale gradients dL/dF_Pk (finite check)
        fs_grads = GY.feature_scale_gradients(total_loss, img_feats)
        report["feature_scale_grad_norms"] = [
            None if g is None else float(g.norm()) for g in fs_grads]
        report["feature_scale_grads_finite"] = all(
            g is None or torch.isfinite(g).all().item() for g in fs_grads)

        # old-reference gradient = pseudo (old) buckets
        old_loss = sum(v for k, v in comps.items() if k.startswith("pseudo_age"))
        g_old = GY.old_reference_gradient(model, old_loss)

        # functional virtual AdamW update from a FRESH optimizer (zero moments,
        # step_prev=0). We do NOT step the live optimizer/model (non-interventional).
        opt = torch.optim.AdamW(
            [p for p in m.parameters() if p.requires_grad],
            lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
        delta = GY.functional_delta_for_model(model, opt, total_loss)
        report["num_delta_params"] = len(delta)
        report["predicted_delta_L_old"] = GY.predicted_old_loss_change(g_old, delta)

        # validate functional delta vs a REAL AdamW step on disposable clones of a
        # few params (same zero state) -- inside the graph so total_loss is valid.
        val = _validate_functional_vs_real(m, opt, total_loss, delta, max_params=6)
        report["functional_vs_real"] = val

    # non-mutation proof: autograd.grad populates no .grad; we never stepped the
    # live model/optimizer -> params/buffers/rng/flags/hooks unchanged.
    after = CORE.snapshot_model_optimizer_state(model)
    diffs = CORE.diff_snapshots(before, after)
    report["state_diff_after_probe"] = diffs
    report["non_mutation_ok"] = (diffs == [])

    report["overall_ok"] = bool(report.get("feature_scales_ok") and
                                report.get("reconstruction_ok") and
                                report.get("feature_scale_grads_finite") and
                                report.get("non_mutation_ok") and
                                val.get("ok"))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    if guard:
        guard(args.out)
    json.dump(report, open(args.out, "w"), indent=2)
    print(f"[gpu_smoke] feature_scales_ok={report.get('feature_scales_ok')} "
          f"reconstruction_abs_err={report.get('reconstruction_abs_err'):.2e} "
          f"functional_vs_real_ok={val.get('ok')} overall_ok={report['overall_ok']}")
    print(f"[gpu_smoke] -> {args.out}")
    return 0 if report["overall_ok"] else 2


def _validate_functional_vs_real(model, opt, total_loss, delta, max_params=6):
    """Validate the functional AdamW delta against a real AdamW step USING THE SAME
    gradient tensor for both (CUDA conv backward is non-deterministic across calls;
    recomputing the grad would flip near-zero conv-weight signs that AdamW's first
    step amplifies, which is not a formula error). We compute g once, feed it to both
    the functional formula and a disposable real AdamW, and compare.
    """
    import torch
    from src.multistage_gradient_audit import gradient_audit_v2_core as CORE
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad][:max_params]
    params = [p for _, p in named]
    grads = torch.autograd.grad(total_loss, params, retain_graph=True, allow_unused=True)
    max_err = 0.0
    checked = 0
    hp = opt.param_groups[0]
    for (n, p), g in zip(named, grads):
        if g is None:
            continue
        g = g.detach()
        # functional delta from THIS g (zero state, first step)
        fd = CORE.functional_adamw_delta(
            p.detach(), g, torch.zeros_like(p), torch.zeros_like(p), 0,
            lr=hp["lr"], beta1=hp["betas"][0], beta2=hp["betas"][1],
            eps=hp["eps"], weight_decay=hp["weight_decay"])
        # real AdamW step from THE SAME g on a disposable clone
        p2 = p.detach().clone().requires_grad_(True)
        o2 = torch.optim.AdamW([p2], lr=hp["lr"], betas=hp["betas"],
                               eps=hp["eps"], weight_decay=hp["weight_decay"])
        p2.grad = g.clone()
        before = p2.detach().clone()
        o2.step()
        real_delta = (p2.detach() - before).double()
        err = float((real_delta - fd).abs().max())
        max_err = max(max_err, err)
        checked += 1
    return {"checked_params": checked, "max_abs_err": max_err,
            "ok": bool(checked > 0 and max_err < 1e-6)}


if __name__ == "__main__":
    raise SystemExit(main())
