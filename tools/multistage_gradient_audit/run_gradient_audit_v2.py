#!/usr/bin/env python3
"""Phase 6 CLI -- run Gradient Audit v2 probes over ONE checkpoint (Section 10).

Non-interventional. For a checkpoint at stage ``t`` (condition MS-A/MS-C/oracle):
  * build >=N deterministic fixed probe batches (new_gt + pseudo_old + ignore) from
    stage-t train images + the rolling teacher cache/thresholds (training-safe mode);
  * capture true P3/P4/P5 features; age-resolved loss reconstructs the real total;
  * measure feature-scale (dL/dF_Pk) and param-group gradients per source;
  * gradient-pair dot/cosine/norm/ratio/sign-conflict + harmful energy E/H;
  * optimizer-aware functional virtual update from the checkpoint's REAL AdamW state
    (loaded via mmengine build_optim_wrapper) + first-order predicted old-loss change.

Writes probe_batch_manifest.json, gradient_diagnostics.csv, gradient_audit_manifest.json.
Reuses the GPU-validated core (gradient_audit_v2_core) + integration
(gradient_audit_v2_yolo) + v1 probe-batch builder.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "scripts", "object_crop_replay")):
    if p not in sys.path:
        sys.path.insert(0, p)


def _load_real_optimizer(model, checkpoint):
    """Rebuild the training optim_wrapper and load the checkpoint's AdamW state, so
    the virtual update uses the REAL moments/step (Section 10.6). Falls back to a
    fresh zero-state AdamW if the checkpoint has no optimizer state."""
    import torch
    from mmengine.config import Config
    from mmengine.optim import build_optim_wrapper
    from src.multistage_gradient_audit.gradient_audit_v2_yolo import _BASE_CONFIG_REL
    cfg = Config.fromfile(os.path.join(_PROJECT_ROOT, _BASE_CONFIG_REL))
    try:
        ow = build_optim_wrapper(model, cfg.optim_wrapper)
        ck = torch.load(checkpoint, map_location="cpu")
        state = ck.get("optimizer") or (ck.get("message_hub", {}) or {})
        if "optimizer" in ck and ck["optimizer"]:
            ow.optimizer.load_state_dict(ck["optimizer"])
            return ow.optimizer, "real_checkpoint_state"
        return ow.optimizer, "zero_state_no_ckpt_optimizer"
    except Exception as e:
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=2e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05)
        return opt, f"fallback_zero_state ({type(e).__name__})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--condition", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--fixed-eval-dir", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--num-probe-batches", type=int, default=8)
    ap.add_argument("--probe-batch-size", type=int, default=2)
    ap.add_argument("--probe-size", type=int, default=640)
    args = ap.parse_args()

    guard = None
    try:
        from path_guard import assert_safe_write_path as guard  # type: ignore
        guard(args.out_dir)
    except Exception:
        pass

    import torch
    from src.object_crop_replay.protocol import load_protocol
    from src.old_label_repair import gradient_diagnostics as V1
    from src.old_label_repair.teacher import TeacherCache
    from src.multistage_gradient_audit import gradient_audit_v2_core as CORE
    from src.multistage_gradient_audit import gradient_audit_v2_yolo as GY

    proto = load_protocol(args.protocol)
    cum = proto.cumulative_count(args.stage)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    train_ann = os.path.join(os.path.abspath(args.split_dir),
                             f"instances_train_stage{args.stage}.json")

    # deterministic probe image ids = first images (sorted) that have teacher
    # candidates (so pseudo_old sources exist), from the stage-t train set.
    tc = TeacherCache(args.cache_dir)
    cand_ids = sorted(tc.by_image.keys())
    with open(train_ann) as f:
        stage_img_ids = set(int(im["id"]) for im in json.load(f)["images"])
    probe_ids = [i for i in cand_ids if i in stage_img_ids]
    bs = args.probe_batch_size
    n = args.num_probe_batches
    batches_ids = [probe_ids[k*bs:(k+1)*bs] for k in range(n)]
    batches_ids = [b for b in batches_ids if len(b) == bs]
    if not batches_ids:
        print("[grad_v2] no probe batches (insufficient candidates)", file=sys.stderr)
        return 3

    model = GY.build_labelrepair_model(cum, args.checkpoint, _PROJECT_ROOT)
    optimizer, opt_state_src = _load_real_optimizer(model, args.checkpoint)
    m = getattr(model, "module", model)
    # cumulative-through-stage prompt vocab (v1 build_probe_batch defaults to the
    # full 80-class vocab; at stage t we prompt with exactly the cum(t) classes the
    # model uses -- all stage-t probe labels are < cum(t) so nothing is dropped).
    cum_names = [proto.class_order[i] for i in proto.cumulative_indices(args.stage)]

    probe_manifest = {"condition": args.condition, "seed": args.seed, "stage": args.stage,
                      "checkpoint": os.path.abspath(args.checkpoint),
                      "cache_dir": os.path.abspath(args.cache_dir),
                      "thresholds": os.path.abspath(args.thresholds),
                      "num_batches": len(batches_ids), "batch_size": bs,
                      "probe_size": args.probe_size,
                      "batch_image_ids": batches_ids,
                      "optimizer_state_source": opt_state_src}
    if guard:
        guard(os.path.join(out_dir, "probe_batch_manifest.json"))
    json.dump(probe_manifest, open(os.path.join(out_dir, "probe_batch_manifest.json"), "w"), indent=2)

    rows = []
    recon_errs = []
    predicted_changes = []
    PAIRS = [("new_gt", "pseudo_old"), ("new_gt", "pseudo_age1"),
             ("new_gt", "pseudo_age2"), ("background_true", "pseudo_old"),
             ("pseudo_age1", "pseudo_age2")]
    param_groups = V1.build_param_groups(model)

    for bidx, ids in enumerate(batches_ids):
        batch = V1.build_probe_batch(args.protocol, train_ann, ids, args.cache_dir,
                                     args.thresholds, img_prefix="train2017/",
                                     size=args.probe_size)
        # align prompt vocab to the stage-t model (cum(t) classes)
        batch["data_samples"]["texts"] = [list(cum_names) for _ in ids]
        batch = V1.to_cuda(batch)
        ds = batch["data_samples"]
        with V1._ModeGuard(model):
            img_feats, tf, tm, outs = GY.capture_features_and_outputs(model, batch["inputs"], ds)
            cs, bp, bd = outs
            comps = GY.age_resolved_losses(m.bbox_head, cs, bp, bd, tm,
                                           ds["bboxes_labels"], ds["gt_source"],
                                           ds.get("ignore_bboxes_labels"), ds["img_metas"],
                                           proto, args.stage)
            recon = float(sum(v.detach() for v in comps.values()))
            m.bbox_head._ignore_bboxes_labels = ds.get("ignore_bboxes_labels")
            base = m.bbox_head.loss_by_feat(cs, bp, bd, tm, ds["bboxes_labels"], ds["img_metas"])
            base_total = float(sum(v.detach() for v in base.values()))
            recon_errs.append(abs(recon - base_total))

            # combined pseudo_old = age1 + age2 (if present)
            def _bucket(nm):
                return comps.get(nm)
            def _pseudo_old():
                ks = [k for k in comps if k.startswith("pseudo_age")]
                return sum(comps[k] for k in ks) if ks else None
            loss_by_name = {"new_gt": _bucket("new_gt"),
                            "background_true": _bucket("background_true"),
                            "pseudo_old": _pseudo_old(),
                            "pseudo_age1": _bucket("pseudo_age1"),
                            "pseudo_age2": _bucket("pseudo_age2")}

            # feature-scale gradients per source
            fs = {}
            for nm, L in loss_by_name.items():
                if L is None:
                    fs[nm] = [None, None, None]; continue
                fs[nm] = GY.feature_scale_gradients(L, img_feats)
            # param-group gradients per source, ALIGNED over a fixed param list
            # (zeros for unused params) so cross-source vectors are comparable.
            allp = [p for p in m.parameters() if p.requires_grad]

            def _flat_aligned(L):
                gs = torch.autograd.grad(L, allp, retain_graph=True, allow_unused=True)
                return torch.cat([(torch.zeros_like(p).reshape(-1) if g is None
                                   else g.reshape(-1)) for p, g in zip(allp, gs)])
            pg = {}
            for nm, L in loss_by_name.items():
                pg[nm] = None if L is None else _flat_aligned(L)

            # pair metrics at feature scale + whole-param level
            for a, b in PAIRS:
                for scale_i, scale_nm in enumerate(("P3", "P4", "P5")):
                    ga = fs.get(a, [None]*3)[scale_i]
                    gb = fs.get(b, [None]*3)[scale_i]
                    pm = CORE.pair_metrics(ga, gb, name_i=a, name_j=b)
                    rows.append({"batch": bidx, "level": f"feat_{scale_nm}",
                                 "source_a": a, "source_b": b, **pm})
                pm = CORE.pair_metrics(pg.get(a), pg.get(b), name_i=a, name_j=b)
                rows.append({"batch": bidx, "level": "all_params",
                             "source_a": a, "source_b": b, **pm})

            # functional virtual update from REAL optimizer state; predicted old change
            total_loss = sum(comps.values())
            delta = GY.functional_delta_for_model(model, optimizer, total_loss)
            old_loss = _pseudo_old()
            if old_loss is not None:
                g_old = GY.old_reference_gradient(model, old_loss)
                pred = GY.predicted_old_loss_change(g_old, delta)
                predicted_changes.append(pred)

    # write CSV
    csv_path = os.path.join(out_dir, "gradient_diagnostics.csv")
    if guard:
        guard(csv_path)
    fields = ["batch", "level", "source_a", "source_b", "defined", "dot", "cosine",
              "norm_i", "norm_j", "norm_ratio", "sign_conflict", "harmful_energy_E",
              "harmful_energy_H", "missing_reason"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # aggregate harmful energy per (level, pair)
    from collections import defaultdict
    agg = defaultdict(list)
    for r in rows:
        if r.get("defined"):
            agg[(r["level"], r["source_a"], r["source_b"])].append(r["harmful_energy_E"])
    energy_summary = {f"{k[0]}|{k[1]}->{k[2]}": CORE.aggregate_energy(v) for k, v in agg.items()}

    manifest = {
        "condition": args.condition, "seed": args.seed, "stage": args.stage,
        "checkpoint": os.path.abspath(args.checkpoint),
        "num_probe_batches": len(batches_ids),
        "optimizer_state_source": opt_state_src,
        "reconstruction_abs_err_mean": float(sum(recon_errs)/len(recon_errs)) if recon_errs else None,
        "reconstruction_abs_err_max": float(max(recon_errs)) if recon_errs else None,
        "reconstruction_ok": bool(recon_errs and max(recon_errs) < 1e-3),
        "predicted_delta_L_old_mean": float(sum(predicted_changes)/len(predicted_changes)) if predicted_changes else None,
        "predicted_delta_L_old_values": predicted_changes,
        "harmful_energy_summary": energy_summary,
        "param_groups": param_groups["counts"],
        "sign_convention": "predicted_delta_L_old>0 => increased old loss => harmful; "
                           "harmful_energy_E=max(0,-dot)/(||g_j||^2+eps)",
        "non_interventional": True,
    }
    mpath = os.path.join(out_dir, "gradient_audit_manifest.json")
    if guard:
        guard(mpath)
    json.dump(manifest, open(mpath, "w"), indent=2)
    print(f"[grad_v2] {args.condition} seed{args.seed} stage{args.stage}: "
          f"batches={len(batches_ids)} recon_ok={manifest['reconstruction_ok']} "
          f"opt_state={opt_state_src} pred_dL_old_mean={manifest['predicted_delta_L_old_mean']}")
    print(f"[grad_v2] -> {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
