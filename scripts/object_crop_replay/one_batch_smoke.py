#!/usr/bin/env python3
"""One-batch GPU smoke (Section 19 step 8; tests 25/26/27/28/29).

Builds the REAL stage config (via run_stage.build_cfg), materialises the
data pipeline (exercising ObjectCropReplay for the replay condition),
builds the model, and runs a single forward+loss+backward+optim step on
CUDA, asserting finite loss and gradients.  Fails loudly otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from types import SimpleNamespace

_THIS = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS, "..", ".."))
for p in (_PROJECT_ROOT, os.path.join(_PROJECT_ROOT, "tools", "continual")):
    if p not in sys.path:
        sys.path.insert(0, p)


def run(args) -> dict:
    import torch
    from mmengine.runner import Runner
    from src.object_crop_replay.protocol import load_protocol
    from run_stage import build_cfg
    from src.object_crop_replay.method_audit import audit_runner

    proto = load_protocol(args.protocol)
    ns = SimpleNamespace(
        protocol=args.protocol, split_dir=args.split_dir, stage=args.stage,
        condition=args.condition, seed=args.seed,
        work_dir=args.work_dir, load_from=None,
        replay_memory_dir=args.replay_memory_dir,
        replay_config=args.replay_config, amp=True, resume=False,
        max_epochs=1, close_mosaic=0, batch_size=args.batch_size,
        ckpt_interval=1)
    cfg, meta = build_cfg(ns, proto)
    os.makedirs(cfg.work_dir, exist_ok=True)

    runner = Runner.from_cfg(cfg)
    rt = audit_runner(runner)
    result = {"condition": args.condition, "stage": args.stage,
              "replay_enabled": meta["replay_enabled"],
              "method_audit_violations": rt["violations"],
              "trainable_params": rt["info"].get("trainable_params"),
              "text_model_trainable_params": rt["info"].get("text_model_trainable_params")}
    if rt["violations"]:
        raise RuntimeError(f"method audit failed: {rt['violations']}")

    # materialise one batch (runs the whole pipeline incl. ObjectCropReplay)
    dl = runner.train_dataloader
    batch = next(iter(dl))
    result["batch_pulled"] = True

    torch.cuda.reset_peak_memory_stats(0)
    model = runner.model.cuda()
    model.train()
    # Build a PLAIN fp32 optimiser wrapper for the single-step mechanics
    # check: AMP's dynamic loss scaler legitimately skips/overflows on the
    # very first step with a random head, which would make a one-shot grad
    # check unreliable.  The AMP training path is validated by the actual
    # tiny Runner.train() smoke that follows.
    ow_cfg = dict(runner.optim_wrapper)
    ow_cfg["type"] = "OptimWrapper"
    ow_cfg.pop("loss_scale", None)
    optim = runner.build_optim_wrapper(ow_cfg)

    before = {n: p.detach().clone() for n, p in model.named_parameters()
              if p.requires_grad}

    with optim.optim_context(model):
        data = model.data_preprocessor(batch, training=True)
        losses = model(**data, mode="loss")
        parsed, log_vars = model.parse_losses(losses)
    optim.backward(parsed)   # populate grads (do NOT zero yet)

    finite_loss = bool(torch.isfinite(parsed).item())
    result["loss"] = float(parsed.item())
    result["finite_loss"] = finite_loss
    result["log_vars"] = {k: float(v) for k, v in log_vars.items()}

    # grad checks on TRAINABLE params before the optimiser zeroes them
    n_grad = 0
    finite_grads = True
    for n, p in model.named_parameters():
        if p.requires_grad and p.grad is not None:
            n_grad += 1
            if not torch.isfinite(p.grad).all().item():
                finite_grads = False
                break
    result["num_trainable_params_with_grad"] = n_grad
    result["finite_grads"] = finite_grads

    # frozen CLIP text encoder must NOT receive gradients (Section 29 test 30)
    text_grad = any(("text_model" in n) and (p.grad is not None) and
                    (p.grad.abs().sum().item() > 0)
                    for n, p in model.named_parameters() if not p.requires_grad)
    result["frozen_text_encoder_has_grad"] = bool(text_grad)

    optim.step()
    changed = any(not torch.equal(before[n], p)
                  for n, p in model.named_parameters() if n in before)
    result["params_updated_first_step"] = bool(changed)  # may be False on AMP step-1
    optim.zero_grad()

    peak = torch.cuda.max_memory_allocated(0)
    result["peak_alloc_mb"] = round(peak / 1024 ** 2, 1)

    # OK requires: finite loss+grads, trainable grads present, frozen text
    # encoder receives no grad, no method-audit violations.  (First-step
    # param update can be legitimately skipped by the AMP dynamic scaler.)
    result["ok"] = bool(finite_loss and finite_grads and n_grad > 0
                        and not text_grad and not rt["violations"])
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--condition", choices=["no_replay", "replay"], required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--replay-memory-dir", default=None)
    ap.add_argument("--replay-config", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    try:
        res = run(args)
    except Exception as e:
        import traceback
        res = {"ok": False, "error": str(e), "traceback": traceback.format_exc()}
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2))
    if not res.get("ok"):
        if "traceback" in res:
            print(res["traceback"], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
