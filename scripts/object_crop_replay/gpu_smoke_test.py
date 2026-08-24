#!/usr/bin/env python3
"""Single-A100 GPU validation (Section 7).

Checks, in order:
  1  torch.cuda.is_available()
  2  at least one visible CUDA device
  3  the visible GPU is an NVIDIA A100
  4  a CUDA tensor op succeeds
  5  a CUDA backward pass succeeds
  6  a tiny model forward on CUDA
  7  one full train step (fwd+loss+backward+optim.step)
  8  optimizer actually updates parameters
  9  major model components are on CUDA (not silently CPU)
 10  loss is finite
 11  gradients are finite
 12  GPU memory use is reasonable
 13  only visible device 0 is used
 14  no distributed process group is initialized

Exits nonzero and prints JSON with "ok": false on any failure.
Writes a JSON report to --out if given.
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def run() -> dict:
    r: dict = {"ok": False, "checks": {}}

    def check(name, cond, detail=None):
        r["checks"][name] = {"pass": bool(cond), "detail": detail}
        if not cond:
            raise AssertionError(f"GPU check failed: {name} ({detail})")

    import torch

    r["torch_version"] = torch.__version__
    r["torch_cuda_build"] = torch.version.cuda
    r["cudnn_version"] = torch.backends.cudnn.version()
    r["CUDA_VISIBLE_DEVICES"] = os.environ.get("CUDA_VISIBLE_DEVICES")

    check("cuda_available", torch.cuda.is_available(), "torch.cuda.is_available()")
    n = torch.cuda.device_count()
    r["device_count"] = n
    check("has_device", n >= 1, f"device_count={n}")
    check("single_visible_device", n == 1,
          f"expected exactly 1 visible device, got {n}")

    name = torch.cuda.get_device_name(0)
    r["gpu_name"] = name
    props = torch.cuda.get_device_properties(0)
    r["gpu_total_mem_gb"] = round(props.total_memory / (1024 ** 3), 2)
    check("is_a100", "A100" in name, f"gpu={name}")

    dev = torch.device("cuda:0")

    # 4. tensor op
    a = torch.randn(512, 512, device=dev)
    b = torch.randn(512, 512, device=dev)
    c = a @ b
    torch.cuda.synchronize()
    check("cuda_tensor_op", c.is_cuda and torch.isfinite(c).all().item(), "matmul")

    # 5. backward
    x = torch.randn(64, 32, device=dev, requires_grad=True)
    y = (x * x).sum()
    y.backward()
    check("cuda_backward", x.grad is not None and torch.isfinite(x.grad).all().item(),
          "autograd backward")

    # 6/7/8/9. tiny model full train step
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, 3, padding=1),
        torch.nn.BatchNorm2d(16),
        torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(16, 10),
    ).to(dev)
    on_cuda = all(p.is_cuda for p in model.parameters())
    check("model_on_cuda", on_cuda, "all params .is_cuda")

    inp = torch.randn(4, 3, 64, 64, device=dev)
    tgt = torch.randint(0, 10, (4,), device=dev)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)

    before = [p.detach().clone() for p in model.parameters()]
    out = model(inp)
    check("forward_on_cuda", out.is_cuda, "forward output on cuda")
    loss = torch.nn.functional.cross_entropy(out, tgt)
    check("finite_loss", torch.isfinite(loss).item(), f"loss={loss.item()}")
    opt.zero_grad()
    loss.backward()
    grads_finite = all((p.grad is None) or torch.isfinite(p.grad).all().item()
                       for p in model.parameters())
    check("finite_grads", grads_finite, "all grads finite")
    opt.step()
    changed = any(not torch.equal(b0, p) for b0, p in zip(before, model.parameters()))
    check("optimizer_updates", changed, "params changed after step")

    # 12. memory reasonable (< total)
    torch.cuda.synchronize()
    alloc = torch.cuda.max_memory_allocated(0)
    r["peak_alloc_mb"] = round(alloc / (1024 ** 2), 1)
    check("memory_reasonable", alloc < props.total_memory, f"alloc={alloc}")

    # 14. no distributed group
    import torch.distributed as dist
    check("no_dist_init", not dist.is_available() or not dist.is_initialized(),
          "no process group initialized")

    r["ok"] = True
    return r


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    try:
        r = run()
    except Exception as e:  # noqa: BLE001 - report and fail loudly
        r = {"ok": False, "error": str(e), "error_type": type(e).__name__}
        # keep partial checks if present
        import traceback
        r["traceback"] = traceback.format_exc()
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(r, f, indent=2)
    print(json.dumps(r, indent=2))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
