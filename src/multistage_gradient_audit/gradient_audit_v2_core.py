"""Gradient Audit v2 -- model-agnostic, NON-INTERVENTIONAL core (Section 10).

This module contains only the pieces that are independent of the YOLO-World model
and are therefore unit-testable on CPU with toy tensors/modules:

  * gradient-pair metrics (dot / cosine / norms / norm-ratio / sign-conflict);
  * magnitude-aware harmful-interference energy E(i->j) and H(i,j);
  * the exact FUNCTIONAL (stateless) AdamW update that reproduces one real
    torch.optim.AdamW step WITHOUT mutating the live optimizer/params (Section 10.6);
  * first-order predicted old-loss change  dot(g_old_ref, delta_theta);
  * a stateless virtual update + independent-probe forward via torch.func
    (Section 10.7), plus a state-hash helper to PROVE non-mutation.

The YOLO-specific integration (P3/P4/P5 feature hooks, source-decomposed head
loss buckets, probe-batch construction) lives in a separate module that consumes
these primitives; keeping this core model-free lets the risky numerics be proven
against a disposable real optimizer/model before touching the training model.

Sign conventions (documented once, used everywhere):
  * cosine/dot < 0 => the two gradients disagree in direction (NOT by itself proof
    of harm; magnitude + causal loss effect are required).
  * E(i->j) = max(0, -dot(g_i,g_j)) / (||g_j||^2 + eps)  >= 0; larger => g_i more
    strongly opposes protected direction g_j (per unit of g_j energy).
  * predicted_delta_L_old = dot(g_old_ref, delta_theta): POSITIVE predicts INCREASED
    old loss (harmful); delta_theta is the actual optimizer step (already negative
    of the update direction), so no extra sign flip is applied.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence


# --------------------------------------------------------------------------- #
# gradient-pair metrics (numpy/torch-agnostic via duck-typing on tensors)     #
# --------------------------------------------------------------------------- #
def _dot(a, b):
    import torch
    return float(torch.dot(a.reshape(-1).double(), b.reshape(-1).double()).item())


def _norm(a):
    import torch
    return float(torch.linalg.vector_norm(a.reshape(-1).double()).item())


def pair_metrics(g_i, g_j, *, eps: float = 1e-12,
                 name_i: str = "i", name_j: str = "j",
                 numerator: str = "i", denominator: str = "j") -> dict:
    """All required per-pair statistics (Section 10.4/10.5).

    g_i, g_j: flat (or flattenable) torch tensors of identical numel, or None.
    Returns a dict; if either gradient is missing/zero-length, returns a
    structured null with the reason and preserves the field names.
    """
    if g_i is None or g_j is None:
        return {"defined": False, "missing_reason":
                f"{'g_'+name_i if g_i is None else ''}"
                f"{' and ' if g_i is None and g_j is None else ''}"
                f"{'g_'+name_j if g_j is None else ''} absent".strip()}
    ni, nj = _norm(g_i), _norm(g_j)
    if ni == 0.0 or nj == 0.0:
        return {"defined": False, "missing_reason": "zero-norm gradient",
                "norm_i": ni, "norm_j": nj}
    d = _dot(g_i, g_j)
    cos = d / (ni * nj)
    num = ni if numerator == "i" else nj
    den = nj if denominator == "j" else ni
    return {
        "defined": True,
        "dot": d,
        "cosine": cos,
        "norm_i": ni,
        "norm_j": nj,
        "norm_ratio": (num / (den + eps)),
        "norm_ratio_numerator": f"norm_{name_i if numerator=='i' else name_j}",
        "norm_ratio_denominator": f"norm_{name_j if denominator=='j' else name_i}",
        "sign_conflict": bool(d < 0.0),
        "harmful_energy_E": max(0.0, -d) / (nj * nj + eps),
        "harmful_energy_H": max(0.0, -d),
    }


def aggregate_energy(values: Sequence[float]) -> dict:
    """mean/std/median/percentiles + conflict frequency for a list of scalars."""
    import numpy as np
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
        "median": float(np.median(v)),
        "p10": float(np.percentile(v, 10)),
        "p25": float(np.percentile(v, 25)),
        "p75": float(np.percentile(v, 75)),
        "p90": float(np.percentile(v, 90)),
        "conflict_frequency": float((v > 0).mean()),
        "denominator": int(v.size),
    }


def bootstrap_ci(values: Sequence[float], *, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict:
    import numpy as np
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if v.size == 0:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        means[b] = v[rng.integers(0, v.size, v.size)].mean()
    return {"n": int(v.size), "mean": float(v.mean()),
            "ci_low": float(np.percentile(means, 100 * alpha / 2)),
            "ci_high": float(np.percentile(means, 100 * (1 - alpha / 2))),
            "n_boot": n_boot, "seed": seed}


# --------------------------------------------------------------------------- #
# functional (stateless) AdamW -- reproduces ONE real torch.optim.AdamW step   #
# --------------------------------------------------------------------------- #
def functional_adamw_delta(param, grad, exp_avg, exp_avg_sq, step_prev: int,
                           *, lr: float, beta1: float, beta2: float,
                           eps: float, weight_decay: float):
    """Return delta_theta = theta_after_one_AdamW_step - theta_before, WITHOUT
    mutating any input tensor. Matches torch.optim.AdamW (_single_tensor_adamw,
    amsgrad=False, maximize=False, decoupled weight decay).

    step_prev: the optimizer step count BEFORE this update (state['step']); the
    update uses t = step_prev + 1 for bias correction.
    """
    import torch
    param = param.detach().double()
    grad = grad.detach().double()
    exp_avg = exp_avg.detach().double()
    exp_avg_sq = exp_avg_sq.detach().double()
    t = int(step_prev) + 1

    # decoupled weight decay: p <- p * (1 - lr*wd)
    p_wd = param * (1.0 - lr * weight_decay)
    # moment updates
    m = exp_avg * beta1 + grad * (1.0 - beta1)
    v = exp_avg_sq * beta2 + (grad * grad) * (1.0 - beta2)
    bias1 = 1.0 - beta1 ** t
    bias2 = 1.0 - beta2 ** t
    step_size = lr / bias1
    denom = (v.sqrt() / math.sqrt(bias2)) + eps
    p_new = p_wd - step_size * (m / denom)
    return (p_new - param)  # double precision delta


def flatten_delta(deltas: Sequence) -> "object":
    import torch
    return torch.cat([d.reshape(-1) for d in deltas]) if deltas else None


def predicted_delta_L_old(g_old_ref, delta_theta) -> float:
    """First-order predicted change in old loss under the real optimizer step.
    POSITIVE => predicted INCREASE in old loss => harmful. (Section 10.6)"""
    return _dot(g_old_ref, delta_theta)


# --------------------------------------------------------------------------- #
# non-mutation state hashing (Section 10.7/10.8)                               #
# --------------------------------------------------------------------------- #
def hash_tensor(t) -> str:
    import hashlib
    import numpy as np
    if t is None:
        return "none"
    arr = t.detach().to("cpu").contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def snapshot_model_optimizer_state(model, optimizer=None, *, include_rng=True) -> dict:
    """Capture hashes of params/buffers/optimizer-state/RNG/flags/hooks so a probe
    can be PROVEN not to have mutated the live state (Section 10.7)."""
    import torch
    snap = {"params": {}, "buffers": {}, "grads": {}, "flags": {}, "hooks": {}}
    for n, p in model.named_parameters():
        snap["params"][n] = hash_tensor(p)
        snap["grads"][n] = hash_tensor(p.grad) if p.grad is not None else "none"
    for n, b in model.named_buffers():
        snap["buffers"][n] = hash_tensor(b)
    snap["flags"]["training"] = bool(model.training)
    # hook counts
    n_fwd = n_bwd = n_pre = 0
    for m in model.modules():
        n_fwd += len(getattr(m, "_forward_hooks", {}) or {})
        n_pre += len(getattr(m, "_forward_pre_hooks", {}) or {})
        n_bwd += len(getattr(m, "_backward_hooks", {}) or {})
    snap["hooks"] = {"forward": n_fwd, "forward_pre": n_pre, "backward": n_bwd}
    if optimizer is not None:
        st = optimizer.state_dict()
        snap["optimizer"] = _hash_optimizer_state(st)
    if include_rng:
        snap["rng"] = {
            "cpu": hash_tensor(torch.get_rng_state()),
        }
        if torch.cuda.is_available():
            try:
                snap["rng"]["cuda"] = hash_tensor(torch.cuda.get_rng_state())
            except Exception:
                snap["rng"]["cuda"] = "unavailable"
    return snap


def _hash_optimizer_state(state_dict) -> dict:
    import hashlib
    import json as _json
    import torch

    def _enc(o):
        if torch.is_tensor(o):
            return hash_tensor(o)
        if isinstance(o, dict):
            return {str(k): _enc(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_enc(v) for v in o]
        return o
    enc = _enc(state_dict)
    blob = _json.dumps(enc, sort_keys=True, default=str).encode()
    return {"digest": hashlib.sha256(blob).hexdigest()}


def diff_snapshots(before: dict, after: dict) -> List[str]:
    """Return a list of mutated fields; empty list == no mutation."""
    diffs: List[str] = []
    for section in ("params", "buffers", "grads"):
        b, a = before.get(section, {}), after.get(section, {})
        for k in set(b) | set(a):
            if b.get(k) != a.get(k):
                diffs.append(f"{section}:{k}")
    if before.get("flags") != after.get("flags"):
        diffs.append("flags")
    if before.get("hooks") != after.get("hooks"):
        diffs.append("hooks")
    if before.get("optimizer") != after.get("optimizer"):
        diffs.append("optimizer")
    if before.get("rng") != after.get("rng"):
        diffs.append("rng")
    return diffs


# --------------------------------------------------------------------------- #
# stateless virtual update + independent-probe forward (Section 10.7)          #
# --------------------------------------------------------------------------- #
def stateless_virtual_old_loss_change(model, loss_fn, probe_inputs,
                                      delta_by_name: Dict[str, "object"]) -> dict:
    """Compute L_old(theta + delta) - L_old(theta) via torch.func.functional_call
    WITHOUT assigning virtual params to the live model (Section 10.7).

    model: nn.Module (live model, left untouched);
    loss_fn(outputs) -> scalar tensor, or loss_fn(model_out) if callable;
    probe_inputs: tuple/list of positional args for functional_call;
    delta_by_name: {param_name: delta_tensor} (same dtype/shape as params).
    """
    import torch
    from torch.func import functional_call

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())

    def _call(pdict):
        out = functional_call(model, (pdict, buffers), tuple(probe_inputs))
        return loss_fn(out)

    with torch.no_grad():
        base = float(_call(params).item())
        virt = {n: (p + delta_by_name[n].to(p.dtype)) if n in delta_by_name else p
                for n, p in params.items()}
        after = float(_call(virt).item())
    return {"L_old_before": base, "L_old_after": after,
            "measured_delta_L_old": after - base}
