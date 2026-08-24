"""CPU tests for the model-agnostic Gradient Audit v2 core (Section 10.4-10.8).

Validates the risky numerics against a REAL torch.optim.AdamW step and a toy model,
without any GPU or YOLO model. Corresponds to prompt tests 48, 49, 50, 51, 52.
"""
import torch

from src.multistage_gradient_audit.gradient_audit_v2_core import (
    pair_metrics, aggregate_energy, functional_adamw_delta, predicted_delta_L_old,
    stateless_virtual_old_loss_change, snapshot_model_optimizer_state,
    diff_snapshots,
)


# ---- test 48: harmful-energy formula + sign convention --------------------
def test_pair_metrics_and_energy_sign_convention():
    a = torch.tensor([1.0, 0.0, 0.0])
    b = torch.tensor([-1.0, 0.0, 0.0])   # exactly opposed
    m = pair_metrics(a, b)
    assert m["defined"]
    assert m["sign_conflict"] is True
    assert abs(m["cosine"] + 1.0) < 1e-9
    assert m["dot"] < 0
    # E = max(0,-dot)/(||b||^2+eps) = 1/1 = 1
    assert abs(m["harmful_energy_E"] - 1.0) < 1e-6
    assert abs(m["harmful_energy_H"] - 1.0) < 1e-6
    # aligned gradients => no harmful energy, no conflict
    m2 = pair_metrics(a, torch.tensor([2.0, 0.0, 0.0]))
    assert m2["sign_conflict"] is False
    assert m2["harmful_energy_E"] == 0.0
    # missing / zero-norm => structured null
    assert pair_metrics(a, None)["defined"] is False
    assert pair_metrics(a, torch.zeros(3))["defined"] is False
    agg = aggregate_energy([0.0, 1.0, 2.0, 3.0])
    assert agg["n"] == 4 and agg["conflict_frequency"] == 0.75


# ---- test 49: functional AdamW == one real AdamW step ---------------------
def _run_adamw_match(dtype, atol, rtol):
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 3).to(dtype)
    lr, b1, b2, eps, wd = 2e-4, 0.9, 0.999, 1e-8, 0.05
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(b1, b2),
                            eps=eps, weight_decay=wd)
    x = torch.randn(8, 4).to(dtype)

    # step 1 to populate optimizer moments
    opt.zero_grad(); model(x).pow(2).sum().backward(); opt.step()

    # compute grads for step 2 and capture PRE-step-2 state
    opt.zero_grad(); model(x).pow(2).sum().backward()
    pre, funcs = {}, {}
    for n, p in model.named_parameters():
        st = opt.state[p]
        pre[n] = p.detach().clone()
        funcs[n] = functional_adamw_delta(
            p.detach(), p.grad.detach(), st["exp_avg"].clone(),
            st["exp_avg_sq"].clone(), int(st["step"]),
            lr=lr, beta1=b1, beta2=b2, eps=eps, weight_decay=wd)

    opt.step()   # real step 2
    for n, p in model.named_parameters():
        real_delta = (p.detach() - pre[n]).double()
        assert torch.allclose(funcs[n], real_delta, atol=atol, rtol=rtol), (
            n, float((funcs[n] - real_delta).abs().max()))


def test_functional_adamw_matches_real_step_double():
    # double-precision toy optimizer -> functional formula matches to ~1e-12
    _run_adamw_match(torch.float64, atol=1e-11, rtol=1e-9)


def test_functional_adamw_matches_real_step_float32():
    # production dtype: agreement to float32 round-off (predeclared tolerance)
    _run_adamw_match(torch.float32, atol=1e-7, rtol=1e-4)


# ---- test 50: predicted old-loss change sign convention -------------------
def test_predicted_delta_sign():
    g_old = torch.tensor([1.0, 1.0, 0.0])
    # optimizer step that moves along +g_old increases dot => predicts higher loss
    delta_up = torch.tensor([0.5, 0.5, 0.0])
    assert predicted_delta_L_old(g_old, delta_up) > 0
    delta_down = torch.tensor([-0.5, -0.5, 0.0])
    assert predicted_delta_L_old(g_old, delta_down) < 0


# ---- test 51: stateless virtual forward uses an independent probe ----------
def test_stateless_virtual_old_loss_change_and_independent_probe():
    torch.manual_seed(1)
    model = torch.nn.Linear(4, 2)
    probe_x = torch.randn(5, 4)          # independent held-out old probe batch
    target = torch.randn(5, 2)

    def loss_fn(out):
        return ((out - target) ** 2).mean()

    delta = {n: torch.randn_like(p) * 1e-3 for n, p in model.named_parameters()}
    res = stateless_virtual_old_loss_change(model, loss_fn, (probe_x,), delta)

    # manual check: loss(params+delta) - loss(params)
    with torch.no_grad():
        base = loss_fn(model(probe_x)).item()
        sd = {n: p.clone() for n, p in model.named_parameters()}
        for n, p in model.named_parameters():
            p.add_(delta[n])
        after = loss_fn(model(probe_x)).item()
        for n, p in model.named_parameters():
            p.copy_(sd[n])   # restore for the assertion below
    assert abs(res["measured_delta_L_old"] - (after - base)) < 1e-6


# ---- test 52: probes do not mutate live params/buffers/grads/rng/flags -----
def test_non_mutation_after_probe():
    torch.manual_seed(2)
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    probe_x = torch.randn(5, 4)
    target = torch.randn(5, 2)

    def loss_fn(out):
        return ((out - target) ** 2).mean()

    before = snapshot_model_optimizer_state(model, opt)

    # (a) gradient probe via autograd.grad must NOT populate .grad
    out = model(probe_x)
    loss = loss_fn(out)
    grads = torch.autograd.grad(loss, list(model.parameters()), retain_graph=False)
    assert all(p.grad is None for p in model.parameters())

    # (b) stateless virtual update must not touch the live model
    delta = {n: g * -1e-3 for (n, _), g in zip(model.named_parameters(), grads)}
    stateless_virtual_old_loss_change(model, loss_fn, (probe_x,), delta)

    after = snapshot_model_optimizer_state(model, opt)
    assert diff_snapshots(before, after) == []
