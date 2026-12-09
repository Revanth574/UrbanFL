"""Record-level DP-SGD (docs/DP_SGD_SILO1_PLAN.md section 5): accountant, target calibration, delta guard, clipping,
sampling, no leakage before noise, reproducibility, and the end-to-end run checks."""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from opacus.accountants import RDPAccountant
from opacus.optimizers import DPOptimizer

from src.fl import runner as R
from src.fl.dp_sgd import (ClientPlan, ClientRecordAccountant, DPSGDConfig, calibrate_sigma, check_delta,
                           local_train_dp, plan_clients, poisson_batch, wrap)
from src.fl.models import MLPHead
from src.fl.runner import ClientData, run_fl


def _clients(sizes=(240, 360), dim=16, k=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = []
    for i, n in enumerate(sizes):
        X = torch.randn(n + 40, dim, generator=g)
        y = (X[:, 0] > 0).long() + (X[:, 1] > 1).long()
        out.append(ClientData(f"c{i}", X[:n], y[:n], X[n:n + 20], y[n:n + 20], X[n + 20:], y[n + 20:]))
    return out


def test_client_accountant_equals_opacus_on_the_same_history():
    plan = ClientPlan(n=1000, q=0.064, steps=300, sigma=1.1)
    acc = ClientRecordAccountant({"a": plan}, 1e-5)
    for _ in range(plan.steps):
        acc.step("a")
    ref = RDPAccountant()
    ref.history = [(plan.sigma, plan.q, plan.steps)]
    assert acc.epsilon("a") == pytest.approx(ref.get_epsilon(1e-5), rel=1e-12)
    assert acc.taken["a"] == 300


@pytest.mark.parametrize("target", [1.0, 3.0, 8.0])
def test_calibrated_sigma_meets_the_target_within_tolerance(target):
    q, T = 64 / 1500, 100 * math.ceil(1500 / 64)          # a Silo 1-sized client, FedAvg 100 rounds at E = 1
    sigma = calibrate_sigma(target, 1e-5, q, T)
    acc = RDPAccountant()
    acc.history = [(sigma, q, T)]
    assert target - 0.01 <= acc.get_epsilon(1e-5) <= target


def test_delta_guard():
    check_delta(1e-5, {"a": 1000})
    with pytest.raises(ValueError, match="refusing"):
        check_delta(1e-3, {"a": 1000, "b": 2000})
    with pytest.raises(ValueError, match="refusing"):
        plan_clients({"a": 50}, 8, 1, DPSGDConfig(1.0, 1.0, delta=0.05))
    with pytest.raises(ValueError, match="refusing"):
        run_fl("fedavg", _clients(), 1, 1, 0.1, 16, 1.0, 0, n_classes=3, dp_sgd=DPSGDConfig(1.0, 1.0, delta=0.01))


def test_every_clipped_per_sample_gradient_is_within_C():
    torch.manual_seed(0)
    model = MLPHead(16, 3, hidden=8, dropout=0.0)
    gsm = wrap(model)
    params = [p for p in gsm.parameters()]
    opt = DPOptimizer(torch.optim.SGD(params, lr=0.1), noise_multiplier=0.0, max_grad_norm=0.1, expected_batch_size=1)
    X, y = torch.randn(8, 16) * 5, torch.randint(0, 3, (8,))
    raw = []
    for i in range(8):                                     # batch of one: p.grad is that sample's clipped gradient
        opt.zero_grad(set_to_none=True)
        nn.functional.cross_entropy(gsm(X[i:i + 1]), y[i:i + 1]).backward()
        raw.append(torch.cat([p.grad_sample.reshape(-1) for p in params]).norm().item())
        opt.pre_step()
        assert torch.cat([p.grad.reshape(-1) for p in params]).norm().item() <= 0.1 * (1 + 1e-5)
    assert max(raw) > 0.1                                   # clipping was actually exercised


def test_poisson_batches_average_B():
    g = torch.Generator().manual_seed(1)
    n, B = 1000, 64
    sizes = np.array([len(poisson_batch(n, B / n, g)) for _ in range(4000)])
    se = math.sqrt(n * (B / n) * (1 - B / n) / len(sizes))
    assert abs(sizes.mean() - B) < 4 * se


def test_empty_batches_still_step_and_add_noise():
    torch.manual_seed(0)
    c = _clients((300,))[0]
    model = MLPHead(16, 3, hidden=8)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    gsm = wrap(model)
    plan = ClientPlan(n=300, q=1e-9, steps=5, sigma=2.0)    # essentially every batch is empty
    acc = ClientRecordAccountant({"c0": plan}, 1e-5)
    state, st = local_train_dp(gsm, c.X_train, c.y_train, nn.CrossEntropyLoss(), epochs=1, lr=0.1, batch_size=60,
                               generator=torch.Generator().manual_seed(0),
                               noise_generator=torch.Generator().manual_seed(1), plan=plan, clip=1.0,
                               accountant=acc, client="c0")
    assert st["empty_batches"] == 5 and st["steps"] == 5 and acc.taken["c0"] == 5
    assert any(not torch.equal(before[k], state[k]) for k in state)        # the noise moved the weights


def test_no_update_leaves_a_client_before_noise(monkeypatch):
    """Spy aggregator: the server only ever receives the states returned by local_train_dp (which adds the noise
    inside the optimizer step); the non-private local_train is never called."""
    sent, received = [], []
    real_dp, real_agg = R.local_train_dp, R.fedavg_aggregate

    def spy_dp(*a, **k):
        state, st = real_dp(*a, **k)
        sent.append(state)
        return state, st

    def spy_agg(global_state, states, sizes):
        received.extend(states)
        return real_agg(global_state, states, sizes)

    def forbidden(*a, **k):
        raise AssertionError("non-private local_train called in a DP-SGD run")

    monkeypatch.setattr(R, "local_train_dp", spy_dp)
    monkeypatch.setattr(R, "fedavg_aggregate", spy_agg)
    monkeypatch.setattr(R, "local_train", forbidden)
    run_fl("fedavg", _clients(), 2, 1, 0.1, 16, 1.0, 0, n_classes=3, dp_sgd=DPSGDConfig(3.0, 1.0))
    assert len(sent) == len(received) == 4
    assert all(s is r for s, r in zip(sent, received))

    # and the returned state carries the noise: same batches and clip, sigma > 0 vs sigma = 0
    c = _clients((300,))[0]
    out = []
    for sigma in (0.0, 1.0):
        torch.manual_seed(0)
        model = MLPHead(16, 3, hidden=8, dropout=0.0)
        state, _ = local_train_dp(wrap(model), c.X_train, c.y_train, nn.CrossEntropyLoss(), epochs=1, lr=0.1,
                                  batch_size=30, generator=torch.Generator().manual_seed(0),
                                  noise_generator=torch.Generator().manual_seed(1),
                                  plan=ClientPlan(300, 0.1, 10, sigma), clip=1.0, accountant=None, client="c0")
        out.append(state)
    assert any(not torch.equal(out[0][k], out[1][k]) for k in out[0])


def test_run_meets_the_target_per_client_and_is_reproducible():
    cfg = DPSGDConfig(target_epsilon=3.0, clip=1.0)
    a = run_fl("fedavg", _clients(), 3, 1, 0.1, 16, 1.0, 0, n_classes=3, dp_sgd=cfg)
    b = run_fl("fedavg", _clients(), 3, 1, 0.1, 16, 1.0, 0, n_classes=3, dp_sgd=cfg)
    for name, r in a["dp_sgd"]["clients"].items():
        assert r["steps"] == 3 * math.ceil(r["n"] / 16)
        assert 3.0 - 0.01 <= r["epsilon"] <= 3.0 + 0.01 and r["noise_multiplier"] > 0
    assert a["dp_sgd"]["clients"]["c0"]["noise_multiplier"] != a["dp_sgd"]["clients"]["c1"]["noise_multiplier"]
    assert all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"])
    assert a["dp_sgd"] == b["dp_sgd"]
    assert "frac_clipped" in a["history"][1]["dp_sgd"]


def test_nonprivate_baseline_has_no_noise_no_clip_no_epsilon():
    res = run_fl("fedavg", _clients(), 2, 1, 0.1, 16, 1.0, 0, n_classes=3, dp_sgd=DPSGDConfig(None, None))
    assert res["dp_sgd"]["epsilon_max"] is None and not res["dp_sgd"]["private"]
    assert all(r["noise_multiplier"] == 0.0 and r["epsilon"] is None for r in res["dp_sgd"]["clients"].values())
    assert all(f == 0.0 for f in res["history"][1]["dp_sgd"]["frac_clipped"].values())


def test_config_and_runner_refusals():
    with pytest.raises(ValueError):
        DPSGDConfig(target_epsilon=1.0, clip=None)
    with pytest.raises(ValueError, match="every client"):
        run_fl("fedavg", _clients(), 1, 1, 0.1, 16, 0.5, 0, n_classes=3, dp_sgd=DPSGDConfig(1.0, 1.0))
    with pytest.raises(ValueError, match="batch size"):
        plan_clients({"a": 10}, 16, 1, DPSGDConfig(1.0, 1.0))
