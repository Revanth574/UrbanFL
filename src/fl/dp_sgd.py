"""
Record-level DP-SGD for Silo 1 (docs/DP_SGD_SILO1_PLAN.md, approved 2026-12-06). Privacy unit: one labelled tweet of
one client. Every client runs DP-SGD locally, so every update it sends is (eps_c, delta)-DP w.r.t. its own records;
aggregation and released models are post-processing.

Per client c and local step (plan section 2):
  1. Poisson sampling of the client's training records with rate q_c = B / n_c (the client's own generator);
  2. per-sample gradients (Opacus GradSampleModule), each clipped to L2 norm C over all head parameters;
  3. Gaussian noise of std sigma_c * C added to the sum, divided by the expected batch size B (Opacus DPOptimizer);
  4. a plain SGD step;
  5. one step of the client's own opacus RDPAccountant with (sigma_c, q_c).
sigma_c is never chosen by hand: get_noise_multiplier(target eps*, delta, q_c, T_c, accountant="rdp",
epsilon_tolerance=0.01) before training, with T_c the client's total local steps fixed in advance. The reported eps_c
is the realised accountant value; a run whose eps_c exceeds eps* + 0.01, or whose step count differs from T_c, fails.

Non-private uniform-weight baseline (plan section 4): the SAME code path (Poisson batches, sum / B, SGD) with
sigma = 0 and no clipping (a finite bound no gradient reaches, so the noise std is exactly 0, not 0 x inf).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.accountants.utils import get_noise_multiplier
from opacus.optimizers import DPOptimizer

from src.fl.dp import DEFAULT_DELTA

EPSILON_TOLERANCE = 0.01          # Opacus 1.6.0 default of get_noise_multiplier; also the run's failure margin
NO_CLIP = 1e12                    # non-private baseline: "no clipping" with a finite bound (noise std stays 0)


@dataclass(frozen=True)
class DPSGDConfig:
    """target_epsilon None = the non-private uniform-weight baseline (no clipping, no noise, no accountant)."""
    target_epsilon: float | None
    clip: float | None
    delta: float = DEFAULT_DELTA

    def __post_init__(self):
        if (self.target_epsilon is None) != (self.clip is None):
            raise ValueError("a private config needs both target_epsilon and clip; the baseline needs neither")

    @property
    def private(self) -> bool:
        return self.target_epsilon is not None


@dataclass(frozen=True)
class ClientPlan:
    n: int            # training records
    q: float          # Poisson rate B / n
    steps: int        # T_c, total local steps over the whole run
    sigma: float      # noise multiplier (0 for the baseline)


def steps_per_epoch(n: int, batch_size: int) -> int:
    return math.ceil(n / batch_size)


def check_delta(delta: float, sizes: dict[str, int]) -> None:
    """Plan section 1: delta < 1 / n_c for every client (and for the pooled set in centralized)."""
    bad = {c: n for c, n in sizes.items() if delta >= 1.0 / n}
    if bad:
        raise ValueError(f"delta = {delta:g} is not below 1 / n for {bad}; refusing to train")


def calibrate_sigma(target_epsilon: float, delta: float, sample_rate: float, steps: int) -> float:
    return float(get_noise_multiplier(target_epsilon=target_epsilon, target_delta=delta, sample_rate=sample_rate,
                                      steps=steps, accountant="rdp", epsilon_tolerance=EPSILON_TOLERANCE))


def plan_clients(sizes: dict[str, int], batch_size: int, epochs_total: int, cfg: DPSGDConfig) -> dict[str, ClientPlan]:
    """epochs_total = rounds x local epochs (FedAvg) or epochs (local-only, centralized): every client takes
    epochs_total x ceil(n_c / B) local steps, fixed in advance."""
    check_delta(cfg.delta, sizes)
    plans = {}
    for c, n in sizes.items():
        if batch_size >= n:
            raise ValueError(f"client {c}: batch size {batch_size} >= n = {n} (sampling rate would be >= 1)")
        q, T = batch_size / n, epochs_total * steps_per_epoch(n, batch_size)
        plans[c] = ClientPlan(n, q, T, calibrate_sigma(cfg.target_epsilon, cfg.delta, q, T) if cfg.private else 0.0)
    return plans


class ClientRecordAccountant:
    """One opacus RDPAccountant per client (CLAUDE.md rule 3), stepped once per local step, persistent across rounds."""

    def __init__(self, plans: dict[str, ClientPlan], delta: float):
        self.plans, self.delta = plans, delta
        self.acc = {c: RDPAccountant() for c in plans}
        self.taken = {c: 0 for c in plans}

    def step(self, client: str) -> None:
        p = self.plans[client]
        self.acc[client].step(noise_multiplier=p.sigma, sample_rate=p.q)
        self.taken[client] += 1

    def epsilon(self, client: str) -> float:
        return float(self.acc[client].get_epsilon(self.delta))

    def history(self, client: str) -> list:
        return list(self.acc[client].history)


def poisson_batch(n: int, q: float, generator: torch.Generator) -> torch.Tensor:
    """Indices of a Poisson sample: each record independently with probability q (CPU generator)."""
    return (torch.rand(n, generator=generator) < q).nonzero().squeeze(1)


def wrap(model: nn.Module) -> GradSampleModule:
    """Per-sample gradients for `model` (hooks on its submodules; the module itself keeps its own state_dict)."""
    return GradSampleModule(model, loss_reduction="mean")


def _per_sample_norms(params) -> torch.Tensor:
    gs = [p.grad_sample for p in params]
    return torch.stack([g.reshape(len(g), -1).norm(2, dim=-1) for g in gs], dim=1).norm(2, dim=1)


def local_train_dp(gsm: GradSampleModule, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, *, epochs: int,
                   lr: float, batch_size: int, generator: torch.Generator, noise_generator: torch.Generator,
                   plan: ClientPlan, clip: float | None, accountant: ClientRecordAccountant | None,
                   client: str) -> tuple[dict[str, torch.Tensor], dict]:
    """Drop-in for algorithms.local_train with record-level DP-SGD. `gsm` wraps the local model, which must already
    hold the broadcast global weights. Returns (state_dict copy of the NOISED update's result, stats)."""
    params = [p for p in gsm.parameters() if p.requires_grad]
    opt = DPOptimizer(torch.optim.SGD(params, lr=lr), noise_multiplier=plan.sigma,
                      max_grad_norm=NO_CLIP if clip is None else clip, expected_batch_size=batch_size,
                      generator=noise_generator)
    gsm.train()
    n, C = len(y), NO_CLIP if clip is None else clip
    ce_sum, n_seen, n_clipped, steps, sizes = 0.0, 0, 0, 0, []
    for _ in range(epochs):
        for _ in range(steps_per_epoch(n, batch_size)):
            idx = poisson_batch(n, plan.q, generator).to(X.device)
            opt.zero_grad(set_to_none=True)
            if len(idx) == 0:                     # empty Poisson batch: no gradient, the step (and noise) still happens
                for p in params:
                    p.grad_sample = torch.zeros((0, *p.shape), device=p.device, dtype=p.dtype)
            else:
                ce = criterion(gsm(X[idx]), y[idx])
                ce.backward()
                n_clipped += int((_per_sample_norms(params) > C).sum())
                ce_sum += float(ce.detach()) * len(idx)
            opt.step()
            if accountant is not None:
                accountant.step(client)
            n_seen += len(idx)
            sizes.append(len(idx))
            steps += 1
    state = {k: v.detach().clone() for k, v in gsm._module.state_dict().items()}
    return state, {"train_ce": ce_sum / max(n_seen, 1), "prox": 0.0, "steps": steps,
                   "frac_clipped": n_clipped / max(n_seen, 1), "mean_batch": sum(sizes) / len(sizes),
                   "empty_batches": sum(s == 0 for s in sizes)}
