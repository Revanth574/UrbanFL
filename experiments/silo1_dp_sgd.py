"""
Silo 1 record-level DP-SGD (docs/DP_SGD_SILO1_PLAN.md, approved 2026-12-06; mechanism in src/fl/dp_sgd.py).

PRIVACY UNIT = ONE LABELLED TWEET of one client. sigma_c is set per client by the RDP accountant from the target eps*;
the reported eps is the realised accountant value per client (headline: the maximum over clients).

Pre-registered grid (plan section 4):
  methods   dp_fedavg (10 clients, E = 1, 100 rounds), dp_local_only (each client alone, 100 epochs),
            dp_centralized (pooled, 100 epochs; a reference, not deployable)
  targets   eps* in {1, 3, 8} at delta = 1e-5;  clip C in {0.1, 1.0};  split seeds 0-4
  baselines np_uniform_<method>: the same code path (Poisson batches, sum / B, SGD, uniform class weights, final-round
            model) without clipping or noise -- the direct comparison for every DP run
  recipes   B = 64 and the NON-PRIVATE lr of each method (FedAvg E=1 sweep; local-only and centralized SGD sweeps),
            reused unchanged: that tuning is OUTSIDE the guarantee and stated with every result.
Primary = the final-round model; the validation-selected checkpoint is secondary and outside eps.

Writes results/silo1_dp_sgd/<config>_seed<k>/{metrics.json, predictions_final.json, predictions_selected.json};
probabilities go to the C:/data store (src/fl/probs.py). --smoke writes nothing in the repo (temporary directory).

    python -m experiments.silo1_dp_sgd --smoke                     # tiny: few records per client, 2 rounds
    python -m experiments.silo1_dp_sgd [--configs ...] [--seeds ...] [--workers N] [--threads 4]
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from experiments.silo1_baselines import CONFIG as BASELINE_CONFIG
from experiments.silo1_baselines import SWEEP_DIR as BASELINE_SWEEP_DIR
from experiments.silo1_baselines import compute_metrics
from experiments.silo1_embed_cache import silo1_environment
from experiments.silo1_fl import COMMON as FL_COMMON
from experiments.silo1_fl import SWEEP_DIR as FL_SWEEP_DIR
from experiments.silo1_fl import build_clients
from src.fl.dp import DEFAULT_DELTA
from src.fl.dp_sgd import DPSGDConfig
from src.fl.models import MLPHead
from src.fl.partition import LABELS, load_partition
from src.fl.probs import predict_with_probs, save_probabilities, store_records
from src.fl.runner import ClientData, run_fl
from src.fl.utils import RESULTS_DIR, add_threads_arg, apply_threads, require_clean_tree, write_metrics

EXPERIMENT_DIR = RESULTS_DIR / "silo1_dp_sgd"
SEEDS = [0, 1, 2, 3, 4]
N_CLASSES = len(LABELS)
EPS_GRID, C_GRID = (1.0, 3.0, 8.0), (0.1, 1.0)
METHODS = ("fedavg", "local_only", "centralized")
BATCH = FL_COMMON["batch_size"]                      # 64, as the non-private runs
assert BATCH == BASELINE_CONFIG["batch_size"]
ROUNDS = {"fedavg": 100, "local_only": BASELINE_CONFIG["epochs"], "centralized": BASELINE_CONFIG["epochs"]}
OUTSIDE = ("the learning rate (and rounds / epochs) were tuned on non-private runs over the same private data; the "
           "validation-selected checkpoint reads private validation losses; client sizes are treated as public")


def config_name(method: str, eps: float | None, clip: float | None) -> str:
    return f"np_uniform_{method}" if eps is None else f"dp_{method}_eps{eps:g}_C{clip:g}"


CONFIGS = {config_name(m, e, c): {"method": m, "target_epsilon": e, "clip": c}
           for m in METHODS for e in EPS_GRID for c in C_GRID}
CONFIGS.update({config_name(m, None, None): {"method": m, "target_epsilon": None, "clip": None} for m in METHODS})


def method_lr(method: str) -> float:
    if method == "fedavg":
        return json.loads((FL_SWEEP_DIR / "choice.json").read_text(encoding="utf-8"))["E1"]["lr"]
    return json.loads((BASELINE_SWEEP_DIR / "choice.json").read_text(encoding="utf-8"))[method]["lr"]


def _limit(c: ClientData, k: int | None) -> ClientData:
    if k is None:
        return c
    return ClientData(c.name, c.X_train[:k], c.y_train[:k], c.X_val[:k // 4], c.y_val[:k // 4], c.X_test[:k // 4],
                      c.y_test[:k // 4])


def _pool(clients: list[ClientData]) -> ClientData:
    cat = lambda f: torch.cat([getattr(c, f) for c in clients])          # noqa: E731
    return ClientData("pooled", cat("X_train"), cat("y_train"), cat("X_val"), cat("y_val"), cat("X_test"),
                      cat("y_test"))


def _predict(state: dict, clients: list[ClientData], in_dim: int, device) -> tuple[dict, dict]:
    model = MLPHead(in_dim, N_CLASSES, **FL_COMMON["head"]).to(device)
    model.load_state_dict(state)
    preds, probs = {}, {}
    for c in clients:
        pred, probs[c.name] = predict_with_probs(model, c.X_test)
        preds[c.name] = {"y_true": c.y_test.cpu().numpy().tolist(), "y_pred": pred.tolist()}
    return preds, probs


def train(cfg: dict, clients: list[ClientData], seed: int, device, rounds: int, batch: int) -> dict:
    """{final/selected predictions and probabilities, dp record per client, steps, timing}."""
    method, lr = cfg["method"], method_lr(cfg["method"])
    dps = DPSGDConfig(cfg["target_epsilon"], cfg["clip"], DEFAULT_DELTA)
    kw = dict(n_classes=N_CLASSES, head=FL_COMMON["head"], device=device, dp_sgd=dps)    # uniform class weights
    in_dim = clients[0].X_train.shape[1]
    t0 = time.perf_counter()
    if method == "fedavg":
        res = run_fl("fedavg", clients, rounds, 1, lr, batch, 1.0, seed, **kw)
        runs = {"all": res}
        final, final_p = _predict(res["final_state"], clients, in_dim, device)
        sel, sel_p = _predict(res["best_state"], clients, in_dim, device)
        dp_clients = res["dp_sgd"]["clients"]
    elif method == "local_only":
        runs, final, final_p, sel, sel_p, dp_clients = {}, {}, {}, {}, {}, {}
        for c in clients:                                # each client alone (single-client run_fl == its own SGD)
            res = run_fl("fedavg", [c], rounds, 1, lr, batch, 1.0, seed, **kw)
            runs[c.name] = res
            f, fp = _predict(res["final_state"], [c], in_dim, device)
            s, sp = _predict(res["best_state"], [c], in_dim, device)
            final.update(f), final_p.update(fp), sel.update(s), sel_p.update(sp)
            dp_clients.update(res["dp_sgd"]["clients"])
    else:
        res = run_fl("fedavg", [_pool(clients)], rounds, 1, lr, batch, 1.0, seed, **kw)
        runs = {"pooled": res}
        final, final_p = _predict(res["final_state"], clients, in_dim, device)     # per-client test sets
        sel, sel_p = _predict(res["best_state"], clients, in_dim, device)
        dp_clients = res["dp_sgd"]["clients"]
    runtime = time.perf_counter() - t0
    eps = [v["epsilon"] for v in dp_clients.values() if v["epsilon"] is not None]
    clipped = [f for r in runs.values() for h in r["history"][1:] for f in h["dp_sgd"]["frac_clipped"].values()]
    batches = [b for r in runs.values() for h in r["history"][1:] for b in h["dp_sgd"]["mean_batch"].values()]
    return {"final": final, "final_probs": final_p, "selected": sel, "selected_probs": sel_p, "lr": lr,
            "dp_clients": dp_clients, "epsilon_max": max(eps) if eps else None,
            "total_steps": int(sum(v["steps"] for v in dp_clients.values())),
            "mean_frac_clipped": float(np.mean(clipped)) if clipped else None,
            "mean_batch": float(np.mean(batches)) if batches else None,
            "best_round": {k: r["best_round"] for k, r in runs.items()}, "runtime_s": runtime}


def run_one(name: str, seed: int, device: str, git: dict, out_root: Path, smoke: int | None = None) -> dict:
    cfg = CONFIGS[name]
    part = load_partition(seed)
    clients, _ = build_clients(part, device)
    clients = [_limit(c, smoke) for c in clients]
    rounds = ROUNDS[cfg["method"]] if smoke is None else 2
    r = train(cfg, clients, seed, device, rounds, BATCH)
    run_dir = out_root / f"{name}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions_final.json").write_text(json.dumps(r["final"]), encoding="utf-8")
    (run_dir / "predictions_selected.json").write_text(json.dumps(r["selected"]), encoding="utf-8")
    root = None if smoke is None else out_root                 # smoke: probabilities stay in the temporary dir
    store = store_records(f=save_probabilities(run_dir / "probabilities_final.npz", r["final_probs"], root=root),
                          s=save_probabilities(run_dir / "probabilities_selected.npz", r["selected_probs"], root=root))
    sel = compute_metrics(r["selected"])
    metrics = {
        **compute_metrics(r["final"]),                       # PRIMARY: final-round model (DP post-processing)
        "selected_checkpoint": {"note": "selected on private validation losses: NOT covered by the reported eps",
                                "best_round": r["best_round"], "pooled_test_macro_f1": sel["pooled_test_macro_f1"],
                                "d4_client_mean": sel["d4"]["client_mean_macro_f1"]},
        "dp_sgd": {"privacy_unit": "one labelled tweet (record) of one client", "private": cfg["target_epsilon"]
                   is not None, "target_epsilon": cfg["target_epsilon"], "clip": cfg["clip"], "delta": DEFAULT_DELTA,
                   "epsilon_max_over_clients": r["epsilon_max"], "per_client": r["dp_clients"],
                   "total_local_steps": r["total_steps"], "mean_frac_clipped": r["mean_frac_clipped"],
                   "mean_realised_batch": r["mean_batch"], "expected_batch": BATCH,
                   "accountant": "opacus.accountants.RDPAccountant per client, one step per local step; sigma_c "
                                 "from get_noise_multiplier(accountant='rdp', epsilon_tolerance=0.01)",
                   "outside_the_guarantee": OUTSIDE},
        "training_git": git, **store,
    }
    write_metrics(run_dir / "metrics.json", metrics, seed=seed,
                  config={"method": cfg["method"], "name": name, "rounds_or_epochs": rounds, "local_epochs": 1,
                          "lr": r["lr"], "lr_source": "non-private SGD sweep of the same method (outside eps)",
                          "batch_size_expected": BATCH, "sampling": "Poisson, rate B / n_c (client's own generator)",
                          "class_weights": "uniform (inside the guarantee)", "head": FL_COMMON["head"],
                          "optimizer": "SGD (no momentum, no weight decay), Opacus DPOptimizer",
                          "aggregation": "client-size-weighted FedAvg of noised client results (sizes public)"
                          if cfg["method"] == "fedavg" else None,
                          "smoke_records_per_client": smoke, "labels": list(LABELS),
                          "split_file": f"data/splits/silo1_seed{seed}.json", "environment": silo1_environment(device)},
                  split_sizes=part.split_sizes(), runtime_s=r["runtime_s"])
    return {"name": name, "seed": seed, "pooled": metrics["pooled_test_macro_f1"], "eps": r["epsilon_max"],
            "steps": r["total_steps"], "runtime_s": r["runtime_s"], "frac_clipped": r["mean_frac_clipped"],
            "mean_batch": r["mean_batch"]}


def grid_steps(seed: int) -> dict[str, int]:
    """Total local steps of each method on split seed `seed` at the full recipe (for the runtime estimate)."""
    part = load_partition(seed)
    n = {c: len(part.clients[c]["train"]) for c in part.clients}
    per_client = sum(math.ceil(v / BATCH) for v in n.values())
    return {"fedavg": ROUNDS["fedavg"] * per_client, "local_only": ROUNDS["local_only"] * per_client,
            "centralized": ROUNDS["centralized"] * math.ceil(sum(n.values()) / BATCH)}


def _job(job: dict) -> dict:
    apply_threads(job["threads"])
    return run_one(job["name"], job["seed"], job["device"], job["git"], Path(job["out_root"]), job["smoke"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Silo 1 record-level DP-SGD grid (docs/DP_SGD_SILO1_PLAN.md).")
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--smoke", type=int, nargs="?", const=400, default=None,
                    help="code check: N training records per client (default 400), 2 rounds, temporary output")
    ap.add_argument("--allow-dirty", action="store_true")
    add_threads_arg(ap)
    args = ap.parse_args()
    apply_threads(args.threads)
    git = require_clean_tree(args.allow_dirty or args.smoke is not None)
    out_root = EXPERIMENT_DIR if args.smoke is None else Path(tempfile.mkdtemp(prefix="urbanfl_smoke_dp_sgd_"))
    jobs = [{"name": n, "seed": s, "device": args.device, "git": git, "out_root": str(out_root), "smoke": args.smoke,
             "threads": args.threads} for n in args.configs for s in args.seeds]
    print(f"{len(jobs)} runs -> {out_root}", flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for fut in as_completed([pool.submit(_job, j) for j in jobs]):
            r = fut.result()
            eps = "inf (no noise)" if r["eps"] is None else f"{r['eps']:.3f}"
            print(f"  {r['name']:32s} seed {r['seed']}: pooled macro-F1 {r['pooled']:.4f}  eps_max {eps}  "
                  f"steps {r['steps']}  {r['runtime_s']:.1f} s  ({r['runtime_s'] / r['steps'] * 1e3:.2f} ms/step)  "
                  f"clipped {r['frac_clipped']:.2f}  mean batch {r['mean_batch']:.1f}", flush=True)


if __name__ == "__main__":
    main()
