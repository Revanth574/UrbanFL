"""
Cost estimate for re-training Silo 2 without one event (leave-Palu-out; one line for leave-Harvey-out), computed
only from committed run records at a git ref (default freeze-silo12) and from the checkpoint store on disk.

Model: a run's wall time scales with the number of training pairs it sees (fixed epochs / rounds), so leaving an
event out scales the measured full-run time by (training pairs without the event) / (all training pairs), per seed.
FedAvg+FT is not re-trained (it would need the left-out event's labels). Kept checkpoints are best_model.pt only
(resume checkpoints are pruned when a run completes).

    python -m tools.estimate_holdout_cost [--event palu-tsunami] -> results/holdout_cost/<event>/estimate.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CKPT = Path(r"C:\data\checkpoints")
METHODS = ("fedavg", "centralized")
STAGES = ("loc", "dmg")
SEEDS = (0, 1, 2)


def load(ref: str, path: str) -> dict:
    out = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{path}"], capture_output=True, check=True).stdout
    return json.loads(out.decode("utf-8-sig"))


def estimate(ref: str, event: str) -> dict:
    per_seed, total_h = {}, 0.0
    for s in SEEDS:
        sizes = load(ref, f"results/silo2_loc/fedavg_seed{s}/metrics.json")["split_sizes"]
        n_all = sum(v["train"] for v in sizes.values())
        frac = (n_all - sizes[event]["train"]) / n_all
        runs = {f"{st}/{m}": load(ref, f"results/silo2_{st}/{m}_seed{s}/metrics.json")["runtime_s"] / 3600
                for st in STAGES for m in METHODS}
        h = sum(runs.values()) * frac
        per_seed[s] = {"train_pairs_all": n_all, "train_pairs_event": sizes[event]["train"],
                       "event_pairs_all_splits": sum(sizes[event].values()), "train_fraction_kept": frac,
                       "measured_full_run_h": runs, "estimated_h": h}
        total_h += h
    infer = [load(ref, f"results/silo2_dmg/building_probs/{m}_seed{s}/metrics.json")["runtime_s"]
             for m in ("centralized", "local_only", "fedavg", "fedavg_ft") for s in SEEDS]
    best = sorted(CKPT.glob("silo2_*/fedavg_seed0_*/best_model.pt")) + sorted(CKPT.glob("silo2_*/centralized_seed0_*/best_model.pt"))
    mb = max(p.stat().st_size for p in best) / 2 ** 20 if best else None
    n_ckpt = len(METHODS) * len(STAGES) * len(SEEDS)
    return {"event": event, "ref": ref, "per_seed": per_seed, "gpu_hours_total": total_h,
            "gpu_hours_per_seed_mean": total_h / len(SEEDS),
            "inference_pass_s_per_method_seed": {"max": max(infer), "mean": sum(infer) / len(infer)},
            "kept_checkpoints": n_ckpt, "best_model_mb": mb,
            "kept_checkpoint_gb": n_ckpt * mb / 1024 if mb else None,
            "assumptions": ["wall time proportional to training pairs at fixed epochs/rounds",
                            "same GPU (RTX 3050 4 GB), same recipes, one job at a time",
                            "transient resume checkpoints not included (pruned on completion)"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="palu-tsunami")
    ap.add_argument("--ref", default="freeze-silo12")
    a = ap.parse_args()
    est = estimate(a.ref, a.event)
    out = REPO / "results" / "holdout_cost" / a.event / "estimate.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(est, indent=1) + "\n", encoding="utf-8")
    print(f"{a.event}: {est['gpu_hours_total']:.1f} GPU-h total ({est['gpu_hours_per_seed_mean']:.2f} per seed); "
          f"{est['kept_checkpoints']} checkpoints, {est['kept_checkpoint_gb']:.2f} GB -> {out}")


if __name__ == "__main__":
    main()
