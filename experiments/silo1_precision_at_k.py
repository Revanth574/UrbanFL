"""
Silo 1 precision@k from the saved class probabilities (definition approved by the user 2026-11-11).

Ranking. Within one event, its tweets are ranked by a score from the model's softmax:
  - "actionable": P(injured_dead) + P(missing) + P(displaced) + P(infra_damage)   (the 4 actionable classes)
  - "donation":   P(donation)                                                       (reported separately)
  - per class (each of the 4 actionable classes and donation): that class's own probability
Ties are broken deterministically by tweet ID (ascending, as integers).

Metrics per event and ranking: precision@k = share of the top k that truly belong to the target set, with
k_eff = min(k, event size); base rate = share of the event's tweets in the target set (= the expected precision of a
random ranking); lift = precision@k / base rate (undefined if the base rate is 0); best achievable =
min(k_eff, true positives) / k_eff. k = 10, 20, 50 for "actionable" and "donation"; k = 10 for the per-class variant.

Primary: unseen-disaster held-out events (each model trained on the other 9; FedAvg E=1, centralized, and local-only
averaged over its 9 source models, as the unseen-disaster summary does), for the shared-lr and the per-fold-lr runs.
Secondary: in-distribution per-event test sets (the operator-view methods). Per method: per-seed means over events,
then mean +- std over seeds; per-event values (seed means) are kept.

Writes results/silo1_precision_at_k/metrics.json.   Usage:  python -m experiments.silo1_precision_at_k
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from experiments.silo1_embed_cache import require_single_cache
from experiments.silo1_operator import METHODS as IN_DIST_METHODS
from src.fl.partition import LABEL_SHORT, load_partition
from src.fl.probs import load_probabilities
from src.fl.utils import RESULTS_DIR, require_clean_tree, write_metrics

SEEDS = [0, 1, 2, 3, 4]
ACTIONABLE = ("injured_dead", "missing", "displaced", "infra_damage")
DONATION = "donation"
K_SET, K_CLASS = (10, 20, 50), 10
UNSEEN = RESULTS_DIR / "silo1_unseen"
FOLD_METHODS = ("fedavg_E1", "centralized")
OUT_DIR = RESULTS_DIR / "silo1_precision_at_k"


def ranking(score: np.ndarray, tweet_ids) -> np.ndarray:
    """Indices from highest to lowest score; ties by tweet ID ascending (as integers)."""
    ids = np.array([int(t) for t in tweet_ids], dtype=object)
    order = sorted(range(len(score)), key=lambda i: (-float(score[i]), ids[i]))
    return np.array(order, dtype=np.int64)


def at_k(positive: np.ndarray, order: np.ndarray, k: int) -> dict:
    n, pos = len(positive), int(positive.sum())
    k_eff = min(k, n)
    p = float(positive[order[:k_eff]].mean()) if k_eff else None
    base = pos / n if n else None
    return {"k": k, "k_eff": k_eff, "precision": p, "base_rate": base,
            "lift": (p / base) if (p is not None and base) else None,
            "best_achievable": (min(k_eff, pos) / k_eff) if k_eff else None, "n": n, "positives": pos}


def event_metrics(probs: np.ndarray, y_true: np.ndarray, tweet_ids) -> dict:
    """All rankings for one event. probs (n, 9) in LABELS order, y_true (n,) class ids."""
    idx = {c: LABEL_SHORT.index(c) for c in (*ACTIONABLE, DONATION)}
    act = [idx[c] for c in ACTIONABLE]
    out = {}
    for name, score, positive in (("actionable", probs[:, act].sum(1), np.isin(y_true, act)),
                                  (DONATION, probs[:, idx[DONATION]], y_true == idx[DONATION])):
        order = ranking(score, tweet_ids)
        out[name] = {f"k{k}": at_k(positive, order, k) for k in K_SET}
    out["per_class"] = {c: at_k(y_true == idx[c], ranking(probs[:, idx[c]], tweet_ids), K_CLASS)
                        for c in (*ACTIONABLE, DONATION)}
    return out


FIELDS = ("precision", "base_rate", "lift", "best_achievable")


def _leaves(m: dict):
    """(path, cell) for every at_k cell of an event_metrics dict."""
    for name in ("actionable", DONATION):
        for kk, cell in m[name].items():
            yield f"{name}/{kk}", cell
    for c, cell in m["per_class"].items():
        yield f"per_class/{c}/k{K_CLASS}", cell


def average(ms: list[dict]) -> dict:
    """Field-wise mean of several event_metrics dicts (e.g. local-only's 9 source models), ignoring undefined."""
    out = {}
    for path, _ in _leaves(ms[0]):
        cells = [dict(_leaves(m))[path] for m in ms]
        out[path] = {f: (float(np.mean(v)) if (v := [c[f] for c in cells if c[f] is not None]) else None)
                     for f in FIELDS}
        out[path].update({"k_eff": cells[0]["k_eff"], "n": cells[0]["n"], "positives": cells[0]["positives"]})
    return out


def flat(m: dict) -> dict:
    return {p: {f: c[f] for f in (*FIELDS, "k_eff", "n", "positives")} for p, c in _leaves(m)}


def summarize(per_seed_events: dict[int, dict[str, dict]]) -> dict:
    """{seed: {event: flat cells}} -> per path: mean over events per seed, then mean +- std over seeds; plus per-event
    seed means."""
    seeds = sorted(per_seed_events)
    paths = list(next(iter(per_seed_events[seeds[0]].values())))
    events = sorted(per_seed_events[seeds[0]])
    out = {}
    for p in paths:
        row = {}
        for f in FIELDS:
            per_seed = [np.mean(v) for s in seeds
                        if (v := [per_seed_events[s][e][p][f] for e in events if per_seed_events[s][e][p][f] is not None])]
            row[f] = {"mean": float(np.mean(per_seed)), "std": float(np.std(per_seed, ddof=1)) if len(per_seed) > 1
                      else 0.0, "n_seeds": len(per_seed)} if per_seed else None
        row["per_event_seed_mean"] = {
            e: {f: (float(np.mean(v)) if (v := [per_seed_events[s][e][p][f] for s in seeds
                                                if per_seed_events[s][e][p][f] is not None]) else None)
                for f in FIELDS} for e in events}
        out[p] = row
    return out


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def unseen_primary(per_fold: bool, events: list[str]) -> tuple[dict, dict]:
    choice = _load(UNSEEN / "lr_sweep" / "choice.json") if per_fold else None

    def fold_dir(m, h, s):
        if per_fold and not choice[m][h]["same_as_shared"]:
            return UNSEEN / "per_fold_lr" / f"{m}_holdout-{h}_seed{s}"
        return UNSEEN / f"{m}_holdout-{h}_seed{s}"

    res, runs = {m: {} for m in (*FOLD_METHODS, "local_only")}, {}
    for s in SEEDS:
        local_dir = UNSEEN / f"local_only_seed{s}"
        local, lprobs = _load(local_dir / "predictions.json"), load_probabilities(local_dir / "probabilities.npz")
        runs[f"silo1_unseen/local_only_seed{s}"] = _load(local_dir / "metrics.json")
        rows = local["heldout_rows"]
        res["local_only"][s] = {}
        for h in events:
            yt, ids = np.asarray(rows[h]["y_true"]), rows[h]["tweet_ids"]
            res["local_only"][s][h] = average([event_metrics(lprobs[f"{c}/heldout/{h}"], yt, ids)
                                               for c in events if c != h])
        for m in FOLD_METHODS:
            res[m][s] = {}
            for h in events:
                d = fold_dir(m, h, s)
                runs[str(d.relative_to(RESULTS_DIR)).replace("\\", "/")] = _load(d / "metrics.json")
                p = _load(d / "predictions.json")["heldout"]
                if p["tweet_ids"] != rows[h]["tweet_ids"] or p["y_true"] != rows[h]["y_true"]:
                    raise AssertionError(f"{d.name}: held-out rows differ from the local run")
                res[m][s][h] = flat(event_metrics(load_probabilities(d / "probabilities.npz")["heldout"],
                                                  np.asarray(p["y_true"]), p["tweet_ids"]))
    return {m: summarize(v) for m, v in res.items()}, runs


def in_distribution_secondary() -> tuple[dict, dict]:
    res, runs = {}, {}
    parts = {s: load_partition(s) for s in SEEDS}
    for label, prefix in IN_DIST_METHODS.items():
        res[label] = {}
        for s in SEEDS:
            d = RESULTS_DIR / f"{prefix}_seed{s}"
            runs[f"{prefix}_seed{s}"] = _load(d / "metrics.json")
            preds, probs = _load(d / "predictions.json"), load_probabilities(d / "probabilities.npz")
            res[label][s] = {}
            for e, p in preds.items():
                ids = parts[s].clients[e]["test"]
                yt = np.asarray(p["y_true"])
                part_y = parts[s].df.set_index("tweet_id").loc[ids, "y"].to_numpy()
                if len(ids) != len(yt) or not np.array_equal(part_y, yt) or len(probs[e]) != len(yt):
                    raise AssertionError(f"{d.name} {e}: test rows / labels / probabilities do not line up")
                res[label][s][e] = flat(event_metrics(probs[e], yt, ids))
    return {m: summarize(v) for m, v in res.items()}, runs


def main() -> None:
    ap = argparse.ArgumentParser(description="Silo 1 precision@k from saved probabilities")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    git = require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    events = sorted(_load(UNSEEN / f"local_only_seed{SEEDS[0]}" / "predictions.json")["heldout_rows"])
    shared, r1 = unseen_primary(False, events)
    per_fold, r2 = unseen_primary(True, events)
    in_dist, r3 = in_distribution_secondary()
    cache = require_single_cache({**r1, **r2, **r3}, "silo1 precision@k")
    metrics = {
        "definitions": {"actionable": list(ACTIONABLE), "reported_separately": DONATION, "k": list(K_SET),
                        "k_per_class": K_CLASS, "ties": "tweet ID ascending (as integers)",
                        "base_rate": "share of the event's tweets in the target set = expected precision of a random "
                                     "ranking", "lift": "precision@k / base rate",
                        "best_achievable": "min(k_eff, positives) / k_eff", "k_eff": "min(k, event size)",
                        "aggregation": "per seed: mean over events; then mean +- std over seeds"},
        "primary_unseen_disaster": {"shared_lr": shared, "per_fold_lr": per_fold, "events": events},
        "secondary_in_distribution": in_dist,
        "embedding_cache_sha256": cache, "training_git": git,
    }
    write_metrics(OUT_DIR / "metrics.json", metrics, seed=0,
                  config={"seeds": SEEDS, "unseen_methods": [*FOLD_METHODS, "local_only (mean over 9 source models)"],
                          "in_distribution_methods": IN_DIST_METHODS},
                  split_sizes={"events": len(events), "seeds": len(SEEDS)}, runtime_s=time.perf_counter() - t0)
    for title, block in (("unseen (shared lr)", shared), ("in-distribution", in_dist)):
        print(f"\n{title}: actionable precision@10 / lift (mean over seeds)")
        for m, d in block.items():
            c = d["actionable/k10"]
            print(f"  {m:20s} {c['precision']['mean']:.3f} / {c['lift']['mean']:.2f}  (base {c['base_rate']['mean']:.3f})")


if __name__ == "__main__":
    main()
