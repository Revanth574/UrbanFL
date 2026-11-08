"""
Inference-only pass (roadmap phase A): per-building damage-class probabilities from the stage-2 best models, for the
planner's expected-damage inputs. No training; the models and the forward pass are the campaign's own.

For every method and split seed with a finished campaign run (results/silo2_dmg/<method>_seed<k>/metrics.json):
  centralized, fedavg   : the run's single best model with its stage-1 localisation model; test (all events) + held-out
  local_only, fedavg_ft : each client's own best model and own localisation model; its own test split, and the held-out
                          event once per client model (as the campaign scored them)
Per building of the post labels: mean softmax over its own pixels, pixel count, share localised by stage 1, true
subtype. Reproduction check: pixel counts and localised shares must equal the committed buildings_*.json records.

Output: results/silo2_dmg/building_probs/<method>_seed<k>/{metrics.json, probs_test.npz, probs_heldout.npz}
  npz arrays (one row per building): model, event, pair_id, uid, true, n_px, frac_localised, probs [n, 4]
  (probs columns in DAMAGE_CLASSES order; NaN for a building with no own pixel).

Run:  python -m experiments.silo2_dmg --building-probs --seeds 0 1 2
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from experiments.silo2_dmg import METHODS, DmgData, DmgHub, _load, _load_dmg, load_unet
from src.fl.dmg_eval import building_probabilities
from src.fl.utils import write_metrics
from src.fl.xbd_data import DAMAGE_CLASSES


def flatten(nested: dict, per_model: bool) -> dict[str, np.ndarray]:
    """{model: {event: {pair: rec}}} (per_model) or {event: {pair: rec}} -> column arrays, one row per building."""
    cols = {k: [] for k in ("model", "event", "pair_id", "uid", "true", "n_px", "frac_localised", "probs")}
    items = nested.items() if per_model else (("", {e: v}) for e, v in nested.items())
    for model, by_event in items:
        for event, pairs in by_event.items():
            for pid, rec in pairs.items():
                k = len(rec["uid"])
                cols["model"] += [model or event] * k
                cols["event"] += [event] * k
                cols["pair_id"] += [pid] * k
                for f in ("uid", "true", "n_px", "frac_localised", "probs"):
                    cols[f] += rec[f]
    out = {k: np.asarray(v, dtype=str) for k, v in cols.items() if k in ("model", "event", "pair_id", "uid", "true")}
    out["n_px"] = np.asarray(cols["n_px"], dtype=np.int64)
    out["frac_localised"] = np.asarray(cols["frac_localised"], dtype=np.float32)
    out["probs"] = np.asarray(cols["probs"], dtype=np.float32).reshape(-1, len(DAMAGE_CLASSES))
    return out


def reproduction(mine: dict, committed: dict) -> dict:
    """Compare n_px and frac_localised (rounded to 3, as committed) building by building."""
    n = same_px = same_loc = 0
    for key, pairs in committed.items():
        for pid, rec in pairs.items():
            m = mine.get(key, {}).get(pid)
            if m is None:
                continue
            for i in range(len(rec["uid"])):
                n += 1
                same_px += int(m["n_px"][i] == rec["n_px"][i])
                same_loc += int(round(m["frac_localised"][i], 3) == rec["frac_localised"][i])
    return {"buildings_compared": n, "n_px_equal": same_px, "frac_localised_equal": same_loc,
            "exact": n > 0 and same_px == n and same_loc == n}


def method_probs(method: str, run: dict, data: DmgData, hub: DmgHub, device) -> tuple[dict, dict]:
    held_events = sorted(data.heldout)
    m = run["metrics"]
    if method in ("centralized", "fedavg"):
        dmg = _load_dmg(str(Path(m["checkpoint_dir"]) / "best_model.pt")).to(device)
        loc = load_unet(m["stage1_source"]["best_model"]).to(device)
        test = building_probabilities(loc, dmg, hub.loader, "test/", data.clients, data.dir, device)
        held = building_probabilities(loc, dmg, hub.loader, "heldout/", held_events, data.dir, device)
        return {"test": test, "heldout": held}, {"heldout_per_model": False}
    test, held = {}, {}
    for e in data.clients:
        sel = m["selection"][e]
        dmg = _load_dmg(str(Path(sel["checkpoint_dir"]) / "best_model.pt")).to(device)
        loc = load_unet(sel["loc_model"]).to(device)
        test[e] = building_probabilities(loc, dmg, hub.loader, "test/", [e], data.dir, device)[e]
        held[e] = building_probabilities(loc, dmg, hub.loader, "heldout/", held_events, data.dir, device)
    return {"test": test, "heldout": held}, {"heldout_per_model": True}


def run_building_probs(seeds: list[int], device, git, limit=None, out_root=None) -> dict:
    from experiments.silo2_dmg import EXPERIMENT_DIR
    out_root = Path(out_root or EXPERIMENT_DIR)
    summary = {}
    for seed in seeds:
        runs = {mth: _load(out_root / f"{mth}_seed{seed}" / "metrics.json") for mth in METHODS}
        missing = [mth for mth, r in runs.items() if r is None]
        if missing:
            raise FileNotFoundError(f"building probabilities need the finished seed-{seed} runs of {missing}")
        data = DmgData(seed, limit)
        hub = DmgHub(data, "local_only", device)
        try:
            for mth in METHODS:
                t0 = time.perf_counter()
                out_dir = out_root / "building_probs" / f"{mth}_seed{seed}"
                splits, info = method_probs(mth, runs[mth], data, hub, device)
                held_file = "buildings_heldout_by_client_model.json" if info["heldout_per_model"] else \
                    "buildings_heldout.json"
                check = {}
                for split, file in (("test", "buildings_test.json"), ("heldout", held_file)):
                    committed_path = out_root / f"{mth}_seed{seed}" / file
                    if not committed_path.exists():
                        check[split] = {"status": f"missing: {file}"}
                        continue
                    committed = json.loads(committed_path.read_text(encoding="utf-8"))
                    if split == "heldout" and info["heldout_per_model"]:
                        check[split] = {e: reproduction(splits[split][e], committed.get(e, {})) for e in splits[split]}
                    else:
                        check[split] = reproduction(splits[split], committed)
                out_dir.mkdir(parents=True, exist_ok=True)
                rows = {}
                for split, nested in splits.items():
                    # test is {event: {pair: rec}} for every method (a per-client model scores its own event);
                    # held-out of per-client methods is {model: {event: {pair: rec}}}
                    arr = flatten(nested, per_model=split == "heldout" and info["heldout_per_model"])
                    np.savez_compressed(out_dir / f"probs_{split}.npz", **arr)
                    rows[split] = int(len(arr["uid"]))
                write_metrics(out_dir / "metrics.json",
                              {"purpose": "inference-only per-building class probabilities (roadmap phase A)",
                               "source_run": f"results/silo2_dmg/{mth}_seed{seed}/metrics.json",
                               "source_training_commit": runs[mth]["metrics"]["training_git"]["commit"],
                               "classes": list(DAMAGE_CLASSES), "buildings_per_file": rows,
                               "reproduction_vs_committed_building_records": check, "training_git": git},
                              seed=seed, config={"method": mth, "smoke_limit": limit, **info},
                              split_sizes=data.split_sizes(), runtime_s=time.perf_counter() - t0)
                summary[f"{mth}_seed{seed}"] = {"buildings": rows, "check": check}
                print(f"building probs {mth} seed {seed}: {rows}", flush=True)
        finally:
            hub.close()
    return summary
