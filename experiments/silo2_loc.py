"""
Silo 2 stage 1 — building localisation (pre image -> building mask), same protocol as Silo 1.

  lr sweep     : centralized, split seed 0, LR_GRID, SWEEP_EPOCHS epochs each, chosen by best pooled val loss
  centralized  : union of all clients' train sets, EPOCHS epochs, checkpoint = epoch with lowest pooled val loss
  local_only   : one model per client on its own train set, EPOCHS epochs, checkpoint = lowest loss on ITS OWN val set
  fedavg       : 9 clients, E = 1, ROUNDS rounds, checkpoint = round with lowest image-weighted federated val loss
  fedavg_ft    : each client fine-tunes its seed's FedAvg model for up to FT_EPOCHS epochs on its own train set;
                 epoch 0..FT_EPOCHS (0 = FedAvg unchanged) chosen by the client's own val loss (fresh AdamW, same lr)
Seeds 0-2; seed s uses the spatial_block split silo2_seed{s}.json and seeds the model/data order with s.
Model: U-Net (ResNet18, ImageNet weights), 512 crops, batch 4, AMP, AdamW (lr from the sweep, wd 1e-4), BCE + Dice.
Reported: test localisation F1 (pixel F1 at p = 0.5) pooled over all event test sets and per event, held-out
guatemala-volcano F1, paired deltas across seeds. Selection never reads test data.
Local-only has no single model: its pooled test F1 sums each client's TP/FP/FN on its own test set, and its held-out
F1 is reported per client model and as their mean.
Checkpoints: resolve_checkpoint_dir -> C:/data/checkpoints/silo2_loc/<run>_<commit> (configurable); runs resume.

Usage:  python -m experiments.silo2_loc --lr-sweep
        python -m experiments.silo2_loc --method centralized local_only fedavg --seeds 0 1 2
        python -m experiments.silo2_loc --method fedavg_ft --seeds 0 1 2        (after fedavg)
        python -m experiments.silo2_loc --summarize
        python -m experiments.silo2_loc --measure-round       # timing only: one FedAvg round, no results claims
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sstats

from src.fl.checkpoint import CheckpointManager, resolve_checkpoint_dir, save_atomic
from src.fl.config import xbd_split_dir
from src.fl.holdout import (check_methods, exclude_clients, excluded_pairs, holdout_dir, holdout_signature,
                            holdout_tag, normalise)
from src.fl.models import UNetResNet, bce_dice_loss
from src.fl.partition_xbd import load_xbd_partition, pair_ids
from src.fl.client_loader import PersistentClientLoader
from src.fl.seg_eval import SegEvaluator, pooled_f1, weighted_loss
from src.fl.seg_eval import f1_from_counts
from src.fl.seg_fl import BATCHNORM_POLICY, OPTIMIZER_STATE_POLICY, SegFLConfig, client_seed, run_seg_fedavg
from src.fl.seg_train import TrainConfig, train
from src.fl.utils import add_threads_arg, apply_threads, RESULTS_DIR, require_clean_tree, set_seed, write_metrics
from src.fl.xbd_data import XBDPairDataset

EXPERIMENT_DIR = RESULTS_DIR / "silo2_loc"
SWEEP_DIR = EXPERIMENT_DIR / "lr_sweep"
METHODS = ("centralized", "local_only", "fedavg", "fedavg_ft")
LR_GRID = [1e-4, 3e-4, 1e-3]
SWEEP_EPOCHS, EPOCHS, ROUNDS, LOCAL_EPOCHS, FT_EPOCHS = 10, 30, 30, 1, 2
NOISY_MIN_TEST_PAIRS = 20                 # per-event test F1 from fewer pairs is flagged "noisy"
SENSITIVITY_EXCLUDE = ("socal-fire",)     # pooled F1 without these events is reported as a sensitivity check
PROTOCOL = {
    "optimizer": "AdamW(lr = lr-sweep choice, betas = (0.9, 0.999), eps = 1e-8, weight_decay = 1e-4) with an AMP "
                 "GradScaler; identical for centralized, local-only and every FedAvg client",
    "optimizer_state_centralized_and_local_only": "kept across epochs (one continuous run per model)",
    "optimizer_state_fedavg": OPTIMIZER_STATE_POLICY,
    "batchnorm_aggregation_fedavg": BATCHNORM_POLICY,
    "aggregation_weights_fedavg": "client train-set size (number of pairs)",
}
COMMON = {"encoder": "resnet18", "pretrained": "ImageNet", "crop": 512, "batch_size": 4, "eval_batch_size": 2,
          "amp": True, "num_workers": 4, "weight_decay": 1e-4, "loss": "BCEWithLogits + soft Dice",
          "ckpt_every_steps": 200, "split": "spatial_block", "protocol": PROTOCOL,
          "checkpoint_retention": "resume checkpoints deleted once a run completes; best_model.pt kept"}


class Data:
    """Per-client train / val / test datasets for split seed `seed`, plus the held-out event."""

    def __init__(self, seed: int, limit: int | None = None, exclude=()):
        self.dir = xbd_split_dir("train")
        self.exclude = normalise(exclude)                      # leave-one-event-out (src/fl/holdout.py)
        self.part = exclude_clients(load_xbd_partition(seed), self.exclude)
        cut = (lambda ids: ids[:limit]) if limit else (lambda ids: ids)
        c = self.part["clients"]
        self.clients = sorted(c)
        self.train = {e: XBDPairDataset(self.dir, cut(c[e]["train"]), "loc", train=True, crop=COMMON["crop"], seed=seed)
                      for e in self.clients}
        self.val = {e: XBDPairDataset(self.dir, cut(c[e]["val"]), "loc") for e in self.clients}
        self.test = {e: XBDPairDataset(self.dir, cut(c[e]["test"]), "loc") for e in self.clients}
        self.heldout = {e: XBDPairDataset(self.dir, cut(ids), "loc") for e, ids in self.part["heldout"].items()}
        # excluded clients: all their pairs, never trained on, not in any training hub
        self.excluded = {e: XBDPairDataset(self.dir, cut(ids), "loc") for e, ids in excluded_pairs(self.part).items()}
        self.all_train_ids = [p for e in self.clients for p in cut(c[e]["train"])]
        self.seed = seed

    def split_sizes(self) -> dict:
        return {e: {"train": len(self.train[e]), "val": len(self.val[e]), "test": len(self.test[e])} for e in self.clients}

    def hub(self, method: str, device) -> "Hub":
        return Hub(self, method, device)


class Hub:
    """
    ONE persistent DataLoader (one worker pool) for a whole run: keys train/<client> (or train/all for centralized),
    val/<client>, test/<client>, heldout/<event>. Each worker process loads torch's CUDA libraries, so on Windows
    several pools alive at once exhausted the commit limit (WinError 1455). Close it when the run ends.
    Train sampler seeds follow the method: centralized and local-only use the run seed; FedAvg uses client_seed().
    """

    def __init__(self, data: Data, method: str, device):
        self.data, self.device = data, torch.device(device)
        sets, bs = {}, {}
        if method == "centralized":
            sets["train/all"] = XBDPairDataset(data.dir, data.all_train_ids, "loc", train=True, crop=COMMON["crop"],
                                               seed=data.seed)
        else:
            sets.update({f"train/{e}": d for e, d in data.train.items()})
        bs.update({k: COMMON["batch_size"] for k in sets})
        for split, group in (("val", data.val), ("test", data.test), ("heldout", data.heldout)):
            for e, d in group.items():
                sets[f"{split}/{e}"] = d
                bs[f"{split}/{e}"] = COMMON["eval_batch_size"]
        index = {e: i for i, e in enumerate(data.clients)}

        def seed_of(key: str) -> int:
            if method == "fedavg" and key.startswith("train/"):
                return client_seed(data.seed, index[key.split("/", 1)[1]])
            return data.seed

        self.sets = sets
        self.loader = PersistentClientLoader(sets, bs, COMMON["num_workers"], seed_of=seed_of,
                                             pin_memory=self.device.type == "cuda",
                                             loader_seed=data.seed * 1_000_003 + 13)

    def evaluator(self, which: str) -> SegEvaluator:
        group = {"val": self.data.val, "test": self.data.test, "heldout": self.data.heldout}[which]
        return SegEvaluator(group, device=self.device, loader=self.loader, prefix=f"{which}/")

    def close(self) -> None:
        self.loader.close()


def new_model(seed: int) -> UNetResNet:
    set_seed(seed)
    return UNetResNet(COMMON["encoder"], pretrained=True)


def ckpt_manager(run: str, git: dict, signature: dict, base: str | None) -> CheckpointManager:
    d = resolve_checkpoint_dir(base, f"silo2_loc/{run}_{git['commit'][:7]}")
    return CheckpointManager(d, COMMON["ckpt_every_steps"], keep_last=2, signature={**signature, "commit": git["commit"]})


def report_test(test: dict) -> dict:
    """Headline = pooled pixel F1 over all event test sets; per-event F1 flagged noisy below NOISY_MIN_TEST_PAIRS;
    pooled F1 without SENSITIVITY_EXCLUDE as a sensitivity check."""
    per_event = {e: {**v, "noisy": v["n_images"] < NOISY_MIN_TEST_PAIRS} for e, v in test.items()}
    excl = {e: v for e, v in test.items() if e not in SENSITIVITY_EXCLUDE}
    return {"test_pooled_loc_f1": pooled_f1(test),
            "test_pooled_loc_f1_excl_socal_fire": pooled_f1(excl),
            "test_per_event": per_event,
            "noisy_events": sorted(e for e, v in per_event.items() if v["noisy"]),
            "reporting": {"headline": "test_pooled_loc_f1", "noisy_rule": f"< {NOISY_MIN_TEST_PAIRS} test pairs",
                          "sensitivity_excluded": list(SENSITIVITY_EXCLUDE)}}


def test_report(model, hub: Hub) -> dict:
    model.to(hub.device)
    test = hub.evaluator("test").evaluate(model)
    held = hub.evaluator("heldout").evaluate(model)
    return {**report_test(test), "heldout": held, "heldout_loc_f1": pooled_f1(held)}


def run_centralized(data: Data, lr: float, epochs: int, device, git, ckpt_base, tag: str) -> dict:
    run = f"{tag}_seed{data.seed}"
    model = new_model(data.seed)
    hub = data.hub("centralized", device)
    try:
        val_eval = hub.evaluator("val")
        mgr = ckpt_manager(run, git, {"method": "centralized", "lr": lr, "epochs": epochs, "seed": data.seed,
                                      **holdout_signature(data.exclude)}, ckpt_base)
        best_path = mgr.dir / "best_model.pt"

        def on_epoch_end(epoch, m, extra):
            val = val_eval.evaluate(m)
            entry = {"epoch": epoch + 1, "val_loss": weighted_loss(val),
                     "pooled_val_loc_f1_logged_only": pooled_f1(val)}
            extra.setdefault("history", []).append(entry)
            if entry["val_loss"] < extra.get("best_loss", float("inf")):
                extra.update(best_loss=entry["val_loss"], best_epoch=entry["epoch"])
                save_atomic({k: v.detach().cpu() for k, v in m.state_dict().items()}, best_path)
            print(f"EPOCH {run} {entry['epoch']}/{epochs}: val_loss={entry['val_loss']:.4f} "
                  f"(best {extra['best_loss']:.4f} @ epoch {extra['best_epoch']})", flush=True)

        cfg = TrainConfig(epochs=epochs, batch_size=COMMON["batch_size"], lr=lr, weight_decay=COMMON["weight_decay"],
                          amp=True, num_workers=COMMON["num_workers"], seed=data.seed)
        st = train(model, hub.sets["train/all"], cfg, bce_dice_loss, device, ckpt=mgr, on_epoch_end=on_epoch_end,
                   loader=hub.loader, loader_key="train/all")
        model.load_state_dict(torch.load(best_path, map_location=device))
        return {"selection": {"best_epoch": st["extra"]["best_epoch"], "best_val_loss": st["extra"]["best_loss"]},
                "history": st["extra"]["history"], **test_report(model, hub),
                "timing": {k: st[k] for k in ("wall_s", "data_wait_s", "compute_s")}, "checkpoint_dir": str(mgr.dir)}
    finally:
        hub.close()


def run_local_only(data: Data, lr: float, epochs: int, device, git, ckpt_base, tag: str,
                   method: str = "local_only", init_state: dict | None = None, signature: dict | None = None) -> dict:
    """One model per client, trained on its own train set, checkpoint = lowest loss on its own val set.
    init_state=None: local-only from ImageNet weights. init_state given (FedAvg + local fine-tuning): every client
    starts from it and epoch 0 (the unchanged start model) is a selection candidate too."""
    hub = data.hub("local_only", device)
    try:
        val_eval, test_eval, held_eval = hub.evaluator("val"), hub.evaluator("test"), hub.evaluator("heldout")
        per_client, test_counts, held_by_client, wall = {}, {}, {}, 0.0
        for e in data.clients:
            model = new_model(data.seed)
            if init_state is not None:
                model.load_state_dict(init_state)
            mgr = ckpt_manager(f"{tag}_seed{data.seed}/{e}", git,
                               {"method": method, "client": e, "lr": lr, "epochs": epochs, "seed": data.seed,
                                **(signature or {})}, ckpt_base)
            best_path, done_path = mgr.dir / "best_model.pt", mgr.dir / "done.json"
            if done_path.exists() and best_path.exists():            # client finished before an interruption
                info = json.loads(done_path.read_text(encoding="utf-8"))
                print(f"SKIP {method} client {e}: done.json found (best epoch {info['best_epoch']}), "
                      f"not retrained", flush=True)
            else:
                # epoch-0 candidate: own val loss of the start model, computed before train() (which may restore a
                # mid-run checkpoint), so a resumed client reaches the same value
                start_loss = val_eval.evaluate(model.to(device), clients=[e])[e]["loss"] if init_state else None

                def on_epoch_end(epoch, m, extra, e=e, best_path=best_path, start_loss=start_loss):
                    if start_loss is not None and "history" not in extra:
                        extra.update(history=[{"epoch": 0, "val_loss": start_loss}], best_loss=start_loss, best_epoch=0)
                        save_atomic({k: v.detach().cpu() for k, v in init_state.items()}, best_path)
                    loss = val_eval.evaluate(m, clients=[e])[e]["loss"]      # own val set only
                    extra.setdefault("history", []).append({"epoch": epoch + 1, "val_loss": loss})
                    if loss < extra.get("best_loss", float("inf")):
                        extra.update(best_loss=loss, best_epoch=epoch + 1)
                        save_atomic({k: v.detach().cpu() for k, v in m.state_dict().items()}, best_path)
                    print(f"EPOCH {method} {e} {epoch + 1}/{epochs}: val_loss={loss:.4f} "
                          f"(best {extra['best_loss']:.4f} @ epoch {extra['best_epoch']})", flush=True)

                cfg = TrainConfig(epochs=epochs, batch_size=COMMON["batch_size"], lr=lr,
                                  weight_decay=COMMON["weight_decay"], amp=True, num_workers=COMMON["num_workers"],
                                  seed=data.seed)
                st = train(model, data.train[e], cfg, bce_dice_loss, device, ckpt=mgr, on_epoch_end=on_epoch_end,
                           loader=hub.loader, loader_key=f"train/{e}")
                info = {"best_epoch": st["extra"]["best_epoch"], "best_val_loss": st["extra"]["best_loss"],
                        "history": st["extra"]["history"], "wall_s": st["wall_s"], "training_git": git}
                done_path.write_text(json.dumps(info), encoding="utf-8")
                freed = mgr.prune_resume_checkpoints()                # client done: keep best_model.pt only
                print(f"DONE {method} client {e}: done.json written, pruned {freed / 2**20:.0f} MiB of resume "
                      f"checkpoints", flush=True)
            wall += info["wall_s"]
            model.to(device)                     # a SKIPped client never went through train(), which moves it
            model.load_state_dict(torch.load(best_path, map_location=device))
            test_counts[e] = test_eval.evaluate(model, clients=[e])[e]
            held_by_client[e] = pooled_f1(held_eval.evaluate(model))
            per_client[e] = {k: info[k] for k in ("best_epoch", "best_val_loss", "history")} | \
                            {"checkpoint_dir": str(mgr.dir)}
        return {"selection": per_client, **report_test(test_counts),
                "heldout_loc_f1_by_client_model": held_by_client,
                "heldout_loc_f1": float(np.mean(list(held_by_client.values()))),
                "heldout_note": f"mean over the 9 client models ({method} has no single model)",
                "timing": {"wall_s": wall}}
    finally:
        hub.close()


def run_fedavg_ft(data: Data, lr: float, ft_epochs: int, device, git, ckpt_base, tag: str, source_root: Path) -> dict:
    """FedAvg + local fine-tuning: every client fine-tunes ITS seed's FedAvg model (the committed run's best round)
    for up to ft_epochs on its own train set; epoch 0..ft_epochs chosen by the client's own val loss."""
    src = _load(source_root / f"fedavg_seed{data.seed}" / "metrics.json")
    if src is None:
        raise FileNotFoundError(f"FedAvg seed {data.seed} must finish before its fine-tuning")
    src_path = Path(src["metrics"]["checkpoint_dir"]) / "best_model.pt"
    init = torch.load(src_path, map_location="cpu")
    source = {"fedavg_metrics": str(source_root / f"fedavg_seed{data.seed}" / "metrics.json"),
              "fedavg_best_model": str(src_path), "fedavg_training_commit": src["metrics"]["training_git"]["commit"],
              "fedavg_best_round": src["metrics"]["selection"]["best_round"]}
    res = run_local_only(data, lr, ft_epochs, device, git, ckpt_base, tag, method="fedavg_ft", init_state=init,
                         signature={"init": source["fedavg_best_model"],
                                    "init_commit": source["fedavg_training_commit"]})
    # start check: the loaded start model must reproduce the committed FedAvg test and held-out F1
    model = new_model(data.seed)
    model.load_state_dict(init)
    hub = data.hub("local_only", device)
    try:
        start = test_report(model, hub)
    finally:
        hub.close()
    check = {k: {"recomputed": start[k], "committed": src["metrics"][k]} for k in ("test_pooled_loc_f1", "heldout_loc_f1")}
    if any(abs(v["recomputed"] - v["committed"]) > 2e-3 for v in check.values()):   # cuDNN noise only
        raise AssertionError(f"start model does not reproduce the committed FedAvg run: {check}")
    kept = [e for e, s in res["selection"].items() if s["best_epoch"] == 0]
    return {**res, "source": source, "start_check": {**check, "clients_kept_epoch0": kept},
            "heldout_loc_f1_global_start_model": start["heldout_loc_f1"],
            "heldout_note_global": "held-out F1 of the FedAvg start model (what an unseen event would receive)"}


def run_fedavg(data: Data, lr: float, rounds: int, device, git, ckpt_base, tag: str,
               max_rounds_this_call: int | None = None) -> dict:
    model = new_model(data.seed)
    hub = data.hub("fedavg", device)
    try:
        cfg = SegFLConfig(rounds=rounds, local_epochs=LOCAL_EPOCHS, batch_size=COMMON["batch_size"], lr=lr,
                          weight_decay=COMMON["weight_decay"], num_workers=COMMON["num_workers"], seed=data.seed,
                          max_rounds_this_call=max_rounds_this_call)
        mgr = ckpt_manager(f"{tag}_seed{data.seed}", git, {"method": "fedavg", "lr": lr, "rounds": rounds,
                                                            "E": LOCAL_EPOCHS, "seed": data.seed,
                                                            **holdout_signature(data.exclude)}, ckpt_base)
        mgr.every = 1                                                    # checkpoint every round
        st = run_seg_fedavg(model, data.train, hub.evaluator("val"), cfg, bce_dice_loss, device, ckpt=mgr,
                            loader=hub.loader, prefix="train/")
        out = {"selection": {"best_round": st["best_round"], "best_fed_val_loss": st["best_fed_val_loss"]},
               "history": st["history"], "checkpoint_dir": str(mgr.dir),
               "timing": {"round_s": [h["round_s"] for h in st["history"]]}}
        if st["best_state"] is not None and max_rounds_this_call is None:
            save_atomic(st["best_state"], mgr.dir / "best_model.pt")  # kept after the resume checkpoints are pruned
            model.load_state_dict(st["best_state"])
            out.update(test_report(model, hub))
        return out
    finally:
        hub.close()


# ── driver ─────────────────────────────────────────────────────────────────

def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def write_run(run_dir: Path, method: str, res: dict, data: Data, lr: float, git: dict, runtime: float, extra_cfg: dict):
    write_metrics(run_dir / "metrics.json", {**res, "protocol": PROTOCOL, "training_git": git}, seed=data.seed,
                  config={**COMMON, **extra_cfg, "method": method, "lr": lr,
                          "split_file": f"data/splits/silo2_seed{data.seed}.json",
                          "exclude_clients": list(data.exclude)},
                  split_sizes=data.split_sizes(), runtime_s=runtime)


def completed(run_dir: Path, git: dict, allow_dirty: bool = False) -> dict | None:
    """The run's metrics if it already finished at this commit (campaign restarts skip it), else None.
    allow_dirty is for smoke tests only (they run on an uncommitted tree)."""
    m = _load(run_dir / "metrics.json")
    if m and m["metrics"].get("training_git", {}).get("commit") == git["commit"] and (
            allow_dirty or not m["git"]["dirty"]):
        return m["metrics"]
    return None


def prune_run(res: dict) -> None:
    """Run finished and its metrics are written: delete resume checkpoints, keep best_model.pt."""
    if res.get("checkpoint_dir"):
        freed = CheckpointManager(Path(res["checkpoint_dir"]), every_n_steps=1).prune_resume_checkpoints()
        print(f"PRUNED {Path(res['checkpoint_dir']).name}: {freed / 2**20:.0f} MiB of resume checkpoints deleted, "
              f"best_model.pt kept", flush=True)


def lr_sweep(device, git, ckpt_base, limit=None, out_dir=SWEEP_DIR) -> dict:
    data = Data(0, limit)
    losses = {}
    for lr in LR_GRID:
        run_dir = out_dir / f"centralized_lr{lr:g}_seed0"
        res = completed(run_dir, git, allow_dirty=limit is not None)
        if res is None:
            t0 = time.perf_counter()
            res = run_centralized(data, lr, SWEEP_EPOCHS, device, git, ckpt_base, tag=f"sweep_lr{lr:g}")
            write_run(run_dir, "centralized", res, data, lr, git, time.perf_counter() - t0, {"epochs": SWEEP_EPOCHS})
            prune_run(res)
        else:
            print(f"  sweep lr={lr:g}: already completed at this commit, reusing", flush=True)
        losses[lr] = res["selection"]["best_val_loss"]
        print(f"  sweep lr={lr:g}: best val loss {losses[lr]:.4f} @ epoch {res['selection']['best_epoch']}", flush=True)
    best = min(losses, key=losses.get)
    choice = {"lr": best, "grid": LR_GRID, "val_loss_by_lr": {str(k): v for k, v in losses.items()},
              "chosen_lr_at_grid_edge": best in (LR_GRID[0], LR_GRID[-1]), "epochs": SWEEP_EPOCHS,
              "selection": "centralized, split seed 0, min best pooled val loss; no test data", "training_git": git}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "choice.json").write_text(json.dumps(choice, indent=1), encoding="utf-8")
    return choice


def summarize(seeds: list[int]) -> dict:
    runs = {m: {s: _load(EXPERIMENT_DIR / f"{m}_seed{s}" / "metrics.json") for s in seeds} for m in METHODS}
    runs = {m: {s: r["metrics"] for s, r in rs.items() if r} for m, rs in runs.items()}
    ms = lambda v: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}
    out = {"seeds": seeds, "methods": {}, "paired": {}}
    for m, rs in runs.items():
        if not rs:
            continue
        events = sorted(next(iter(rs.values()))["test_per_event"])
        out["methods"][m] = {
            "test_pooled_loc_f1 (headline)": ms([r["test_pooled_loc_f1"] for r in rs.values()]),
            "test_pooled_loc_f1_excl_socal_fire (sensitivity)":
                ms([r["test_pooled_loc_f1_excl_socal_fire"] for r in rs.values()]),
            "heldout_loc_f1": ms([r["heldout_loc_f1"] for r in rs.values()]),
            "test_loc_f1_per_event": {
                e: {**ms([r["test_per_event"][e]["f1"] for r in rs.values()]),
                    "test_pairs_by_seed": {s: r["test_per_event"][e]["n_images"] for s, r in rs.items()},
                    "noisy": any(r["test_per_event"][e]["noisy"] for r in rs.values())} for e in events}}
    for a, b in (("fedavg", "local_only"), ("fedavg", "centralized"), ("centralized", "local_only"),
                 ("fedavg_ft", "fedavg"), ("fedavg_ft", "local_only"), ("fedavg_ft", "centralized")):
        common = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
        if len(common) >= 2:
            for key, label in (("test_pooled_loc_f1", ""), ("test_pooled_loc_f1_excl_socal_fire", "_excl_socal_fire")):
                x = np.array([runs[a][s][key] for s in common])
                y = np.array([runs[b][s][key] for s in common])
                out["paired"][f"{a}_minus_{b}{label}"] = {**ms(x - y), "seeds": common,
                                                         "p_paired_t": float(sstats.ttest_rel(x, y).pvalue)}
    out["reporting"] = {"headline": "pooled test localisation F1 (pixel F1 at p = 0.5)",
                        "noisy_rule": f"per-event F1 flagged noisy if any seed has < {NOISY_MIN_TEST_PAIRS} test pairs",
                        "sensitivity": f"pooled F1 excluding {list(SENSITIVITY_EXCLUDE)}"}
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    (EXPERIMENT_DIR / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return out


def measure_round(device, git, ckpt_base) -> None:
    """Timing only: one FedAvg round (9 clients, E = 1) with the persistent loader + one federated val evaluation."""
    data = Data(0)
    t0 = time.perf_counter()
    res = run_fedavg(data, 3e-4, ROUNDS, device, git, ckpt_base, tag="measure_round", max_rounds_this_call=1)
    h = res["history"][0]
    metrics = {"note": "Timing of ONE FedAvg round; no accuracy claims (val numbers are not reported).",
               "round_s": h["round_s"], "train_s": h["train_s"], "eval_s": h["eval_s"],
               "train_pairs": sum(len(d) for d in data.train.values()),
               "val_images": sum(len(d) for d in data.val.values()),
               "process_wall_s_incl_worker_startup": time.perf_counter() - t0,
               "peak_vram_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None,
               "training_git": git}
    out = write_metrics(RESULTS_DIR / "silo2_feasibility" / "fl_round_resnet18_crop512_bs4" / "metrics.json", metrics,
                        seed=0, config={**COMMON, "lr": 3e-4, "local_epochs": LOCAL_EPOCHS, "clients": data.clients,
                                        "loader": "one persistent DataLoader + client-aware batch sampler"},
                        split_sizes=data.split_sizes(), runtime_s=h["round_s"])
    print(f"wrote {out}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "training_git"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="Silo 2 stage 1 (localisation) experiments.")
    ap.add_argument("--lr-sweep", action="store_true")
    ap.add_argument("--method", nargs="+", choices=METHODS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--measure-round", action="store_true")
    ap.add_argument("--checkpoint-dir", default=None, help="default: checkpoint_dir from the user config")
    ap.add_argument("--smoke", type=int, default=None, help="limit pairs per client/split (code check only)")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--exclude-clients", nargs="+", default=[],
                    help="leave-one-event-out (docs/LEAVE_PALU_OUT.md): train without these clients; own result "
                         "dir (results/silo2_lpo_loc for palu-tsunami), checkpoint tag and resume signature; the "
                         "headline lr; centralized and fedavg only")
    # smoke-test overrides (refused without --smoke, so the real protocol cannot be changed by accident)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--sweep-epochs", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=None)
    add_threads_arg(ap)
    args = ap.parse_args()
    apply_threads(args.threads)
    if args.summarize:
        summarize(args.seeds)
        return
    overrides = {k: v for k, v in (("epochs", args.epochs), ("rounds", args.rounds),
                                   ("sweep_epochs", args.sweep_epochs), ("ckpt_every", args.ckpt_every)) if v}
    if overrides and args.smoke is None:
        raise SystemExit(f"{sorted(overrides)} may only be overridden together with --smoke")
    global SWEEP_EPOCHS
    SWEEP_EPOCHS = args.sweep_epochs or SWEEP_EPOCHS
    COMMON["ckpt_every_steps"] = args.ckpt_every or COMMON["ckpt_every_steps"]
    exclude = normalise(args.exclude_clients)
    check_methods(args.method, exclude)
    if exclude and (args.lr_sweep or args.measure_round):
        raise SystemExit("--exclude-clients runs use the headline lr sweep; no sweep or timing run of their own")
    git = require_clean_tree(args.allow_dirty)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # smoke runs (code check on a few pairs) never write into the repo
    headline_root = EXPERIMENT_DIR if args.smoke is None else Path(tempfile.gettempdir()) / "urbanfl_smoke_silo2_loc"
    out_root = headline_root.parent / holdout_dir(headline_root.name, exclude) if args.smoke is None else \
        headline_root.parent / ("urbanfl_smoke_" + holdout_dir("silo2_loc", exclude))
    if args.measure_round:
        measure_round(device, git, args.checkpoint_dir)
        return
    if args.lr_sweep:
        print(json.dumps(lr_sweep(device, git, args.checkpoint_dir, args.smoke, out_root / "lr_sweep"), indent=1))
        return
    # hold-out runs use the frozen headline lr (the committed sweep), also in smoke tests
    choice = _load((EXPERIMENT_DIR if exclude else out_root) / "lr_sweep" / "choice.json")
    if choice is None:
        raise FileNotFoundError("run the lr sweep first (--lr-sweep)")
    lr = choice["lr"]
    epochs, rounds = (EPOCHS, ROUNDS) if args.smoke is None else (args.epochs or 1, args.rounds or 1)
    ft_epochs = FT_EPOCHS if args.smoke is None else min(FT_EPOCHS, epochs)
    for seed in args.seeds:
        data = Data(seed, args.smoke, exclude)
        for method in args.method or []:
            run_dir = out_root / f"{method}_seed{seed}"
            if completed(run_dir, git, allow_dirty=args.smoke is not None):
                print(f"seed {seed} {method}: already completed at this commit, skipping", flush=True)
                continue
            t0 = time.perf_counter()
            if method == "centralized":
                res = run_centralized(data, lr, epochs, device, git, args.checkpoint_dir,
                                      holdout_tag("centralized", exclude))
            elif method == "local_only":
                res = run_local_only(data, lr, epochs, device, git, args.checkpoint_dir, "local_only")
            elif method == "fedavg_ft":
                res = run_fedavg_ft(data, lr, ft_epochs, device, git, args.checkpoint_dir, "fedavg_ft", out_root)
            else:
                res = run_fedavg(data, lr, rounds, device, git, args.checkpoint_dir, holdout_tag("fedavg", exclude))
            extra_cfg = {"fedavg": {"rounds": rounds, "local_epochs": LOCAL_EPOCHS},
                         "fedavg_ft": {"ft_epochs": ft_epochs, "ft_selection": "epoch 0..ft_epochs by own val loss",
                                       "ft_optimizer": "fresh AdamW per client, lr = sweep lr"}}.get(method, {"epochs": epochs})
            write_run(run_dir, method, res, data, lr, git, time.perf_counter() - t0, extra_cfg)
            prune_run(res)                                   # metrics written: keep best_model.pt only
            print(f"seed {seed} {method}: test pooled loc F1 {res['test_pooled_loc_f1']:.4f} "
                  f"(excl. socal-fire {res['test_pooled_loc_f1_excl_socal_fire']:.4f}), "
                  f"held-out {res['heldout_loc_f1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
