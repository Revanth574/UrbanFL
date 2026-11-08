"""Stage-2 summary Holm correction and the post-hoc A1 ablation wiring (no data, no GPU)."""

import json
from pathlib import Path

import pytest
import torch

import experiments.silo2_dmg as D
from src.fl.utils import holm


def _runs(scores: dict) -> dict:
    return {m: {s: {"test_xview2_score": v} for s, v in enumerate(vals)} for m, vals in scores.items()}


def test_paired_comparisons_add_holm_over_the_whole_family():
    out = D.paired_comparisons(_runs({"centralized": [0.48, 0.39, 0.41], "local_only": [0.58, 0.59, 0.55],
                                      "fedavg": [0.25, 0.24, 0.25], "fedavg_ft": [0.58, 0.58, 0.57]}))
    assert len(out) == 6
    raw = {k: v["p_paired_t"] for k, v in out.items()}
    assert {k: v["p_paired_t_holm"] for k, v in out.items()} == holm(raw)
    assert all(v["p_paired_t_holm"] >= v["p_paired_t"] for v in out.values())
    order = sorted(raw, key=raw.get)                                          # step-down: monotone in raw p
    adj = [out[k]["p_paired_t_holm"] for k in order]
    assert adj == sorted(adj) and adj[0] == pytest.approx(min(1.0, 6 * raw[order[0]]))


def test_holm_matches_the_silo1_definition():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "b": 0.06, "c": 0.06})


def test_paired_comparisons_reproduce_the_committed_raw_p_values():
    root = Path(D.EXPERIMENT_DIR)
    if not (root / "summary.json").exists():
        pytest.skip("stage-2 results not present in this checkout")
    committed = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    runs = {m: {s: json.loads((root / f"{m}_seed{s}" / "metrics.json").read_text(encoding="utf-8"))["metrics"]
                for s in committed["seeds"]} for m in D.METHODS}
    out = D.paired_comparisons(runs)
    for k, v in committed["paired"].items():
        assert out[k]["p_paired_t"] == pytest.approx(v["p_paired_t"], rel=1e-12)
        assert out[k]["mean"] == pytest.approx(v["mean"], rel=1e-12)


def test_a1_gives_every_client_the_pooled_weights_in_its_own_directories(tmp_path, monkeypatch):
    pooled, own = torch.tensor([0.3, 2.5, 2.0, 4.8]), {"ev-a": torch.tensor([1.0, 9.0, 1.0, 10.0])}

    class FakeData:
        seed, clients = 0, ["ev-a", "ev-b"]

        def __init__(self, seed, limit=None):
            pass

        def weights(self, client=None):
            return pooled if client is None else own.get(client, torch.ones(4))

    seen = {}

    def fake_per_client(data, lr, epochs, device, git, ckpt_base, tag, method, init_of, loc_of, weights_of, epoch0,
                        sources):
        seen.update(lr=lr, epochs=epochs, tag=tag, method=method, epoch0=epoch0,
                    weights={e: weights_of(e) for e in data.clients}, init={e: init_of(e) for e in data.clients})
        return {"test_xview2_score": 0.5, "test_pooled": {"damage_f1_harmonic": 0.4}}, {}

    written = {}
    (tmp_path / "lr_sweep").mkdir()
    (tmp_path / "lr_sweep" / "choice.json").write_text(json.dumps({"lr": 1e-4}))
    monkeypatch.setattr(D, "DmgData", FakeData)
    monkeypatch.setattr(D, "run_per_client", fake_per_client)
    monkeypatch.setattr(D, "stage1_source", lambda m, s, r, e=None: {"best_model": f"{m}/{e}.pt"})
    monkeypatch.setattr(D, "completed", lambda *a, **k: None)
    monkeypatch.setattr(D, "prune_run", lambda res: None)
    monkeypatch.setattr(D, "write_run", lambda run_dir, method, res, *a, **k: written.update(dir=run_dir, res=res,
                                                                                             cfg=a[-1]))
    D.run_ablation_a1("cpu", {"commit": "c" * 40}, None, Path("s1"), out_root=tmp_path)
    assert all(torch.equal(w, pooled) for w in seen["weights"].values())    # never the client's own weights
    assert seen["tag"] == "abl_A1_local_only" and seen["tag"] != "local_only"  # own checkpoint directories
    assert seen["method"] == "local_only" and seen["epoch0"] is False and seen["lr"] == 1e-4
    assert seen["epochs"] == D.EPOCHS and seen["init"]["ev-a"] == "local_only/ev-a.pt"
    assert written["dir"] == tmp_path / "ablation" / "A1_local_only_pooled_weights_seed0"
    assert written["res"]["ablation"]["class_weights"] == "pooled" and "POST-HOC" in written["res"]["ablation"]["label"]
