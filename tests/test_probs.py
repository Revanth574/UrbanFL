"""Saving class probabilities must leave every prediction exactly as it was (the exact-match rerun check relies on it)."""

import numpy as np
import pytest
import torch

from src.fl.models import MLPHead
from src.fl.probs import load_probabilities, predict_with_probs, save_probabilities
from src.fl.runner import ClientData, evaluate, run_fl


def test_predict_with_probs_matches_the_old_argmax_paths():
    torch.manual_seed(0)
    model = MLPHead(16, 9, hidden=32, dropout=0.2)
    X = torch.randn(200, 16)
    y = torch.randint(0, 9, (200,))
    pred, probs = predict_with_probs(model, X)
    _, old = evaluate(model, X, y, torch.nn.CrossEntropyLoss())             # runner path
    old_b = model(X).argmax(dim=1).cpu().numpy()                            # silo1_baselines.predict path
    assert (pred == old).all() and (pred == old_b).all()
    assert probs.dtype == np.float32 and probs.shape == (200, 9)
    assert np.allclose(probs.sum(1), 1.0, atol=1e-5) and (probs.argmax(1) == pred).all()
    pred_np, _ = predict_with_probs(model, X.numpy())                       # numpy input, converted like predict()
    assert (pred_np == pred).all()


def test_run_fl_returns_probabilities_without_changing_predictions():
    g = torch.Generator().manual_seed(1)
    clients = [ClientData(f"c{i}", *(t for _ in range(3) for t in (torch.randn(40, 8, generator=g),
                                                                   torch.randint(0, 3, (40,), generator=g))))
               for i in range(2)]
    res = run_fl("fedavg", clients, 3, 1, 0.1, 16, 1.0, 0, n_classes=3, head={"hidden": 16, "dropout": 0.0})
    for key in ("test", "final_test"):
        preds, probs = res[f"{key}_predictions"], res[f"{key}_probabilities"]
        assert preds.keys() == probs.keys()
        for c in preds:
            assert (np.asarray(preds[c]["y_pred"]) == probs[c].argmax(1)).all()
    model = MLPHead(8, 3, hidden=16, dropout=0.0)
    model.load_state_dict(res["best_state"])
    for c in clients:                                                        # identical to evaluate() on the best state
        _, ref = evaluate(model, c.X_test, c.y_test, torch.nn.CrossEntropyLoss())
        assert res["test_predictions"][c.name]["y_pred"] == ref.tolist()


def test_probabilities_go_outside_the_repo_and_load_through_the_metrics_record(tmp_path):
    import json
    from src.fl.probs import STORE_KEY, store_records
    repo, store = tmp_path / "repo", tmp_path / "data"
    run_dir = repo / "results" / "exp" / "run_seed0"
    run_dir.mkdir(parents=True)
    p = {"a/own_test": np.random.default_rng(0).random((5, 9)), "heldout": np.zeros((0, 9))}
    rec = save_probabilities(run_dir / "probabilities.npz", p, root=store, repo=repo)
    assert not (run_dir / "probabilities.npz").exists()                       # nothing written in the repo
    ext = store / "results_npz" / "results" / "exp" / "run_seed0" / f"probabilities.{rec['sha256'][:12]}.npz"
    assert rec["path"] == str(ext) and ext.exists() and rec["logical"] == "results/exp/run_seed0/probabilities.npz"
    assert store_records(p=rec) == {STORE_KEY: {"probabilities.npz": rec}}
    (run_dir / "metrics.json").write_text(json.dumps({"metrics": store_records(p=rec)}), encoding="utf-8")
    back = load_probabilities(run_dir / "probabilities.npz")
    assert back.keys() == p.keys() and back["a/own_test"].dtype == np.float32
    assert np.allclose(back["a/own_test"], p["a/own_test"].astype(np.float32)) and back["heldout"].shape == (0, 9)
    assert save_probabilities(run_dir / "probabilities.npz", p, root=store, repo=repo)["path"] == rec["path"]
    ext.write_bytes(ext.read_bytes() + b"x")                                  # tampered -> refused
    with pytest.raises(ValueError, match="SHA-256"):
        load_probabilities(run_dir / "probabilities.npz")


def test_grandfathered_in_repo_probabilities_still_load(tmp_path):
    path = tmp_path / "probabilities.npz"
    np.savez_compressed(path, heldout=np.ones((2, 9), dtype=np.float32))
    assert load_probabilities(path)["heldout"].shape == (2, 9)
