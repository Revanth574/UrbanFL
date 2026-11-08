"""Saving class probabilities must leave every prediction exactly as it was (the exact-match rerun check relies on it)."""

import numpy as np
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


def test_probabilities_round_trip(tmp_path):
    p = {"a/own_test": np.random.default_rng(0).random((5, 9)), "heldout": np.zeros((0, 9))}
    path = save_probabilities(tmp_path / "x" / "probabilities.npz", p)
    back = load_probabilities(path)
    assert back.keys() == p.keys() and back["a/own_test"].dtype == np.float32
    assert np.allclose(back["a/own_test"], p["a/own_test"].astype(np.float32)) and back["heldout"].shape == (0, 9)
