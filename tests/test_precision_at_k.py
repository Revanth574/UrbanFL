"""precision@k: ranking ties, base rate, lift, best achievable, actionable set, local-only averaging."""

import numpy as np
import pytest

from experiments import silo1_precision_at_k as P
from src.fl.partition import LABEL_SHORT


def test_actionable_set_is_the_approved_four():
    assert P.ACTIONABLE == ("injured_dead", "missing", "displaced", "infra_damage") and P.DONATION == "donation"
    from experiments.silo1_operator import ACTIONABLE as OP
    assert OP == P.ACTIONABLE


def test_ties_broken_by_tweet_id_as_integers():
    order = P.ranking(np.array([0.5, 0.9, 0.5, 0.5]), ["30", "1", "100", "4"])
    assert list(order) == [1, 3, 0, 2]                    # 0.9 first; then ids 4 < 30 < 100 (not string order)


def test_at_k_fields():
    pos = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
    c = P.at_k(pos, np.arange(10), 2)
    assert c["precision"] == 0.5 and c["base_rate"] == 0.2 and c["lift"] == pytest.approx(2.5)
    assert c["best_achievable"] == 1.0
    big = P.at_k(pos, np.arange(10), 50)                  # k larger than the event: k_eff = n
    assert big["k_eff"] == 10 and big["precision"] == 0.2 and big["best_achievable"] == 0.2
    none = P.at_k(np.zeros(5, bool), np.arange(5), 3)
    assert none["base_rate"] == 0 and none["lift"] is None and none["best_achievable"] == 0.0


def test_event_metrics_uses_the_summed_actionable_probability():
    n = len(LABEL_SHORT)
    probs = np.full((4, n), 0.01)
    act = [LABEL_SHORT.index(c) for c in P.ACTIONABLE]
    probs[0, act] = 0.2                                    # 0.8 summed actionable mass
    probs[1, LABEL_SHORT.index("donation")] = 0.9
    y = np.array([LABEL_SHORT.index("missing"), LABEL_SHORT.index("donation"), 0, 0])
    m = P.event_metrics(probs, y, ["1", "2", "3", "4"])
    assert m["actionable"]["k10"]["k_eff"] == 4 and m["actionable"]["k10"]["base_rate"] == 0.25
    top1 = P.at_k(np.isin(y, act), P.ranking(probs[:, act].sum(1), ["1", "2", "3", "4"]), 1)
    assert top1["precision"] == 1.0
    assert m["donation"]["k10"]["positives"] == 1 and m["per_class"]["missing"]["best_achievable"] == 0.25


def test_average_and_summarize():
    a = {"actionable/k10": {"precision": 0.4, "base_rate": 0.2, "lift": 2.0, "best_achievable": 1.0, "k_eff": 10,
                            "n": 50, "positives": 10}}
    b = {"actionable/k10": {**a["actionable/k10"], "precision": 0.6, "lift": 3.0}}
    s = P.summarize({0: {"e1": a, "e2": b}, 1: {"e1": a, "e2": a}})
    row = s["actionable/k10"]
    assert row["precision"]["mean"] == pytest.approx((0.5 + 0.4) / 2) and row["precision"]["n_seeds"] == 2
    assert row["per_event_seed_mean"]["e2"]["precision"] == pytest.approx(0.5)
