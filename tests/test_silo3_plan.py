"""Planner orchestration: the variant list covers every assumption at x0.5 / x2 plus the three model variants;
comparisons are paired per draw and averaged per seed."""

from experiments import silo3_plan as P
from src.planner.assumptions import SENSITIVE, Assumptions


def test_variants_cover_every_assumption_and_the_model_variants():
    names = [v for v, _ in P.variants(Assumptions())]
    expected = 1 + 2 * (len(SENSITIVE) - len(P.SKIP_SENSITIVE)) + 3
    assert len(names) == expected and len(set(names)) == expected and names[0] == "default"
    for extra in ("occupancy_household_size", "hazard_option_B", "fragility_mas"):
        assert extra in names
    assert "p_assist_x0.5" not in names                              # hurricane-only parameter


def test_compare_pairs_draws_and_averages_seeds():
    def res(vals):
        return {"results": {m: {"priority": {"regret_per_draw": {k: vals[m] for k in P.PRIMARY}}}
                            for m in vals}}
    per_seed = {0: res({"a": [1.0, 3.0], "b": [0.0, 0.0]}), 1: res({"a": [0.0, 0.0], "b": [1.0, None]})}
    c = P.compare(per_seed, "a", "b")["untreated_24h"]
    assert c["per_seed"] == [2.0, -1.0] and c["mean"] == 0.5 and c["sign"] == 1
