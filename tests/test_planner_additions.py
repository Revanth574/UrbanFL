"""Planner additions pre-registered 2026-12-09 (docs/SILO3_V2_PLAN.md): sweep-fallback ablation, true cut-off zones and
the reachable / unreachable split of untreated patients, cut-off detection, occupancy-only beliefs."""

import numpy as np

from src.planner.dispatch import Layout, closed_loop, cut_off_zones
from src.planner.regret import CLOSED, SWEEP, evaluate_plans

KW = dict(on_scene_min=10.0, handover_min=15.0)


def _line(pos):
    pos = np.asarray(pos, float)
    return np.abs(pos[:, None] - pos[None, :])


def test_sweep_visits_zones_believed_empty_and_serves_what_it_finds():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 8.0, 0.0, 0.0])
    exp, patients = np.array([1.0, 0.0]), np.array([1, 2])
    primary = closed_loop(exp, patients, tt, tt, lay, np.array([10]), 1, **KW)
    swept = closed_loop(exp, patients, tt, tt, lay, np.array([10]), 1, **KW, sweep=True)
    assert len(primary["treatment_min"]) == 1                   # the committed rule never visits zone 1
    assert len(swept["treatment_min"]) == 3 and np.isfinite(swept["first_visit_min"][1])


def test_sweep_goes_nearest_first_and_skips_zones_believed_cut_off():
    lay = Layout(3, 1, 1)
    tt = _line([30.0, 10.0, 20.0, 0.0, 0.0])
    believed = tt.copy()
    believed[:, 2] = np.inf                                     # zone 2 believed cut off (truly reachable)
    run = closed_loop(np.zeros(3), np.array([0, 0, 4]), tt, believed, lay, np.array([10]), 1, **KW, sweep=True)
    assert run["first_visit_min"][1] < run["first_visit_min"][0]           # nearest (zone 1) first
    assert np.isinf(run["first_visit_min"][2]) and len(run["treatment_min"]) == 0
    assert run["wasted_trips"] == 2


def test_cut_off_zones_and_the_reachable_untreated_split():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 8.0, 0.0, 0.0])
    tt[:, 1] = tt[1, :] = np.inf
    tt[1, 1] = 0.0
    assert cut_off_zones(tt, lay).tolist() == [False, True]
    draws = [np.array([1, 3])]
    res = evaluate_plans({"oracle": np.array([1.0, 3.0]), "x": np.array([0.0, 3.0])}, draws, tt, lay,
                         beds=np.array([10]), fleet_size=1, on_scene_min=10, handover_min=15, rules=(CLOSED, SWEEP),
                         true_cut_off=cut_off_zones(tt, lay))
    o = res["oracle"][CLOSED]["per_draw"][0]
    assert o["unreachable_patients"] == 3 and o["untreated_72h"] == 3 and o["untreated_reachable_72h"] == 0
    x = res["x"][CLOSED]
    assert x["per_draw"][0]["untreated_reachable_72h"] == 1
    assert x["regret_per_draw"][0]["untreated_reachable_72h"] == x["regret_per_draw"][0]["untreated_72h"] == 1
    assert res["x"][SWEEP]["regret_per_draw"][0]["untreated_72h"] == 0           # the sweep finds zone 0's patient


def test_occupancy_only_and_cut_off_detection_in_the_planner():
    from experiments import silo3_plan as P
    assert "occupancy_only" in P.INPUTS and SWEEP in P.LOOPS and CLOSED in P.LOOPS
    assert ("hazard", "occupancy_only") in P.COMPARISONS
    lay = Layout(3, 1, 1)
    tt = _line([5.0, 8.0, 9.0, 0.0, 0.0])
    tt_cut = tt.copy()
    tt_cut[:, 2] = tt_cut[2, :] = np.inf
    tt_cut[2, 2] = 0.0
    S = {"lay": lay, "tt_true": tt_cut, "expected": {"oracle": np.array([1.0, 0.0, 2.0]), "a": np.array([1.0, 1.0, 1.0]),
                                                      "b": np.array([1.0, 1.0, 0.0])},
         "tt_plan": {"a": tt_cut, "b": tt}}
    d = P.cut_off_detection(S)
    assert d["true_zones"] == 1
    assert d["a"]["precision"] == 1.0 and d["a"]["recall"] == 1.0
    assert d["b"]["predicted"] == 0 and d["b"]["precision"] is None and d["b"]["recall"] == 0.0
