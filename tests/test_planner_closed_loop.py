"""Closed-loop dispatch (docs/SILO3_V2_PLAN.md, rules fixed 2026-12-06) on toy layouts."""

import numpy as np
import pytest

from src.planner.dispatch import Layout, access_times, closed_loop, execute, outcomes, plan_visits
from src.planner.regret import CLOSED, evaluate_plans


def _line(pos):
    """Places on a line; travel minutes = distance. Last two entries: one hospital, one base."""
    pos = np.asarray(pos, float)
    return np.abs(pos[:, None] - pos[None, :])


KW = dict(on_scene_min=10.0, handover_min=15.0)


def test_small_expected_demand_is_still_visited_unlike_the_open_loop():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 30.0, 0.0, 0.0])
    exp = np.array([1.0, 0.3])                        # zone 1: 0.3 expected -> rounded away by the open loop
    patients = np.array([1, 1])
    order = plan_visits(exp, access_times(tt, lay), "priority", on_scene_min=10)
    assert order == [0]                               # open loop: one visit, zone 1 never planned
    assert outcomes(execute(order, patients, tt, lay, np.array([5]), 1, **KW))["untreated_72h"] == 1
    run = closed_loop(exp, patients, tt, tt, lay, np.array([5]), 1, **KW)
    assert len(run["treatment_min"]) == 2 and run["n_dispatches"] == 2


def test_revealed_patients_in_a_visited_zone_are_served_and_beliefs_follow_observation():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 8.0, 0.0, 0.0])
    # believes 1 patient in zone 0 and 0.5 in zone 1; the truth is 3 in zone 0 and none in zone 1
    run = closed_loop(np.array([1.0, 0.5]), np.array([3, 0]), tt, tt, lay, np.array([10]), 1, **KW)
    assert len(run["treatment_min"]) == 3             # all three found in zone 0 are served
    assert run["wasted_trips"] == 1                   # zone 1 visited once, found empty, belief -> 0, never again
    assert run["n_dispatches"] == 4


def test_a_zone_believed_empty_is_never_visited_limitation():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 8.0, 0.0, 0.0])
    run = closed_loop(np.array([1.0, 0.0]), np.array([1, 2]), tt, tt, lay, np.array([10]), 1, **KW)
    assert len(run["treatment_min"]) == 1 and np.isinf(run["first_visit_min"][1])


def test_two_teams_do_not_chase_the_same_fractional_zone():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 6.0, 0.0, 0.0])
    run = closed_loop(np.array([0.6, 0.6]), np.array([1, 1]), tt, tt, lay, np.array([10]), 2, **KW)
    assert run["wasted_trips"] == 0 and len(run["treatment_min"]) == 2
    assert np.all(np.isfinite(run["first_visit_min"]))


def test_cut_off_zone_is_dropped_and_counted():
    lay = Layout(2, 1, 1)
    tt = _line([5.0, 8.0, 0.0, 0.0])
    tt[:, 1] = tt[1, :] = np.inf
    tt[1, 1] = 0.0
    believed = _line([5.0, 8.0, 0.0, 0.0])            # the input believes zone 1 is reachable
    run = closed_loop(np.array([1.0, 5.0]), np.array([1, 2]), tt, believed, lay, np.array([10]), 1, **KW)
    assert run["unreachable_visits"] == 1 and len(run["treatment_min"]) == 1


def test_no_bed_drops_the_zone_and_the_loop_terminates():
    lay = Layout(1, 1, 1)
    tt = _line([5.0, 0.0, 0.0])
    run = closed_loop(np.array([3.0]), np.array([3]), tt, tt, lay, np.array([1]), 1, **KW)
    assert len(run["treatment_min"]) == 1 and run["no_bed"] == 1


def test_horizon_stops_dispatching():
    lay = Layout(1, 1, 1)
    tt = _line([600.0, 0.0, 0.0])                     # 10 h each way
    run = closed_loop(np.array([50.0]), np.array([50]), tt, tt, lay, np.array([100]), 1, **KW,
                      horizon_min=24 * 60)
    assert run["n_dispatches"] < 5


def test_closed_loop_regret_is_against_the_closed_loop_oracle():
    lay = Layout(3, 1, 1)
    tt = _line([1.0, 5.0, 20.0, 0.0, 0.0])
    draws = [np.array([0, 1, 2]), np.array([1, 0, 2])]
    res = evaluate_plans({"oracle": np.array([0.0, 1.0, 2.0]), "wrong": np.array([3.0, 0.0, 0.0])}, draws, tt, lay,
                         beds=np.array([10]), fleet_size=1, on_scene_min=10, handover_min=15,
                         rules=("priority", CLOSED))
    assert all(v == 0 for d in res["oracle"][CLOSED]["regret_per_draw"] for v in d.values())
    assert res["wrong"][CLOSED]["regret_per_draw"][0]["untreated_72h"] > 0          # zones 1-2 believed empty
    assert res["oracle"][CLOSED]["per_draw"][0]["untreated_72h"] == 0
    assert res["oracle"][CLOSED]["n_visits"] == pytest.approx(np.mean([3, 3]))
