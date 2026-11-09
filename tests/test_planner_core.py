"""Planner core on synthetic inputs: assumptions grid, demand, zones, visit plans, dispatch execution, regret."""

import numpy as np
import pytest

from src.planner import dispatch
from src.planner.assumptions import SENSITIVE, Assumptions, scaled, sensitivity_grid
from src.planner.demand import by_zone, expected_demand, grid_zones, one_hot, realise_patients
from src.planner.dispatch import Layout, access_times, execute, outcomes, plan_visits, visit_counts
from src.planner.regret import evaluate_plans


def test_sensitivity_grid_scales_one_parameter_at_a_time():
    a = Assumptions()
    grid = list(sensitivity_grid(a))
    assert grid[0][0] == "default" and len(grid) == 1 + 2 * len(SENSITIVE)
    for label, name, f, b in grid[1:]:
        changed = [k for k in SENSITIVE if getattr(a, k) != getattr(b, k)]
        assert changed == [name], label
    assert scaled(a, "ambulances_per_base", 0.5).ambulances_per_base == 1
    assert scaled(a, "p_assist", 2.0).p_assist == (0.0, 0.04, 0.4, 1.0)      # clipped at 1
    assert a.as_record()["status"].startswith("assumption")


def test_expected_demand_and_oracle_one_hot():
    probs = np.array([[1, 0, 0, 0], [0, 0, 0.5, 0.5], [0, 0, 0, 1.0]])
    rate = (0.0, 0.1, 0.2, 0.6)
    np.testing.assert_allclose(expected_demand(probs, [2, 2, 0], rate), [0.0, 0.8, 0.0])
    np.testing.assert_allclose(one_hot(np.array([0, 3])), [[1, 0, 0, 0], [0, 0, 0, 1]])
    with pytest.raises(ValueError):
        expected_demand(np.array([[np.nan] * 4]), [1], rate)


def test_patient_draws_are_seeded_and_follow_true_state():
    states = np.array([0] * 50 + [3] * 50)
    a, b = realise_patients(states, np.full(100, 3.0), (0, 0, 0, 0.5), 7), realise_patients(states, np.full(100, 3.0),
                                                                                         (0, 0, 0, 0.5), 7)
    np.testing.assert_array_equal(a, b)
    assert a[:50].sum() == 0 and a[50:].sum() > 0


def test_grid_zones():
    xy = np.array([[0, 0], [10, 10], [150, 0], [0, 150]], dtype=float)
    zone, cent = grid_zones(xy, 100)
    assert zone[0] == zone[1] and len(set(zone)) == 3
    np.testing.assert_allclose(cent[zone[0]], [5, 5])
    np.testing.assert_allclose(by_zone(np.ones(4), zone, 3).sum(), 4)


def test_visit_counts_largest_remainder():
    np.testing.assert_array_equal(visit_counts([0.6, 0.6, 0.6]), [1, 1, 0])
    np.testing.assert_array_equal(visit_counts([2.2, 0.0, 0.9]), [2, 0, 1])
    assert visit_counts([0.2, 0.2]).sum() == 0


def _toy():
    # zones 0..2, hospital 3, base 4. Zone 0 is next to the base, zone 2 far away.
    lay = Layout(3, 1, 1)
    pos = np.array([1.0, 5.0, 20.0, 0.0, 0.0])
    tt = np.abs(pos[:, None] - pos[None, :])
    return lay, tt


def test_baseline_plans_and_access():
    lay, tt = _toy()
    acc = access_times(tt, lay)
    np.testing.assert_allclose(acc, [1, 5, 20])
    exp = np.array([0.0, 1.0, 2.0])
    assert plan_visits(exp, acc, "nearest") == [1, 2, 2]
    r = plan_visits(exp, acc, "random", seed=3)
    assert sorted(r) == [1, 2, 2] and r == plan_visits(exp, acc, "random", seed=3)


def test_execute_times_wasted_trips_and_beds():
    lay, tt = _toy()
    patients = np.array([0, 1, 1])
    run = execute([0, 1, 2], patients, tt, lay, beds=np.array([5]), ambulances_per_base=1, on_scene_min=10,
                  handover_min=15)
    # zone 0 empty: wasted, free at zone 0 at t=1. zone 1: 1+4 arrive, +10 scene, +5 to hospital = 20; free 35.
    # zone 2: 35+20 = 55 arrive, +10, +20 = 85.
    np.testing.assert_allclose(run["treatment_min"], [20, 85])
    assert run["wasted_trips"] == 1 and run["no_bed"] == 0
    full = execute([1, 2], patients, tt, lay, beds=np.array([1]), ambulances_per_base=1, on_scene_min=10,
                   handover_min=15)
    assert len(full["treatment_min"]) == 1 and full["no_bed"] == 1
    o = outcomes(run, horizons_h=(1, 24))
    assert o["untreated_1h"] == 1 and o["untreated_24h"] == 0 and o["mean_ttt_24h_min"] == pytest.approx(52.5)


def test_regret_is_zero_for_the_oracle_and_paired(monkeypatch):
    monkeypatch.setattr(dispatch, "zone_priority", lambda rem, acc: rem / acc)    # stand-in rule for this test
    lay, tt = _toy()
    draws = [np.array([0, 1, 2]), np.array([1, 0, 2])]
    res = evaluate_plans({"oracle": np.array([0.0, 1.0, 2.0]), "wrong": np.array([3.0, 0.0, 0.0])}, draws, tt, lay,
                         beds=np.array([10]), ambulances_per_base=1, on_scene_min=10, handover_min=15)
    assert all(v == 0 for d in res["oracle"]["priority"]["regret_per_draw"] for v in d.values())
    assert res["wrong"]["priority"]["regret_per_draw"][0]["untreated_24h"] > 0


def test_zone_priority_properties():
    rem = np.array([1.0, 3.0, 3.0, 0.0])
    acc = np.array([10.0, 10.0, 40.0, 1.0])
    try:
        s = dispatch.zone_priority(rem, acc)
    except NotImplementedError:
        pytest.skip("zone_priority not written yet")
    assert s.shape == (4,)
    assert s[1] > s[0]          # more expected patients, same access -> higher
    assert s[1] >= s[2]         # same demand, slower access -> not higher
    assert np.argmax(s) != 3    # a zone with nothing left never wins over zones with demand
