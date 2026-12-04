"""Planner core on synthetic inputs: assumptions grid, demand, zones, visit plans, dispatch execution, regret."""

import numpy as np
import pytest

from src.planner import dispatch
from src.planner.assumptions import SENSITIVE, SOURCES, Assumptions, as_record, fleet_size, scaled, sensitivity_grid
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
    assert scaled(a, "ambulances_per_base", 0.5).ambulances_per_base == pytest.approx(0.515)
    assert fleet_size(10, 0.515) == 5 and fleet_size(10, 2.06) == 21 and fleet_size(1, 0.1) == 1
    assert scaled(a, "beds_default", 0.5).beds_default == 25
    assert scaled(a, "p_assist", 2.0).p_assist == (0.0, 0.04, 0.4, 1.0)      # clipped at 1
    rec = as_record(a)["parameters"]
    assert set(rec) == set(SENSITIVE) and set(SOURCES) == set(SENSITIVE)
    assert all(r["status"] in ("sourced", "reported", "assumption") for r in rec.values())
    assert all(r["source"] for r in rec.values() if r["status"] != "assumption")
    assert rec["on_scene_min"]["value"] == 15.5 and rec["on_scene_min"]["status"] == "sourced"


def test_hazus_ambulance_rates_from_the_extracted_table():
    from src.planner.demand import hazus_rates
    r = hazus_rates("URML")
    # severities 2 + 3 (% -> fraction): slight 0; extensive 0.2 + 0.002; complete = 15% collapse x (20 + 5)
    # + 85% x (2 + 0.02)  (Hazus 6.1 Tables 12-3..12-8)
    np.testing.assert_allclose(r, [0.0, 0.0, 0.00202, 0.15 * 0.25 + 0.85 * 0.0202])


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
    run = execute([0, 1, 2], patients, tt, lay, beds=np.array([5]), fleet_size=1, on_scene_min=10,
                  handover_min=15)
    # zone 0 empty: wasted, free at zone 0 at t=1. zone 1: 1+4 arrive, +10 scene, +5 to hospital = 20; free 35.
    # zone 2: 35+20 = 55 arrive, +10, +20 = 85.
    np.testing.assert_allclose(run["treatment_min"], [20, 85])
    assert run["wasted_trips"] == 1 and run["no_bed"] == 0
    full = execute([1, 2], patients, tt, lay, beds=np.array([1]), fleet_size=1, on_scene_min=10,
                   handover_min=15)
    assert len(full["treatment_min"]) == 1 and full["no_bed"] == 1
    o = outcomes(run, horizons_h=(1, 24))
    assert o["untreated_1h"] == 1 and o["untreated_24h"] == 0 and o["mean_ttt_24h_min"] == pytest.approx(52.5)
    # restricted mean: the patient treated at 85 min is untreated at 1 h and counted at 60 min
    assert o["mean_ttt_all_1h_min"] == pytest.approx((20 + 60) / 2) and o["mean_ttt_all_24h_min"] == pytest.approx(52.5)
    # survivor bias of the treated-only mean: treating fewer patients lowers it, the restricted mean does not
    few = execute([1], patients, tt, lay, beds=np.array([5]), fleet_size=1, on_scene_min=10, handover_min=15)
    of = outcomes(few, horizons_h=(24,))
    assert of["mean_ttt_24h_min"] < o["mean_ttt_24h_min"] and of["mean_ttt_all_24h_min"] > o["mean_ttt_all_24h_min"]


def test_regret_is_zero_for_the_oracle_and_paired():
    lay, tt = _toy()
    draws = [np.array([0, 1, 2]), np.array([1, 0, 2])]
    res = evaluate_plans({"oracle": np.array([0.0, 1.0, 2.0]), "wrong": np.array([3.0, 0.0, 0.0])}, draws, tt, lay,
                         beds=np.array([10]), fleet_size=1, on_scene_min=10, handover_min=15)
    assert all(v == 0 for d in res["oracle"]["priority"]["regret_per_draw"] for v in d.values())
    assert res["wrong"]["priority"]["regret_per_draw"][0]["untreated_24h"] > 0
    eq = res["oracle"]["priority"]["equity_per_draw"][0]
    assert eq["zones_with_demand"] == 2 and eq["share_demand_zones_visited"] == 1.0
    assert res["wrong"]["priority"]["equity_per_draw"][0]["share_demand_zones_visited"] == 0.0


def test_plans_use_believed_roads_but_execute_on_true_roads():
    lay = Layout(2, 1, 1)
    pos = np.array([5.0, 6.0, 0.0, 0.0])
    tt = np.abs(pos[:, None] - pos[None, :])
    believed = tt.copy()
    believed[:, 0] = believed[0, :] = np.inf                   # believes zone 0 is cut off
    draws = [np.array([1, 1])]
    res = evaluate_plans({"oracle": np.array([1.0, 1.0]), "m": np.array([1.0, 1.0])}, draws, tt, lay,
                         beds=np.array([5]), fleet_size=1, on_scene_min=10, handover_min=15, rules=("priority",),
                         tt_plan={"m": believed, "oracle": believed})
    assert res["oracle"]["priority"]["n_visits"] == 2           # the oracle ignores any believed matrix
    assert res["m"]["priority"]["n_visits"] == 1                 # zone 0 never planned: believed unreachable
    assert res["m"]["priority"]["per_draw"][0]["untreated_72h"] == 1
    assert res["m"]["priority"]["regret_per_draw"][0]["untreated_72h"] == 1


def test_zone_priority_properties():
    rem = np.array([1.0, 3.0, 3.0, 0.0, 5.0, 5.0])
    acc = np.array([10.0, 10.0, 40.0, 1.0, np.inf, np.nan])
    s = dispatch.zone_priority(rem, acc, on_scene_min=10.0)
    assert s.shape == (6,)
    assert s[1] > s[0]          # more expected patients, same access -> higher
    assert s[1] >= s[2]         # same demand, slower access -> not higher
    assert np.argmax(s) != 3    # a zone with nothing left never wins over zones with demand
    assert s[3] == s[4] == s[5] == -np.inf          # empty, unreachable (inf) and unknown (NaN) access
    assert s[1] == pytest.approx(3 / 20) and s[2] == pytest.approx(3 / 50)
    assert dispatch.zone_priority(np.array([0.0, 0.0]), np.array([1.0, 1.0]), 10.0).max() == -np.inf


def test_priority_ties_go_to_the_lowest_zone_id_and_unreachable_zones_are_never_planned():
    acc = np.array([5.0, 5.0, np.inf])
    assert plan_visits(np.array([1.0, 1.0, 1.0]), acc, "priority", on_scene_min=10) == [0, 1]
    # the on-scene term damps the pull of a zone right next to a base
    near_far = np.array([1.0, 30.0])
    assert plan_visits(np.array([1.0, 2.0]), near_far, "priority", on_scene_min=0)[0] == 0      # 1/1 > 2/30
    assert plan_visits(np.array([1.0, 2.0]), near_far, "priority", on_scene_min=60)[0] == 1     # 1/61 < 2/90


def test_unreachable_visits_are_skipped_without_using_the_ambulance():
    lay, tt = _toy()
    tt = tt.copy()
    tt[:, 2] = np.inf                                 # zone 2 cut off
    run = execute([2, 1], np.array([0, 1, 1]), tt, lay, beds=np.array([5]), fleet_size=1, on_scene_min=10,
                  handover_min=15)
    assert run["unreachable_visits"] == 1
    np.testing.assert_allclose(run["treatment_min"], [20])          # zone 1 served as if zone 2 were not planned
    o = outcomes(run)
    assert o["zones_with_demand"] == 2 and o["demand_zones_unvisited"] == 1
    assert o["share_demand_zones_visited"] == 0.5 and o["max_first_visit_min"] == pytest.approx(5)


def test_ratio_starvation_shows_in_the_equity_measures():
    # zone 0 near with a lot of demand, zone 1 far with little: with one ambulance the far zone waits for all of
    # zone 0's visits, and within a short horizon it is never reached.
    lay = Layout(2, 1, 1)
    pos = np.array([2.0, 60.0, 0.0, 0.0])
    tt = np.abs(pos[:, None] - pos[None, :])
    order = plan_visits(np.array([6.0, 1.0]), access_times(tt, lay), "priority", on_scene_min=10)
    assert order == [0] * 6 + [1]
    o = outcomes(execute(order, np.array([6, 1]), tt, lay, beds=np.array([10]), fleet_size=1,
                         on_scene_min=10, handover_min=15), horizons_h=(1, 24))
    assert o["share_demand_zones_visited_1h"] == 0.5 and o["demand_zones_unvisited_1h"] == 1
    assert o["share_demand_zones_visited"] == 1.0 and o["max_first_visit_min"] > 5 * 60 / 2.5   # > 2 h wait
