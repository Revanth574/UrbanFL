"""
Decision regret: outcome(plan from a method's input, executed under the true damage) - outcome(oracle plan, same
draw). The oracle plans from the true damage states. Every plan is executed on the same seeded patient draws, so the
comparison is paired. Lower is better for all outcomes, so positive regret = worse than the oracle.
"""

from __future__ import annotations

import numpy as np

from src.planner.dispatch import Layout, access_times, execute, outcomes, plan_visits

REGRET_KEYS = ("untreated_24h", "untreated_72h", "mean_ttt_24h_min", "mean_ttt_72h_min")
# Reported next to regret for every plan (per draw), not differenced: the ratio rule's starvation trade-off.
EQUITY_KEYS = ("zones_with_demand", "max_first_visit_min", "demand_zones_unvisited", "share_demand_zones_visited",
               "max_first_visit_min_72h", "share_demand_zones_visited_72h")


def evaluate_plans(expected_by_input: dict[str, np.ndarray], patient_draws: list[np.ndarray], tt: np.ndarray,
                   lay: Layout, beds: np.ndarray, fleet_size: int, on_scene_min: float,
                   handover_min: float, rules=("priority", "nearest", "random"), seed: int = 0) -> dict:
    """{input: {rule: {"per_draw": [outcomes], "regret_per_draw": [...]}}}. expected_by_input must contain "oracle"
    (expected demand per zone from the true damage states); its "priority" plan is the reference."""
    if "oracle" not in expected_by_input:
        raise ValueError("expected_by_input needs an 'oracle' entry")
    acc = access_times(tt, lay)
    res = {}
    for name, exp in expected_by_input.items():
        res[name] = {}
        for rule in rules:
            order = plan_visits(exp, acc, rule, seed, on_scene_min)
            res[name][rule] = {"n_visits": len(order), "per_draw": [
                {**outcomes(r := execute(order, p, tt, lay, beds, fleet_size, on_scene_min, handover_min)),
                 **{k: r[k] for k in ("wasted_trips", "no_bed", "unreachable_visits", "n_patients")}}
                for p in patient_draws]}
    ref = res["oracle"]["priority"]["per_draw"]
    for name in res:
        for rule in res[name]:
            res[name][rule]["regret_per_draw"] = [
                {k: (d[k] - o[k]) if d[k] is not None and o[k] is not None else None for k in REGRET_KEYS}
                for d, o in zip(res[name][rule]["per_draw"], ref)]
            res[name][rule]["equity_per_draw"] = [{k: d[k] for k in EQUITY_KEYS} for d in res[name][rule]["per_draw"]]
    return res
