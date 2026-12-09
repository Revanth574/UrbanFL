"""
Decision regret: outcome(plan from a method's input, executed under the true damage) - outcome(oracle plan, same
draw). The oracle plans from the true damage states. Open-loop rules (priority / nearest / random) are measured
against the open-loop oracle priority plan; each closed-loop rule ("closed", and the "closed_sweep" ablation) against
the oracle under the same rule. Every plan is executed on the same seeded patient draws, so the comparison is paired.
Lower is better for all outcomes, so positive regret = worse than the oracle. Regret is a plain difference: it can be
negative (the oracle uses the same greedy rule and is not an optimum) and it is never clipped.
"""

from __future__ import annotations

import numpy as np

from src.planner.dispatch import Layout, access_times, closed_loop, execute, outcomes, plan_visits

CLOSED = "closed"                        # the closed-loop rule (primary); regret against the closed-loop oracle
SWEEP = "closed_sweep"                   # post-hoc ablation (2026-12-09): closed loop + sweep fallback
CLOSED_RULES = (CLOSED, SWEEP)

REGRET_KEYS = ("untreated_24h", "untreated_72h", "mean_ttt_all_24h_min", "mean_ttt_all_72h_min",
               "mean_ttt_24h_min", "mean_ttt_72h_min",   # these two: over treated patients only (survivor bias)
               "untreated_reachable_24h", "untreated_reachable_72h")
# Reported next to regret for every plan (per draw), not differenced: the ratio rule's starvation trade-off.
EQUITY_KEYS = ("zones_with_demand", "max_first_visit_min", "demand_zones_unvisited", "share_demand_zones_visited",
               "max_first_visit_min_72h", "share_demand_zones_visited_72h")


def evaluate_plans(expected_by_input: dict[str, np.ndarray], patient_draws: list[np.ndarray], tt: np.ndarray,
                   lay: Layout, beds: np.ndarray, fleet_size: int, on_scene_min: float,
                   handover_min: float, rules=("priority", "nearest", "random"), seed: int = 0,
                   tt_plan: dict[str, np.ndarray] | None = None, true_cut_off: np.ndarray | None = None) -> dict:
    """{input: {rule: {"per_draw": [outcomes], "regret_per_draw": [...]}}}. expected_by_input must contain "oracle"
    (expected demand per zone from the true damage states); its "priority" plan is the reference.
    tt = TRUE travel times (execution). tt_plan[input] = the travel times that input BELIEVES (its own damage on the
    roads), used only to build its plan; missing -> the true ones (the oracle always plans on the truth).
    true_cut_off (Z,) bool: zones cut off on the true graph. Their patients ("unreachable_patients", the same for every
    input on a draw) cannot be treated; untreated_reachable_<h> = untreated_<h> - unreachable_patients."""
    if "oracle" not in expected_by_input:
        raise ValueError("expected_by_input needs an 'oracle' entry")
    tt_plan = tt_plan or {}
    cut = np.zeros(lay.n_zones, bool) if true_cut_off is None else np.asarray(true_cut_off, bool)
    unreach = [int(np.asarray(p)[cut].sum()) for p in patient_draws]

    def with_split(o: dict, u: int) -> dict:
        return {**o, "unreachable_patients": u, "untreated_reachable_24h": o["untreated_24h"] - u,
                "untreated_reachable_72h": o["untreated_72h"] - u}

    res = {}
    keep = ("wasted_trips", "no_bed", "unreachable_visits", "n_patients")
    for name, exp in expected_by_input.items():
        believed = tt_plan.get(name, tt) if name != "oracle" else tt
        acc = access_times(believed, lay)
        res[name] = {}
        for rule in rules:
            if rule in CLOSED_RULES:           # closed loop: re-tasking on revealed patients (docs/SILO3_V2_PLAN.md)
                runs = [closed_loop(exp, p, tt, believed, lay, beds, fleet_size, on_scene_min, handover_min,
                                    sweep=(rule == SWEEP)) for p in patient_draws]
                res[name][rule] = {"n_visits": float(np.mean([r["n_dispatches"] for r in runs])),
                                   "per_draw": [with_split({**outcomes(r), **{k: r[k] for k in keep}}, u)
                                                for r, u in zip(runs, unreach)]}
                continue
            order = plan_visits(exp, acc, rule, seed, on_scene_min)
            res[name][rule] = {"n_visits": len(order), "per_draw": [
                with_split({**outcomes(r := execute(order, p, tt, lay, beds, fleet_size, on_scene_min, handover_min)),
                            **{k: r[k] for k in keep}}, u)
                for p, u in zip(patient_draws, unreach)]}
    for name in res:
        for rule in res[name]:
            ref = res["oracle"][rule if rule in CLOSED_RULES else "priority"]["per_draw"]   # same-loop oracle
            res[name][rule]["regret_per_draw"] = [
                {k: (d[k] - o[k]) if d[k] is not None and o[k] is not None else None for k in REGRET_KEYS}
                for d, o in zip(res[name][rule]["per_draw"], ref)]
            res[name][rule]["equity_per_draw"] = [{k: d[k] for k in EQUITY_KEYS} for d in res[name][rule]["per_draw"]]
    return res
