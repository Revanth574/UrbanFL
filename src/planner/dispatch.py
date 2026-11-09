"""
Zone visit plan and its execution under the true damage.

Places are indexed in one travel-time matrix tt (minutes, directed): zones first, then hospitals, then bases.

PLAN (from a planning input = expected demand per zone): a list of zone visits, one per expected patient
(round(sum of expected demand) visits in total). Rules:
  - "priority": greedy; each next visit goes to the zone with the highest zone_priority(remaining expected demand,
    access time), and that zone's remaining expected demand drops by 1;
  - "nearest": the same visit counts per zone, zones ordered by access time (baseline);
  - "random": the same visits in a seeded random order (baseline).
Access time = the fastest base-to-zone travel time.

EXECUTION (one patient draw, the same for every plan): ambulances start at their bases at t = 0. Each free ambulance
takes the next planned visit. If the zone still has an untreated patient it picks one up (on_scene_min), drives to the
nearest hospital with a free bed, and is free again after handover_min. If the zone is empty the trip is wasted and the
ambulance is free at the zone. No hospital bed left -> the patient stays untreated and the ambulance is free at the
zone. Execution stops when the plan is exhausted; patients never reached are untreated.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Layout:
    n_zones: int
    n_hospitals: int
    n_bases: int

    def hospital(self, k: int) -> int:
        return self.n_zones + k

    def base(self, k: int) -> int:
        return self.n_zones + self.n_hospitals + k


def access_times(tt: np.ndarray, lay: Layout) -> np.ndarray:
    """(Z,) fastest base-to-zone travel time in minutes."""
    bases = [lay.base(k) for k in range(lay.n_bases)]
    return tt[np.ix_(bases, range(lay.n_zones))].min(0)


def zone_priority(remaining: np.ndarray, access_min: np.ndarray) -> np.ndarray:
    """Score per zone for the next visit; the highest score gets it. remaining = expected patients not yet covered by
    the plan (may be fractional or <= 0), access_min = fastest base-to-zone travel time (minutes, > 0)."""
    # TODO(user): the planner's core decision rule -- see the request in the conversation.
    raise NotImplementedError


def visit_counts(expected: np.ndarray) -> np.ndarray:
    """Integer visits per zone summing to round(sum(expected)), by largest remainder (ties: lower zone id)."""
    expected = np.clip(np.asarray(expected, dtype=np.float64), 0, None)
    total = int(round(expected.sum()))
    base = np.floor(expected).astype(np.int64)
    short = total - base.sum()
    if short > 0:
        order = np.lexsort((np.arange(len(expected)), -(expected - base)))
        base[order[:short]] += 1
    elif short < 0:                                   # rounding the total down below the floors' sum
        order = np.lexsort((np.arange(len(expected)), expected - base))
        for z in order:
            if short == 0:
                break
            if base[z] > 0:
                base[z] -= 1
                short += 1
    return base


def plan_visits(expected: np.ndarray, access_min: np.ndarray, rule: str = "priority", seed: int = 0) -> list[int]:
    expected = np.clip(np.asarray(expected, dtype=np.float64), 0, None)
    counts = visit_counts(expected)
    if rule == "priority":
        remaining, order = expected.copy(), []
        for _ in range(int(counts.sum())):
            z = int(np.argmax(zone_priority(remaining, access_min)))
            order.append(z)
            remaining[z] -= 1.0
        return order
    visits = np.repeat(np.arange(len(expected)), counts)
    if rule == "nearest":
        return [int(z) for z in visits[np.argsort(access_min[visits], kind="stable")]]
    if rule == "random":
        return [int(z) for z in np.random.default_rng(seed).permutation(visits)]
    raise ValueError(f"unknown rule {rule!r}")


def execute(order: list[int], patients: np.ndarray, tt: np.ndarray, lay: Layout, beds: np.ndarray,
            ambulances_per_base: int, on_scene_min: float, handover_min: float) -> dict:
    """Simulate one plan on one patient draw. Returns treatment times (minutes) and counts."""
    left = np.asarray(patients, dtype=np.int64).copy()
    beds = np.asarray(beds, dtype=np.int64).copy()
    hospitals = np.array([lay.hospital(k) for k in range(lay.n_hospitals)])
    fleet = [(0.0, i, lay.base(i // ambulances_per_base)) for i in range(lay.n_bases * ambulances_per_base)]
    heapq.heapify(fleet)
    treated, wasted, no_bed = [], 0, 0
    for z in order:
        t, amb, loc = heapq.heappop(fleet)
        t_arr = t + tt[loc, z]
        if left[z] <= 0:
            wasted += 1
            heapq.heappush(fleet, (t_arr, amb, z))
            continue
        free = np.flatnonzero(beds > 0)
        if len(free) == 0:
            no_bed += 1
            heapq.heappush(fleet, (t_arr, amb, z))
            continue
        left[z] -= 1
        h = free[np.argmin(tt[z, hospitals[free]])]
        beds[h] -= 1
        t_treat = t_arr + on_scene_min + tt[z, hospitals[h]]
        treated.append(t_treat)
        heapq.heappush(fleet, (t_treat + handover_min, amb, int(hospitals[h])))
    return {"n_patients": int(np.sum(patients)), "treatment_min": np.sort(np.array(treated)),
            "wasted_trips": wasted, "no_bed": no_bed}


def outcomes(run: dict, horizons_h=(24, 72)) -> dict:
    """Untreated patients at each horizon, and mean / 90th-percentile time-to-treatment of those treated in it."""
    t = run["treatment_min"]
    out = {}
    for h in horizons_h:
        within = t[t <= h * 60]
        out[f"untreated_{h}h"] = int(run["n_patients"] - len(within))
        out[f"mean_ttt_{h}h_min"] = float(within.mean()) if len(within) else None
        out[f"p90_ttt_{h}h_min"] = float(np.percentile(within, 90)) if len(within) else None
    return out
