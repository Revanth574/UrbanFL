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

CLOSED LOOP (closed_loop(), rules fixed 2026-12-06 in docs/SILO3_V2_PLAN.md): no visit list; teams re-task on
continuous beliefs that become observations when a zone is visited. The open loop above is kept as an ablation.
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


def zone_priority(remaining: np.ndarray, access_min: np.ndarray, on_scene_min: float) -> np.ndarray:
    """Score per zone for the next visit; the highest score gets it (ties: lowest zone id, via np.argmax).

        score = remaining / (access_min + on_scene_min)

    i.e. expected patients covered per minute of ambulance time to reach and work the zone. on_scene_min is the
    labelled assumption (Assumptions.on_scene_min, in the x0.5 / x2 grid); it also keeps the score finite for a zone
    right next to a base. Zones with nothing left (remaining <= 0) or unreachable ones (access inf / NaN, e.g. after
    road closures) get -inf, so they never win."""
    remaining = np.asarray(remaining, dtype=np.float64)
    access_min = np.asarray(access_min, dtype=np.float64)
    score = np.full(remaining.shape, -np.inf)
    ok = (remaining > 0) & np.isfinite(access_min)
    score[ok] = remaining[ok] / (access_min[ok] + on_scene_min)
    return score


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


def plan_visits(expected: np.ndarray, access_min: np.ndarray, rule: str = "priority", seed: int = 0,
                on_scene_min: float = 0.0) -> list[int]:
    expected = np.clip(np.asarray(expected, dtype=np.float64), 0, None)
    counts = visit_counts(expected)
    if rule == "priority":
        remaining, order = expected.copy(), []
        for _ in range(int(counts.sum())):
            score = zone_priority(remaining, access_min, on_scene_min)
            z = int(np.argmax(score))
            if not np.isfinite(score[z]):          # nothing reachable is left to cover
                break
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
            fleet_size: int, on_scene_min: float, handover_min: float) -> dict:
    """Simulate one plan on one patient draw. Ambulance i starts at base i mod n_bases (round robin). Returns
    treatment times (minutes), counts and first-visit times per zone."""
    left = np.asarray(patients, dtype=np.int64).copy()
    beds = np.asarray(beds, dtype=np.int64).copy()
    hospitals = np.array([lay.hospital(k) for k in range(lay.n_hospitals)])
    fleet = [(0.0, i, lay.base(i % lay.n_bases)) for i in range(fleet_size)]
    heapq.heapify(fleet)
    treated, wasted, no_bed, unreachable = [], 0, 0, 0
    first_visit = np.full(lay.n_zones, np.inf)            # first ambulance arrival per zone (minutes)
    for z in order:
        t, amb, loc = heapq.heappop(fleet)
        if not np.isfinite(tt[loc, z]):                   # cut off from this ambulance: skip, ambulance stays free
            unreachable += 1
            heapq.heappush(fleet, (t, amb, loc))
            continue
        t_arr = t + tt[loc, z]
        first_visit[z] = min(first_visit[z], t_arr)
        if left[z] <= 0:
            wasted += 1
            heapq.heappush(fleet, (t_arr, amb, z))
            continue
        free = np.flatnonzero((beds > 0) & np.isfinite(tt[z, hospitals]))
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
            "wasted_trips": wasted, "no_bed": no_bed, "unreachable_visits": unreachable,
            "first_visit_min": first_visit, "zones_with_demand": np.flatnonzero(np.asarray(patients) > 0)}


ARRIVE, FREE = 0, 1                       # event kinds; at equal times arrivals (new information) come first


def cut_off_zones(tt: np.ndarray, lay: Layout) -> np.ndarray:
    """(Z,) bool: the zone is unreachable from every base and hospital, or no hospital is reachable from it. On the
    true graph its patients cannot be treated by any input; on an input's believed graph the closed loop never sends a
    team there."""
    nz = lay.n_zones
    origins = np.arange(nz, nz + lay.n_hospitals + lay.n_bases)
    hosp = np.arange(nz, nz + lay.n_hospitals)
    to_zone = np.isfinite(tt[np.ix_(origins, np.arange(nz))]).any(0)
    to_hosp = np.isfinite(tt[np.ix_(np.arange(nz), hosp)]).any(1)
    return ~(to_zone & to_hosp)


def closed_loop(expected: np.ndarray, patients: np.ndarray, tt: np.ndarray, tt_belief: np.ndarray, lay: Layout,
                beds: np.ndarray, fleet_size: int, on_scene_min: float, handover_min: float,
                horizon_min: float = 72 * 60, sweep: bool = False) -> dict:
    """Closed-loop dispatch on one patient draw (rules: docs/SILO3_V2_PLAN.md, 'Closed-loop dispatch', 2026-12-06).

    Beliefs are the input's continuous expected demand per zone (no rounding, no visit count). A free team takes the
    zone with the highest  remaining belief / (believed minutes from its place + on_scene_min);  remaining belief =
    (observed untreated count if the zone was visited, else expected demand) - teams already heading there. On arrival
    the zone's true patients are revealed and one is handled by the existing rules (nearest hospital with a free bed
    on the TRUE graph, handover); other zones are not updated. Travel always on the true graph (tt). A zone unreachable
    on the true graph from the team's place, or with no reachable free bed, is dropped. Teams stop when no zone has a
    remaining belief > 0 or at the horizon. Returns the same fields as execute() plus n_dispatches.

    sweep=True: the sweep-fallback ABLATION (post-hoc, pre-registered 2026-12-09; the rule above stays primary). When
    every remaining zone the input believes reachable has zero belief, an idle team goes to the nearest (believed
    minutes) unvisited zone that no team is heading to; on arrival its patients are revealed as usual. Zones the input
    believes are cut off are not swept."""
    nz = lay.n_zones
    exp = np.clip(np.asarray(expected, dtype=np.float64), 0, None)
    left = np.asarray(patients, dtype=np.int64).copy()
    beds = np.asarray(beds, dtype=np.int64).copy()
    hospitals = np.array([lay.hospital(k) for k in range(lay.n_hospitals)])
    visited = np.zeros(nz, bool)
    dropped = np.zeros(nz, bool)
    enroute = np.zeros(nz, np.int64)
    first_visit = np.full(nz, np.inf)
    treated, wasted, no_bed, unreachable, dispatches = [], 0, 0, 0, 0
    events = [(0.0, FREE, i, lay.base(i % lay.n_bases)) for i in range(fleet_size)]
    heapq.heapify(events)
    while events:
        t, kind, amb, where = heapq.heappop(events)
        if kind == ARRIVE:
            z = where
            enroute[z] -= 1
            visited[z] = True
            first_visit[z] = min(first_visit[z], t)
            if left[z] <= 0:
                wasted += 1
                heapq.heappush(events, (t, FREE, amb, z))
                continue
            free = np.flatnonzero((beds > 0) & np.isfinite(tt[z, hospitals]))
            if len(free) == 0:
                no_bed += 1
                dropped[z] = True
                heapq.heappush(events, (t, FREE, amb, z))
                continue
            left[z] -= 1
            h = free[np.argmin(tt[z, hospitals[free]])]
            beds[h] -= 1
            t_treat = t + on_scene_min + tt[z, hospitals[h]]
            treated.append(t_treat)
            heapq.heappush(events, (t_treat + handover_min, FREE, amb, int(hospitals[h])))
            continue
        if t >= horizon_min:                                    # FREE after the horizon: nothing more counts
            continue
        loc = where
        while True:
            remaining = np.where(visited, left, exp) - enroute
            remaining[dropped] = 0.0
            score = zone_priority(remaining, tt_belief[loc, :nz], on_scene_min)
            z = int(np.argmax(score))
            if not np.isfinite(score[z]):                       # nothing believed left anywhere reachable
                if not sweep:
                    break                                       # primary rule: stop
                tb = tt_belief[loc, :nz]
                cand = ~visited & ~dropped & (enroute == 0) & np.isfinite(tb)
                if not cand.any():
                    break
                z = int(np.flatnonzero(cand)[np.argmin(tb[cand])])     # nearest first; ties: lowest zone id
            if not np.isfinite(tt[loc, z]):                     # cut off on the true graph: drop the zone, choose again
                unreachable += 1
                dropped[z] = True
                continue
            enroute[z] += 1
            dispatches += 1
            heapq.heappush(events, (t + tt[loc, z], ARRIVE, amb, z))
            break
    return {"n_patients": int(np.sum(patients)), "treatment_min": np.sort(np.array(treated)),
            "wasted_trips": wasted, "no_bed": no_bed, "unreachable_visits": unreachable, "n_dispatches": dispatches,
            "first_visit_min": first_visit, "zones_with_demand": np.flatnonzero(np.asarray(patients) > 0),
            "never_picked_up_by_zone": left}


def equity(run: dict, horizon_h: float | None = None) -> dict:
    """Over zones with demand in this draw (>= 1 true patient): the longest wait until the first ambulance arrives,
    over those visited (within the horizon if given), the number never visited, and the share visited at least
    once. An unvisited zone's wait is unbounded, so it is counted, not folded into the maximum."""
    fv = run["first_visit_min"][run["zones_with_demand"]]
    limit = np.inf if horizon_h is None else horizon_h * 60
    visited = fv[np.isfinite(fv) & (fv <= limit)]
    n = len(fv)
    sfx = "" if horizon_h is None else f"_{horizon_h:g}h"
    return {f"zones_with_demand": int(n),
            f"max_first_visit_min{sfx}": float(visited.max()) if len(visited) else None,
            f"demand_zones_unvisited{sfx}": int(n - len(visited)),
            f"share_demand_zones_visited{sfx}": len(visited) / n if n else None}


def outcomes(run: dict, horizons_h=(24, 72)) -> dict:
    """Untreated patients at each horizon, mean / 90th-percentile time-to-treatment of those treated in it, and the
    equity measures (whole plan and per horizon)."""
    t = run["treatment_min"]
    out = {}
    for h in horizons_h:
        within = t[t <= h * 60]
        out[f"untreated_{h}h"] = int(run["n_patients"] - len(within))
        # over treated patients only: treating fewer patients can LOWER it (survivor bias), so it is not a primary
        # regret outcome; the restricted mean below counts every untreated patient at the horizon
        out[f"mean_ttt_{h}h_min"] = float(within.mean()) if len(within) else None
        n = run["n_patients"]
        out[f"mean_ttt_all_{h}h_min"] = (float(within.sum() + (n - len(within)) * h * 60) / n) if n else None
        out[f"p90_ttt_{h}h_min"] = float(np.percentile(within, 90)) if len(within) else None
        out.update(equity(run, h))
    out.update(equity(run))
    return out
