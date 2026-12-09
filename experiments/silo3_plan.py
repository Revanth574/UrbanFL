"""
Silo 3 end-to-end planner run for one event (first: palu-tsunami). Model fixed in docs/SILO3_V2_PLAN.md before any
comparison with damage.

Per split seed (its test-pair buildings) and per sensitivity variant:
  1. occupants (GHS-POP by footprint area, or the household-size variant) and Hazus ambulance-demand rates;
  2. planning zones (square grid), hospitals (cleaned OSM; also the ambulance bases), fleet, available beds;
  3. TRUE road state from the true damage (execution); each input's BELIEVED road state from its own damage beliefs
     (planning); travel matrices on the largest strongly connected component;
  4. inputs: oracle (true damage, all buildings), each Silo 2 method (its probabilities, detected buildings only),
     the hazard-only prior (Option A + Lahcene by default);
  5. N_DRAWS seeded patient draws from the TRUE damage of ALL buildings (simulated); open-loop plans by priority /
     nearest-first / random, and the closed loop (re-tasking on revealed patients); regret against the same-loop oracle
     on the same draw; equity measures.
Conclusions are reported only where their sign holds across every variant (docs/SILO3_V2_PLAN.md).

    python -m experiments.silo3_plan --event palu-tsunami      -> results/silo3_plan/<event>/e2e/metrics.json
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace

import numpy as np

from src.fl.utils import (RESULTS_DIR, add_threads_arg, apply_threads, require_clean_tree, require_dedicated_worktree,
                          write_metrics)
from src.planner import facilities as F
from src.planner import hazard as Z
from src.planner import occupancy as O
from src.planner import roads as R
from src.planner.assumptions import SENSITIVE, Assumptions, as_record, fleet_size, scaled
from src.planner.demand import by_zone, grid_zones, hazus_rates, one_hot, realise_patients
from src.planner.dispatch import Layout
from src.planner.region import METHODS, load_region
from src.planner.regret import CLOSED, EQUITY_KEYS, REGRET_KEYS, evaluate_plans

SEEDS = (0, 1, 2)
N_DRAWS = 200                              # same draws for every input and both loops (decision of 2026-12-06)
RULES = ("priority", "nearest", "random", CLOSED)
LOOPS = ("priority", CLOSED)                # open loop (ablation) and closed loop, each against its own oracle
FAR_FACILITY_M = 500.0
INPUTS = ("oracle", *METHODS, "hazard")
OUTCOME_KEYS = ("untreated_24h", "untreated_72h", "mean_ttt_all_24h_min", "mean_ttt_all_72h_min",
                "mean_ttt_24h_min", "mean_ttt_72h_min", "p90_ttt_24h_min", "wasted_trips", "no_bed",
                "unreachable_visits", "n_patients")
COMPARISONS = [("fedavg", "local_only"), ("fedavg", "centralized"), ("fedavg_ft", "local_only"),
               ("fedavg_ft", "centralized"), ("fedavg_ft", "fedavg"), ("local_only", "centralized")] + \
              [(m, "hazard") for m in METHODS]
# primary regret outcomes: untreated patients, and the mean time to treatment over ALL patients with every untreated
# patient counted at the horizon (restricted mean). The mean over treated patients only is reported, not primary.
PRIMARY = ("untreated_24h", "untreated_72h", "mean_ttt_all_24h_min", "mean_ttt_all_72h_min")
SKIP_SENSITIVE = {"p_assist"}            # hurricane-only parameter


class Context:
    """Everything that does not depend on the sensitivity variant, per seed."""

    def __init__(self, event: str, seed: int):
        self.region = load_region(event, seed)
        reg = self.region
        self.occ_ghs, self.occ_info = O.region_occupants(event, list(zip(reg.pair_id, reg.uid)))
        self.occ_hh, self.occ_hh_info = household_occupants(reg)
        self.net = R.load_graphml(O.EXT / "osm" / f"{event}_drive_planner.graphml", reg.crs, "ID")
        self.lscc = largest_scc(self.net)
        self.hosp = F.load_osm(O.EXT / "osm" / f"{event}_facilities_25km.geojson", reg.crs, beds_default=50)
        self.hosp_nodes, hd = snap(self.net, self.lscc, self.hosp.xy)
        self.far_facilities = [{"name": n, "distance_m": float(d)} for n, d in zip(self.hosp.name, hd)
                               if d > FAR_FACILITY_M]
        run = Z.load_runups(O.EXT / "noaa_ncei_runups", reg.crs)
        import geopandas as gpd
        coast = gpd.read_file(O.EXT / "osm" / f"{event}_coastline.geojson").to_crs(reg.crs)
        self.d_coast = Z.coast_distance(coast.geometry, reg.xy)
        self.H = Z.idw(run["xy"], run["height"], reg.xy)
        L = Z.idw(run["xy"], run["horiz"], reg.xy)
        self.L_fallback = float(np.nanmedian(run["horiz"]))
        self.L = np.where(np.isfinite(L), L, self.L_fallback)
        self.runups = {"records": run["n"], "with_height": int(np.isfinite(run["height"]).sum()),
                       "with_horizontal_inundation": int(np.isfinite(run["horiz"]).sum()),
                       "L_fallback_median_m": self.L_fallback,
                       "buildings_with_runup_within_5km": int(np.isfinite(self.H).sum())}


def household_occupants(reg) -> tuple[np.ndarray, dict]:
    """Variant: BPS kecamatan persons per household x 1 household per building (city value outside the kecamatan).
    Kecamatan polygons come from O.load_kecamatan (documented OSM name corrections applied). Also returns the
    variant's inputs: buildings and persons per household per kecamatan."""
    import geopandas as gpd
    with open(O.EXT / "bps_palu" / "bps_palu_2019_table_3_1_4_households_2018.csv", encoding="utf-8") as f:
        hh = {r["kecamatan"]: float(r["persons_per_household"])
              for r in csv.DictReader(line for line in f if not line.startswith("#"))}
    pts = gpd.GeoSeries(gpd.points_from_xy(reg.lonlat[:, 0], reg.lonlat[:, 1]), crs="EPSG:4326")
    out = np.full(reg.n, hh["Kota Palu (total)"])
    assigned = np.zeros(reg.n, bool)
    info = {}
    for k in O.load_kecamatan(reg.event):
        if k["name"] in hh:
            inside = pts.within(k["geometry"]).to_numpy()
            out[inside] = hh[k["name"]]
            assigned |= inside
            info[k["name"]] = {"buildings": int(inside.sum()), "persons_per_household": hh[k["name"]],
                               "osm_name": k["osm_name"], "relabelled": k["corrected"]}
    info["outside_kecamatan_city_value"] = {"buildings": int((~assigned).sum()),
                                            "persons_per_household": hh["Kota Palu (total)"]}
    return out, info


def largest_scc(net) -> np.ndarray:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    G = csr_matrix((np.ones(len(net.u)), (net.u, net.v)), shape=(net.n_nodes, net.n_nodes))
    _, lab = connected_components(G, directed=True, connection="strong")
    return np.flatnonzero(lab == np.bincount(lab).argmax())


def snap(net, nodes_ok: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree
    d, i = cKDTree(net.node_xy[nodes_ok]).query(np.asarray(xy, float), k=1)
    return nodes_ok[i], d


def road_beliefs(ctx, probs: np.ndarray, a: Assumptions) -> np.ndarray:
    imp, clo = R.damage_flags(ctx.net, ctx.region.xy, probs[:, 2] + probs[:, 3], probs[:, 3], a.impair_radius_m,
                              a.closure_radius_m)
    return R.edge_minutes(ctx.net, a.speed_factor, a.impair_factor, imp, clo)


def setup_seed(ctx: Context, a: Assumptions, occupancy: str = "ghs", option: str = "A",
               curve: str = "lahcene") -> dict:
    """Everything run_seed evaluates, for one seed and one variant: zones, layout, beds, fleet, true and believed
    travel times, each input's beliefs and expected demand per zone, and the seeded patient draws."""
    reg = ctx.region
    occ = (ctx.occ_ghs if occupancy == "ghs" else ctx.occ_hh) * a.occupancy_factor
    rate = hazus_rates("URML") * a.casualty_rate_factor
    zone, cent = grid_zones(reg.xy, a.zone_cell_m)
    nz = len(cent)
    zone_nodes, _ = snap(ctx.net, ctx.lscc, cent)
    nh = len(ctx.hosp_nodes)
    lay = Layout(nz, nh, nh)                                      # bases = the hospitals (assumption)
    places = np.concatenate([zone_nodes, ctx.hosp_nodes, ctx.hosp_nodes])
    beds_raw = np.array([b if s.startswith("osm") else a.beds_default for b, s in zip(ctx.hosp.beds, ctx.hosp.beds_source)])
    beds = np.maximum(1, np.round(beds_raw * a.bed_fraction)).astype(np.int64)
    fleet = fleet_size(nh, a.ambulances_per_base)

    truth = one_hot(reg.state)
    tt_true = R.travel_matrix(ctx.net, road_beliefs(ctx, truth, a), places)
    depth = Z.flow_depth(ctx.H, ctx.L, ctx.d_coast, option, a.inundation_distance_factor)
    hz = Z.state_probs(depth, curve)
    beliefs = {"oracle": (truth, np.ones(reg.n, bool)), "hazard": (hz, np.ones(reg.n, bool))}
    for m in METHODS:
        det = reg.detected[m]
        beliefs[m] = (np.where(det[:, None], reg.probs[m], np.array([1.0, 0, 0, 0])), det)
    expected, tt_plan = {}, {}
    for name, (p, det) in beliefs.items():
        expected[name] = by_zone(occ * (p @ rate) * det, zone, nz)
        if name != "oracle":
            tt_plan[name] = R.travel_matrix(ctx.net, road_beliefs(ctx, p, a), places)
    draws = [by_zone(realise_patients(reg.state, occ, rate, seed=10_000 * reg.seed + d).astype(float), zone, nz)
             .round().astype(np.int64) for d in range(N_DRAWS)]
    return {"occ": occ, "rate": rate, "zone": zone, "nz": nz, "lay": lay, "beds": beds, "fleet": fleet,
            "truth": truth, "tt_true": tt_true, "depth": depth, "hz": hz, "beliefs": beliefs, "expected": expected,
            "tt_plan": tt_plan, "draws": draws}


def run_seed(ctx: Context, a: Assumptions, occupancy: str = "ghs", option: str = "A", curve: str = "lahcene") -> dict:
    reg = ctx.region
    S = setup_seed(ctx, a, occupancy, option, curve)
    nz, lay, beds, fleet, tt_true, depth, hz = (S[k] for k in ("nz", "lay", "beds", "fleet", "tt_true", "depth", "hz"))
    expected, draws = S["expected"], S["draws"]
    res = evaluate_plans(expected, draws, tt_true, lay, beds, fleet, a.on_scene_min, a.handover_min, RULES,
                         seed=reg.seed, tt_plan=S["tt_plan"])
    summ = {}
    for name in INPUTS:
        summ[name] = {}
        for rule in RULES:
            r = res[name][rule]
            mean = lambda rows, k: (float(np.mean(v)) if (v := [x[k] for x in rows if x[k] is not None]) else None)  # noqa: E731
            summ[name][rule] = {"n_visits": r["n_visits"],
                                "outcomes": {k: mean(r["per_draw"], k) for k in OUTCOME_KEYS},
                                "regret": {k: mean(r["regret_per_draw"], k) for k in REGRET_KEYS},
                                "equity": {k: mean(r["equity_per_draw"], k) for k in EQUITY_KEYS},
                                "regret_per_draw": {k: [x[k] for x in r["regret_per_draw"]] for k in PRIMARY}}
    md_true = np.isin(reg.state, (2, 3))
    wet = depth > 0
    hazard_stats = {"share_buildings_depth_gt0": float(wet.mean()),
                    "share_major_destroyed_depth_gt0": float(wet[md_true].mean()) if md_true.any() else None,
                    "share_no_damage_depth_gt0": float(wet[reg.state == 0].mean()) if (reg.state == 0).any() else None,
                    "major_destroyed_mean_p_md_prior": float((hz[md_true, 2] + hz[md_true, 3]).mean()) if md_true.any() else None,
                    "no_damage_mean_p_md_prior": float((hz[reg.state == 0, 2] + hz[reg.state == 0, 3]).mean())}
    return {"zones": nz, "hazard_stats": hazard_stats, "fleet": fleet, "beds_total": int(beds.sum()), "hospitals": nh,
            "unreachable_place_pairs_true": int(np.isinf(tt_true).sum()),
            "expected_demand_total": {k: float(v.sum()) for k, v in expected.items()},
            "realised_patients_mean": float(np.mean([d.sum() for d in draws])),
            "hazard_prior_auc_major_destroyed": Z.auc(hz[:, 2] + hz[:, 3], md_true),
            "hazard_buildings_with_depth_gt0": int((depth > 0).sum()), "results": summ}


def region_stats(ctx: Context) -> dict:
    """Per-seed description of the region (decision of 2026-12-06): tiles, buildings, true damage, distance to the
    coast overall and for major + destroyed buildings, and where the buildings lie relative to the runup records."""
    reg = ctx.region
    md = np.isin(reg.state, (2, 3))
    q = lambda v: {"p10": float(np.percentile(v, 10)), "median": float(np.median(v)), "p90": float(np.percentile(v, 90))} \
        if len(v) else None  # noqa: E731
    tiles = sorted(set(reg.pair_id))
    return {"tiles": len(tiles), "buildings": int(reg.n), "true_states": np.bincount(reg.state, minlength=4).tolist(),
            "major_destroyed": int(md.sum()), "tiles_with_major_destroyed": len(set(np.asarray(reg.pair_id)[md])),
            "d_coast_m_all": q(ctx.d_coast), "d_coast_m_major_destroyed": q(ctx.d_coast[md]),
            "d_coast_m_no_damage": q(ctx.d_coast[reg.state == 0]),
            "share_buildings_with_runup_within_5km": float(np.isfinite(ctx.H).mean()),
            "share_major_destroyed_with_runup_within_5km": float(np.isfinite(ctx.H[md]).mean()) if md.any() else None,
            "share_major_destroyed_beyond_L": float((ctx.d_coast[md] > ctx.L[md]).mean()) if md.any() else None,
            "share_no_damage_beyond_L": float((ctx.d_coast[reg.state == 0] > ctx.L[reg.state == 0]).mean())}


def variants(base: Assumptions) -> list[tuple[str, dict]]:
    out = [("default", {"a": base})]
    for name in SENSITIVE:
        if name in SKIP_SENSITIVE:
            continue
        for f in (0.5, 2.0):
            out.append((f"{name}_x{f:g}", {"a": scaled(base, name, f)}))
    out += [("occupancy_household_size", {"a": base, "occupancy": "household"}),
            ("hazard_option_B", {"a": base, "option": "B"}), ("fragility_mas", {"a": base, "curve": "mas"})]
    return out


def compare(per_seed: dict, a: str, b: str, rule: str = "priority") -> dict:
    """Paired difference regret(a) - regret(b) per primary outcome: mean over seeds of the per-seed draw means."""
    out = {}
    for k in PRIMARY:
        diffs = []
        for s, r in per_seed.items():
            ra, rb = r["results"][a][rule]["regret_per_draw"][k], r["results"][b][rule]["regret_per_draw"][k]
            pairs = [x - y for x, y in zip(ra, rb) if x is not None and y is not None]
            if pairs:
                diffs.append(float(np.mean(pairs)))
        out[k] = {"mean": float(np.mean(diffs)) if diffs else None,
                  "sd_over_seeds": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else None,
                  "per_seed": diffs, "sign": None if not diffs else int(np.sign(round(float(np.mean(diffs)), 9)))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="palu-tsunami")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-main-tree", action="store_true", help="smoke only: run from the main checkout")
    add_threads_arg(ap)
    a = ap.parse_args()
    apply_threads(a.threads)
    git = {**require_clean_tree(a.allow_dirty), **require_dedicated_worktree(a.allow_main_tree)}  # START provenance
    t0 = time.perf_counter()
    base = Assumptions()
    ctxs = {s: Context(a.event, s) for s in a.seeds}
    runs = {}
    for vname, kw in variants(base):
        per_seed = {s: run_seed(ctxs[s], kw["a"], kw.get("occupancy", "ghs"), kw.get("option", "A"),
                                kw.get("curve", "lahcene")) for s in a.seeds}
        runs[vname] = {"per_seed": per_seed,
                       "comparisons": {loop: {f"{x}_vs_{y}": compare(per_seed, x, y, loop) for x, y in COMPARISONS}
                                       for loop in LOOPS}}
        print(f"  {vname}: done", flush=True)
    robust = {}
    for loop in LOOPS:
        for cname in runs["default"]["comparisons"][loop]:
            for k in PRIMARY:
                signs = {v: runs[v]["comparisons"][loop][cname][k]["sign"] for v in runs}
                d = signs["default"]
                dc = runs["default"]["comparisons"][loop][cname][k]
                robust[f"{loop}/{cname}/{k}"] = {"default_sign": d, "default_mean": dc["mean"],
                                                 "default_sd_over_seeds": dc["sd_over_seeds"],
                                                 "holds_in_all_variants": d not in (None, 0) and all(s == d for s in signs.values()),
                                                 "variants_disagreeing": sorted(v for v, s in signs.items() if s != d)}
    for v in runs:                                  # drop per-draw lists outside the default to keep the JSON small
        if v != "default":
            for r in runs[v]["per_seed"].values():
                for inp in r["results"].values():
                    for rr in inp.values():
                        rr.pop("regret_per_draw", None)
    ctx_info = {s: {"region_stats": region_stats(c), "region": c.region.dropped, "detected": {m: int(c.region.detected[m].sum()) for m in METHODS},
                    "true_states": np.bincount(c.region.state, minlength=4).tolist(), "occupancy": c.occ_info,
                    "household_variant_inputs": c.occ_hh_info,
                    "lscc_nodes": int(len(c.lscc)), "graph_nodes": int(c.net.n_nodes),
                    "far_facilities": c.far_facilities, "hospital_cleaning": c.hosp.cleaning, "runups": c.runups}
                for s, c in ctxs.items()}
    out = RESULTS_DIR / "silo3_plan" / a.event / "e2e"
    write_metrics(out / "metrics.json",
                  {"labels": {"patients": "simulated (seeded Poisson draws from true damage)",
                              "demand": "Hazus EQ damage-state proxy (Palu 2018: earthquake + tsunami + liquefaction)",
                              "osm": "today's map, not 2018's", "hazard": "tsunami-only prior (runups + Lahcene)"},
                   "context": ctx_info, "variants": runs, "robust_conclusions": robust,
                   "assumptions_default": as_record(base), "training_git": git},
                  seed=0, config={"event": a.event, "seeds": a.seeds, "n_draws": N_DRAWS, "rules": RULES,
                                  "inputs": INPUTS, "comparisons": COMPARISONS, "primary_outcomes": PRIMARY,
                                  "variants": [v for v, _ in variants(base)], "far_facility_m": FAR_FACILITY_M,
                                  "loops": LOOPS},
                  split_sizes={f"seed{s}": c.region.n for s, c in ctxs.items()}, runtime_s=time.perf_counter() - t0,
                  git_start=git)
    print(f"wrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
