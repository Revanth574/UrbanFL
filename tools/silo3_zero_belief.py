"""
Diagnosis of the closed loop's untreated patients per input (decision of 2026-12-09, item 4a), default assumptions.

Under the closed-loop rules (docs/SILO3_V2_PLAN.md) a team goes only to a zone whose remaining belief is > 0 and that
the input believes it can reach. A zone with zero expected demand, or one the input believes is cut off, is never
visited, so its true patients stay untreated. Per input and seed this tool lists:

  1. zero-belief zones (expected demand exactly 0, or < 1e-6) that hold true demand: their oracle expected demand,
     mean realised patients over the draws, and where the zero comes from:
       - "stage-1 mask": the share of the zone's true expected demand on buildings the input did not detect
         (planned as no-damage);
       - "damage head": the share on detected buildings whose predicted probabilities give ~0 demand;
       - "demand computation": the zone has no occupants (GHS-POP allocation 0), so every input gives 0;
  2. zones the input believes are cut off (unreachable from every base and hospital on its believed roads);
  3. zones cut off on the TRUE graph (no input, the oracle included, can treat their patients);
  4. where the never-picked-up patients sit, mean over draws: zero-belief zones, believed-cut-off zones, truly
     cut-off zones, elsewhere; and the closed-loop untreated regret against the oracle (reproduces the committed run);
  5. whether any per-draw regret is negative, and whether any is clipped (the code takes plain differences).

    python -m tools.silo3_zero_belief [--event palu-tsunami]   -> results/silo3_plan/<event>/diagnosis/metrics.json
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from experiments import silo3_plan as P
from src.fl.utils import RESULTS_DIR, add_threads_arg, apply_threads, require_clean_tree, require_dedicated_worktree, \
    write_metrics
from src.planner.assumptions import Assumptions
from src.planner.dispatch import closed_loop, outcomes

TINY = 1e-6


def cut_off(tt: np.ndarray, lay) -> np.ndarray:
    """(Z,) bool: zone unreachable from every base and hospital, or no hospital reachable from it."""
    nz = lay.n_zones
    origins = np.arange(nz, nz + lay.n_hospitals + lay.n_bases)
    hosp = np.arange(nz, nz + lay.n_hospitals)
    to_zone = np.isfinite(tt[np.ix_(origins, np.arange(nz))]).any(0)
    to_hosp = np.isfinite(tt[np.ix_(np.arange(nz), hosp)]).any(1)
    return ~(to_zone & to_hosp)


def diagnose_seed(ctx, a: Assumptions) -> dict:
    S = P.setup_seed(ctx, a)
    occ, rate, zone, nz, lay = S["occ"], S["rate"], S["zone"], S["nz"], S["lay"]
    truth_b = occ * (S["truth"] @ rate)                                  # true expected demand per building
    oracle_z = P.by_zone(truth_b, zone, nz)
    draws = np.array(S["draws"])
    realised_z = draws.mean(0)
    occ_z = P.by_zone(occ, zone, nz)
    true_cut = cut_off(S["tt_true"], lay)
    runs = {}
    for name in S["expected"]:
        believed = S["tt_plan"].get(name, S["tt_true"]) if name != "oracle" else S["tt_true"]
        runs[name] = [closed_loop(S["expected"][name], d, S["tt_true"], believed, lay, S["beds"], S["fleet"],
                                  a.on_scene_min, a.handover_min) for d in S["draws"]]
    oracle_untreated = np.array([outcomes(r)["untreated_72h"] for r in runs["oracle"]])
    out = {"zones": nz, "fleet": S["fleet"],
           "true_cut_off": {"zones": int(true_cut.sum()), "buildings": int(np.isin(zone, np.flatnonzero(true_cut)).sum()),
                            "oracle_expected_demand": float(oracle_z[true_cut].sum()),
                            "realised_patients_mean": float(realised_z[true_cut].sum()),
                            "zone_ids": np.flatnonzero(true_cut).tolist()},
           "zones_without_occupants": int((occ_z == 0).sum()), "inputs": {}}
    for name, exp in S["expected"].items():
        p, det = S["beliefs"][name]
        believed = S["tt_plan"].get(name, S["tt_true"]) if name != "oracle" else S["tt_true"]
        bcut = cut_off(believed, lay)
        zero_exact, zero_tiny = exp == 0, exp < TINY
        has_true = oracle_z > 0
        rows = []
        for z in np.flatnonzero(zero_tiny & has_true):
            bz = zone == z
            undet = truth_b[bz & ~det].sum()
            rows.append({"zone": int(z), "exactly_zero": bool(zero_exact[z]), "belief": float(exp[z]),
                         "buildings": int(bz.sum()), "detected": int(det[bz].sum()),
                         "oracle_expected": float(oracle_z[z]), "realised_mean": float(realised_z[z]),
                         "share_true_demand_undetected": float(undet / oracle_z[z]),
                         "cause": ("hazard prior (no damage predicted)" if name == "hazard" else
                                   "stage-1 mask" if undet / oracle_z[z] > 0.5 else "damage head"),
                         "truly_cut_off": bool(true_cut[z]), "believed_cut_off": bool(bcut[z])})
        left = np.array([r["never_picked_up_by_zone"] for r in runs[name]])        # (draws, Z)
        zb = zero_tiny & ~true_cut
        bc = bcut & ~zero_tiny & ~true_cut
        other = ~(zero_tiny | bcut | true_cut)
        unt = np.array([outcomes(r)["untreated_72h"] for r in runs[name]])
        out["inputs"][name] = {
            "zero_belief_zones": {"exactly_0": int(zero_exact.sum()), "below_1e-6": int(zero_tiny.sum()),
                                  "below_1e-6_with_true_demand": len(rows),
                                  "oracle_expected_in_them": float(oracle_z[zero_tiny].sum()),
                                  "realised_mean_in_them": float(realised_z[zero_tiny].sum()),
                                  "from_stage1_mask": sum(r["cause"] == "stage-1 mask" for r in rows),
                                  "from_damage_head": sum(r["cause"] == "damage head" for r in rows),
                                  "from_hazard_prior": sum(r["cause"].startswith("hazard") for r in rows),
                                  "from_demand_computation_no_occupants": int((zero_tiny & has_true & (occ_z == 0)).sum()),
                                  "zones": rows},
            "believed_cut_off_zones": {"zones": int(bcut.sum()), "with_true_demand": int((bcut & has_true).sum()),
                                       "of_which_truly_cut_off": int((bcut & true_cut).sum()),
                                       "realised_mean_in_them": float(realised_z[bcut].sum())},
            "never_picked_up_mean": {"total": float(left.sum(1).mean()),
                                     "truly_cut_off_zones": float(left[:, true_cut].sum(1).mean()),
                                     "zero_belief_zones_reachable": float(left[:, zb].sum(1).mean()),
                                     "believed_cut_off_zones_reachable": float(left[:, bc].sum(1).mean()),
                                     "elsewhere": float(left[:, other].sum(1).mean())},
            "untreated_72h_mean": float(unt.mean()),
            "untreated_72h_regret_mean": float((unt - oracle_untreated).mean()),
            "regret_negative_draws": int((unt - oracle_untreated < 0).sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="palu-tsunami")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(P.SEEDS))
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-main-tree", action="store_true")
    add_threads_arg(ap)
    a = ap.parse_args()
    apply_threads(a.threads)
    git = {**require_clean_tree(a.allow_dirty), **require_dedicated_worktree(a.allow_main_tree)}
    t0 = time.perf_counter()
    res, sizes = {}, {}
    for s in a.seeds:
        ctx = P.Context(a.event, s)
        sizes[f"seed{s}"] = ctx.region.n
        res[str(s)] = diagnose_seed(ctx, Assumptions())
        print(f"seed {s}: done", flush=True)
    out = RESULTS_DIR / "silo3_plan" / a.event / "diagnosis"
    write_metrics(out / "metrics.json", {"per_seed": res, "tiny": TINY, "regret_clipping": "none (plain differences, "
                  "src/planner/regret.py)"}, seed=0,
                  config={"event": a.event, "seeds": a.seeds, "n_draws": P.N_DRAWS, "assumptions": "default",
                          "loop": "closed"},
                  split_sizes=sizes, runtime_s=time.perf_counter() - t0, git_start=git)
    print(f"wrote {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
