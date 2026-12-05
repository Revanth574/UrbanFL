"""
Closed vs open loop summary of a planner run (decision of 2026-12-06), read only from its metrics.json:
  1. regret against the oracle of the same loop, default assumptions: mean over the 200 draws per seed, then
     mean +- sd over seeds, per input and loop;
  2. the oracle's absolute outcomes per loop (what "regret 0" means);
  3. sign robustness of every pre-registered comparison across the 30 variants, per loop (no p-values from 3 seeds);
  4. per-seed region and hazard-prior statistics.

    python -m tools.silo3_loop_summary [--event palu-tsunami]  -> results/silo3_plan/<event>/e2e/loop_summary.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LOOPS = {"priority": "open loop (ablation)", "closed": "closed loop (primary)"}
SHORT = {"untreated_24h": "untreated 24 h", "untreated_72h": "untreated 72 h",
         "mean_ttt_all_24h_min": "restricted mean 24 h (min)", "mean_ttt_all_72h_min": "restricted mean 72 h (min)"}


def _ms(vals: list, nd: int = 2) -> str:
    v = [x for x in vals if x is not None]
    if not v:
        return "n/a"
    sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
    return f"{np.mean(v):.{nd}f} ± {sd:.{nd}f}"


def summarise(m: dict) -> str:
    met, cfg = m["metrics"], m["config"]
    primary, inputs = cfg["primary_outcomes"], cfg["inputs"]
    default = met["variants"]["default"]["per_seed"]
    seeds = sorted(default, key=int)
    L = [f"# Planner loop summary: {cfg['event']}", "",
         f"Source: `results/silo3_plan/{cfg['event']}/e2e/metrics.json`; run started at commit "
         f"{met['training_git']['commit'][:7]} (dirty: {met['training_git']['dirty']}; the write-time record is "
         f"{m['git']['commit'][:7]}, dirty: {m['git']['dirty']}); seeds {', '.join(seeds)}; {cfg['n_draws']} draws per seed, the same for every "
         f"input and loop; {len(met['variants'])} variants. Patients are simulated (seeded draws from the true damage).",
         "", "## 1. Regret against the oracle of the same loop (default assumptions)", "",
         "Per seed: mean over draws. Shown: mean ± sd over seeds (sd with ddof = 1).", ""]
    for loop, label in LOOPS.items():
        L += [f"**{label}**", "", "| input | " + " | ".join(SHORT[k] for k in primary) + " | dispatches / visits |",
              "|---" * (len(primary) + 2) + "|"]
        for inp in inputs:
            cells = [_ms([default[s]["results"][inp][loop]["regret"][k] for s in seeds]) for k in primary]
            nv = _ms([default[s]["results"][inp][loop]["n_visits"] for s in seeds], 1)
            L.append(f"| {inp} | " + " | ".join(cells) + f" | {nv} |")
        L.append("")
    L += ["## 2. Oracle outcomes per loop (default; absolute, mean ± sd over seeds)", "",
          "| loop | patients | " + " | ".join(SHORT[k] for k in primary) + " |", "|---" * (len(primary) + 2) + "|"]
    for loop, label in LOOPS.items():
        o = lambda k: [default[s]["results"]["oracle"][loop]["outcomes"][k] for s in seeds]  # noqa: E731
        L.append(f"| {label} | {_ms(o('n_patients'), 1)} | " + " | ".join(_ms(o(k)) for k in primary) + " |")
    L += ["", "## 3. Sign robustness across the variants (regret difference A − B; negative = A better)", "",
          "| loop | comparison | outcome | default mean ± sd over seeds | holds in all variants | variants disagreeing |",
          "|---|---|---|---|---|---|"]
    for key, r in met["robust_conclusions"].items():
        loop, cname, k = key.split("/")
        mean, sd = r["default_mean"], r["default_sd_over_seeds"]
        ms = "n/a" if mean is None else f"{mean:+.3f} ± {sd:.3f}" if sd is not None else f"{mean:+.3f}"
        dis = r["variants_disagreeing"]
        L.append(f"| {loop} | {cname} | {SHORT[k]} | {ms} | {'yes' if r['holds_in_all_variants'] else 'no'} | "
                 f"{len(dis)}{': ' + ', '.join(dis) if 0 < len(dis) <= 4 else ''} |")
    L += ["", "## 4. Per-seed region and hazard-prior statistics", "",
          "| seed | tiles | buildings | true states (none/minor/major/destroyed) | major+destroyed | tiles with major+destroyed "
          "| zones | unreachable place pairs (true graph) | median coast distance m: all / major+destroyed / no damage "
          "| major+destroyed with a runup ≤ 5 km | major+destroyed beyond L | depth > 0: major+destroyed / no damage | hazard AUC |",
          "|---" * 13 + "|"]
    for s in seeds:
        rs = met["context"][s]["region_stats"]
        d = default[s]
        hs = d["hazard_stats"]
        med = lambda q: "n/a" if q is None else f"{q['median']:,.0f}"  # noqa: E731
        L.append(f"| {s} | {rs['tiles']} | {rs['buildings']:,} | {rs['true_states']} | {rs['major_destroyed']:,} | "
                 f"{rs['tiles_with_major_destroyed']} | {d['zones']} | {d['unreachable_place_pairs_true']} | "
                 f"{med(rs['d_coast_m_all'])} / {med(rs['d_coast_m_major_destroyed'])} / {med(rs['d_coast_m_no_damage'])} | "
                 f"{rs['share_major_destroyed_with_runup_within_5km']:.1%} | {rs['share_major_destroyed_beyond_L']:.1%} | "
                 f"{hs['share_major_destroyed_depth_gt0']:.1%} / {hs['share_no_damage_depth_gt0']:.1%} | "
                 f"{d['hazard_prior_auc_major_destroyed']:.3f} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", default="palu-tsunami")
    a = ap.parse_args()
    d = REPO / "results" / "silo3_plan" / a.event / "e2e"
    md = summarise(json.loads((d / "metrics.json").read_text(encoding="utf-8")))
    (d / "loop_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
