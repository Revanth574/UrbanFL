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
LOOP_LABELS = {"priority": "open loop (ablation)", "closed": "closed loop (primary)",
               "closed_sweep": "closed loop + sweep fallback (post-hoc ablation)"}
SHORT = {"untreated_24h": "untreated 24 h", "untreated_72h": "untreated 72 h",
         "mean_ttt_all_24h_min": "restricted mean 24 h (min)", "mean_ttt_all_72h_min": "restricted mean 72 h (min)",
         "untreated_reachable_24h": "reachable untreated 24 h", "untreated_reachable_72h": "reachable untreated 72 h"}


def _ms(vals: list, nd: int = 2) -> str:
    v = [x for x in vals if x is not None]
    if not v:
        return "n/a"
    sd = np.std(v, ddof=1) if len(v) > 1 else float("nan")
    return f"{np.mean(v):.{nd}f} ± {sd:.{nd}f}"


def provenance(m: dict) -> tuple[dict, dict]:
    """(start, write-time) git state. New runs: "git" is the start state and "git_at_write" the write-time state.
    Runs before 2026-12-09 kept the start state in metrics.training_git and the write-time state in "git"."""
    if "git_at_write" in m:
        return m["git"], m["git_at_write"]
    return m["metrics"]["training_git"], m["git"]


def code_paths_changed(a: str, b: str, paths=("src", "experiments")) -> bool | None:
    """Whether any file under `paths` differs between commits a and b (None if git cannot tell)."""
    import subprocess
    r = subprocess.run(["git", "diff", "--quiet", a, b, "--", *paths], cwd=REPO, capture_output=True)
    return {0: False, 1: True}.get(r.returncode)


def provenance_note(start: dict, write: dict) -> str:
    if start["commit"] == write["commit"] and not write["dirty"]:
        return "The tree did not change during the run."
    ch = code_paths_changed(start["commit"], write["commit"])
    what = {False: "no file under src/ or experiments/ differs between the two commits, so the code that ran is the "
                   "start commit's", True: "files under src/ or experiments/ DIFFER between the two commits",
            None: "git could not compare the two commits"}[ch]
    return (f"Provenance note: the tree changed during the run (start {start['commit'][:7]}, write-time "
            f"{write['commit'][:7]}, dirty at write: {write['dirty']}); {what}. The start commit is the provenance.")


def summarise(m: dict) -> str:
    met, cfg = m["metrics"], m["config"]
    primary, inputs = cfg["primary_outcomes"], cfg["inputs"]
    default = met["variants"]["default"]["per_seed"]
    seeds = sorted(default, key=int)
    start, write = provenance(m)
    LOOPS = {lp: LOOP_LABELS[lp] for lp in cfg.get("loops", ("priority", "closed"))}
    L = [f"# Planner loop summary: {cfg['event']}", "",
         f"Source: `results/silo3_plan/{cfg['event']}/e2e/metrics.json`; run started at commit "
         f"{start['commit'][:7]} (dirty: {start['dirty']}; the write-time record is "
         f"{write['commit'][:7]}, dirty: {write['dirty']}); seeds {', '.join(seeds)}; {cfg['n_draws']} draws per seed, the same for every "
         f"input and loop; {len(met['variants'])} variants. Patients are simulated (seeded draws from the true damage).",
         "", provenance_note(start, write),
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
    if "unreachable_patients" in default[seeds[0]]["results"]["oracle"]["closed"]["outcomes"]:
        L += ["", "## 2b. Untreated patients split (default; absolute, mean ± sd over seeds)", "",
              "Unreachable = patients in zones cut off on the true graph; the same for every input on a draw, so the "
              "regret of reachable untreated equals the regret of untreated.", "",
              "| loop | input | unreachable | reachable untreated 24 h | reachable untreated 72 h | untreated 72 h |",
              "|---|---|---|---|---|---|"]
        for loop, label in LOOPS.items():
            for inp in inputs:
                o = lambda k: [default[s]["results"][inp][loop]["outcomes"][k] for s in seeds]  # noqa: E731
                L.append(f"| {label} | {inp} | {_ms(o('unreachable_patients'))} | {_ms(o('untreated_reachable_24h'))} | "
                         f"{_ms(o('untreated_reachable_72h'))} | {_ms(o('untreated_72h'))} |")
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
    if "true_cut_off" in default[seeds[0]]:
        L += ["", "## 5. Zones cut off on the true graph (default)", "",
              "| seed | zones | of all zones | buildings | oracle expected demand | patients (mean over draws) |",
              "|---|---|---|---|---|---|"]
        for s in seeds:
            c = default[s]["true_cut_off"]
            L.append(f"| {s} | {c['zones']} | {default[s]['zones']} | {c['buildings']:,} | "
                     f"{c['oracle_expected_demand']:.2f} | {c['patients_mean_over_draws']:.2f} |")
        L += ["", "## 6. Exploratory: cut-off detection per input (default)", "",
              "Predicted: zones the input believes are cut off with its expected demand > 0. True: zones cut off on "
              "the true graph with oracle expected demand > 0. Descriptive only.", "",
              "| input | " + " | ".join(f"seed {s}: TP / FP / FN, precision, recall" for s in seeds) + " |",
              "|---" * (len(seeds) + 1) + "|"]
        f = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        for inp in [i for i in inputs if i != "oracle"]:
            cells = []
            for s in seeds:
                d = default[s]["cut_off_detection"][inp]
                cells.append(f"{d['true_positive']} / {d['false_positive']} / {d['false_negative']}, "
                             f"{f(d['precision'])}, {f(d['recall'])}")
            L.append(f"| {inp} | " + " | ".join(cells) + " |")
        L.append("| (true zones) | " + " | ".join(str(default[s]["cut_off_detection"]["true_zones"]) for s in seeds) + " |")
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
