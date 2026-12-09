"""
Diff two planner runs (decision of 2026-12-09: report every headline number that changed and every sign flip in the
robustness tables). Reads only the two metrics.json files (summary or detail form; the detail is reduced with
src/planner/summary.py::summary_from_detail first, so both sides are compared on the same sub-tree).

Headline numbers (default assumptions), each as mean over seeds of the per-seed value, plus the per-seed values:
  - regret per input x loop on the primary outcomes and reachable untreated;
  - oracle absolute outcomes per loop (patients, the primary outcomes, unreachable patients);
  - per-seed facility and region scalars (hospitals, fleet, beds, zones, expected demand, patients, cut-off zones);
  - every pre-registered comparison's default mean (the "default mean" column of the robustness table).
A number counts as changed if it differs at the precision the summaries print (2 decimals for regrets and outcomes,
3 for comparison means); exact old and new values are kept in the JSON.

Sign flips: every variant x loop x comparison x outcome whose sign differs, and every robust_conclusions entry whose
default sign, "holds in all variants" verdict or set of disagreeing variants differs.

    python -m tools.silo3_compare_runs --old-rev 80f24e5 --new results/silo3_plan/palu-tsunami/e2e/metrics.json
      -> <new dir>/compare_<old-rev>.md and .json
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from src.planner.summary import summary_from_detail

REPO = Path(__file__).resolve().parents[1]
REGRET_KEYS = ("untreated_24h", "untreated_72h", "mean_ttt_all_24h_min", "mean_ttt_all_72h_min",
               "untreated_reachable_24h", "untreated_reachable_72h")
ORACLE_KEYS = ("n_patients", "untreated_24h", "untreated_72h", "mean_ttt_all_24h_min", "mean_ttt_all_72h_min",
               "unreachable_patients")
SEED_SCALARS = ("hospitals", "fleet", "beds_total", "zones", "expected_demand_total", "realised_patients_mean")


def _as_summary(m: dict) -> dict:
    return m if "detail" in m else summary_from_detail(m)


def load_rev(rev: str, path: str) -> dict:
    out = subprocess.run(["git", "show", f"{rev}:{path}"], cwd=REPO, capture_output=True, check=True).stdout
    return _as_summary(json.loads(out))


def load_file(path: Path) -> dict:
    return _as_summary(json.loads(Path(path).read_text(encoding="utf-8")))


def _scalar(v):
    return None if v is None else float(v)


def headline(m: dict) -> dict[str, dict]:
    """name -> {"mean": mean over seeds, "per_seed": [...], "nd": print precision}."""
    met, cfg = m["metrics"], m["config"]
    d = met["variants"]["default"]["per_seed"]
    seeds = sorted(d, key=int)
    loops = cfg.get("loops", ("priority", "closed"))
    out: dict[str, dict] = {}

    def put(name, vals, nd):
        v = [_scalar(x) for x in vals]
        ok = [x for x in v if x is not None]
        out[name] = {"mean": float(np.mean(ok)) if ok else None, "per_seed": v, "nd": nd}

    for loop in loops:
        for inp in cfg["inputs"]:
            for k in REGRET_KEYS:
                if k in d[seeds[0]]["results"][inp][loop]["regret"]:
                    put(f"regret/{loop}/{inp}/{k}", [d[s]["results"][inp][loop]["regret"][k] for s in seeds], 2)
        for k in ORACLE_KEYS:
            if k in d[seeds[0]]["results"]["oracle"][loop]["outcomes"]:
                put(f"oracle/{loop}/{k}", [d[s]["results"]["oracle"][loop]["outcomes"][k] for s in seeds], 2)
    for k in SEED_SCALARS:
        if isinstance(d[seeds[0]][k], dict):                     # e.g. expected_demand_total per input
            for sub in d[seeds[0]][k]:
                put(f"seed/{k}/{sub}", [d[s][k][sub] for s in seeds], 2)
        else:
            put(f"seed/{k}", [d[s][k] for s in seeds], 2)
    if "true_cut_off" in d[seeds[0]]:
        for k in ("zones", "buildings", "patients_mean_over_draws"):
            put(f"seed/true_cut_off_{k}", [d[s]["true_cut_off"][k] for s in seeds], 2)
    for key, r in met["robust_conclusions"].items():
        out[f"comparison/{key}"] = {"mean": _scalar(r["default_mean"]), "per_seed": None, "nd": 3}
    return out


def _differs(a, b, nd) -> bool:
    if a is None or b is None:
        return (a is None) != (b is None)
    return round(a, nd) != round(b, nd)


def compare(old: dict, new: dict) -> dict:
    ho, hn = headline(old), headline(new)
    changed, unchanged, only = [], 0, sorted(set(ho) ^ set(hn))
    for name in sorted(set(ho) & set(hn)):
        a, b = ho[name], hn[name]
        nd = a["nd"]
        seeds_differ = (a["per_seed"] is not None and b["per_seed"] is not None and len(a["per_seed"]) == len(b["per_seed"])
                        and any(_differs(x, y, nd) for x, y in zip(a["per_seed"], b["per_seed"])))
        if _differs(a["mean"], b["mean"], nd) or seeds_differ:
            changed.append({"name": name, "old": a["mean"], "new": b["mean"],
                            "delta": None if a["mean"] is None or b["mean"] is None else b["mean"] - a["mean"],
                            "old_per_seed": a["per_seed"], "new_per_seed": b["per_seed"], "nd": nd})
        else:
            unchanged += 1

    vo, vn = old["metrics"]["variants"], new["metrics"]["variants"]
    flips = []
    for v in sorted(set(vo) & set(vn)):
        co, cn = vo[v]["comparisons"], vn[v]["comparisons"]
        for loop in sorted(set(co) & set(cn)):
            for c in sorted(set(co[loop]) & set(cn[loop])):
                for k in sorted(set(co[loop][c]) & set(cn[loop][c])):
                    so, sn = co[loop][c][k]["sign"], cn[loop][c][k]["sign"]
                    if so != sn:
                        flips.append({"variant": v, "loop": loop, "comparison": c, "outcome": k, "old_sign": so,
                                      "new_sign": sn, "old_mean": co[loop][c][k]["mean"], "new_mean": cn[loop][c][k]["mean"]})

    ro, rn = old["metrics"]["robust_conclusions"], new["metrics"]["robust_conclusions"]
    robust = []
    for key in sorted(set(ro) & set(rn)):
        a, b = ro[key], rn[key]
        if (a["default_sign"] != b["default_sign"] or a["holds_in_all_variants"] != b["holds_in_all_variants"]
                or set(a["variants_disagreeing"]) != set(b["variants_disagreeing"])):
            robust.append({"key": key, "old_sign": a["default_sign"], "new_sign": b["default_sign"],
                           "old_holds": a["holds_in_all_variants"], "new_holds": b["holds_in_all_variants"],
                           "old_disagreeing": a["variants_disagreeing"], "new_disagreeing": b["variants_disagreeing"],
                           "old_mean": a["default_mean"], "new_mean": b["default_mean"]})
    return {"headline_changed": changed, "headline_unchanged": unchanged, "headline_only_in_one_run": only,
            "variant_sign_flips": flips, "robust_conclusion_changes": robust,
            "variants_only_in_one_run": sorted(set(vo) ^ set(vn)),
            "robust_keys_only_in_one_run": sorted(set(ro) ^ set(rn))}


def _f(x, nd):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ps(v, nd):
    return "" if v is None else " / ".join(_f(x, nd) for x in v)


def render(res: dict, old_label: str, new_label: str) -> str:
    L = [f"# Planner run comparison: {old_label} -> {new_label}", "",
         "Generated by `tools/silo3_compare_runs.py` from the two metrics.json files only. Default assumptions for the "
         "headline numbers; mean over seeds, per-seed values old -> new. Changed = differs at the printed precision.", "",
         f"## 1. Headline numbers that changed ({len(res['headline_changed'])}; unchanged: {res['headline_unchanged']})", "",
         "| number | old | new | new − old | per seed old | per seed new |", "|---|---|---|---|---|---|"]
    for c in res["headline_changed"]:
        nd = c["nd"]
        delta = "n/a" if c["delta"] is None else f"{c['delta']:+.{nd}f}"
        L.append(f"| {c['name']} | {_f(c['old'], nd)} | {_f(c['new'], nd)} | {delta} | "
                 f"{_ps(c['old_per_seed'], nd)} | {_ps(c['new_per_seed'], nd)} |")
    if res["headline_only_in_one_run"]:
        L += ["", "Only in one run: " + ", ".join(res["headline_only_in_one_run"])]
    L += ["", f"## 2. Robustness-table changes ({len(res['robust_conclusion_changes'])})", "",
          "Default sign, the all-variants verdict, or the set of disagreeing variants differs.", "",
          "| loop/comparison/outcome | default mean old -> new | sign old -> new | holds in all variants old -> new "
          "| disagreeing old | disagreeing new |", "|---|---|---|---|---|---|"]
    for r in res["robust_conclusion_changes"]:
        L.append(f"| {r['key']} | {_f(r['old_mean'], 3)} -> {_f(r['new_mean'], 3)} | {r['old_sign']:+d} -> "
                 f"{r['new_sign']:+d} | {'yes' if r['old_holds'] else 'no'} -> {'yes' if r['new_holds'] else 'no'} | "
                 f"{', '.join(r['old_disagreeing']) or '-'} | {', '.join(r['new_disagreeing']) or '-'} |")
    L += ["", f"## 3. Every sign flip, per variant ({len(res['variant_sign_flips'])})", "",
          "| variant | loop | comparison | outcome | old mean (sign) | new mean (sign) |", "|---|---|---|---|---|---|"]
    for f in res["variant_sign_flips"]:
        L.append(f"| {f['variant']} | {f['loop']} | {f['comparison']} | {f['outcome']} | "
                 f"{_f(f['old_mean'], 3)} ({f['old_sign']:+d}) | {_f(f['new_mean'], 3)} ({f['new_sign']:+d}) |")
    for k, lab in (("variants_only_in_one_run", "Variants only in one run"),
                   ("robust_keys_only_in_one_run", "Robustness keys only in one run")):
        if res[k]:
            L += ["", f"{lab}: " + ", ".join(res[k])]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-rev", default="80f24e5")
    ap.add_argument("--old-path", default="results/silo3_plan/palu-tsunami/e2e/metrics.json")
    ap.add_argument("--new", default="results/silo3_plan/palu-tsunami/e2e/metrics.json")
    a = ap.parse_args()
    new_path = REPO / a.new
    old, new = load_rev(a.old_rev, a.old_path), load_file(new_path)
    res = compare(old, new)
    new_label = new.get("git", {}).get("commit", "new")[:7]
    md = render(res, a.old_rev, new_label)
    out = new_path.parent / f"compare_{a.old_rev}"
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"old": {"rev": a.old_rev, "path": a.old_path},
                                                    "new": {"path": a.new, "commit": new.get("git", {}).get("commit")},
                                                    **res}, indent=1), encoding="utf-8")
    print(f"wrote {out.with_suffix('.md')}: {len(res['headline_changed'])} headline numbers changed, "
          f"{len(res['robust_conclusion_changes'])} robustness-table changes, "
          f"{len(res['variant_sign_flips'])} variant sign flips")


if __name__ == "__main__":
    main()
