"""
Conclusion-change report for the Silo 1 reruns (user decision 2026-11-09: after archive-and-replace of the cache-88a4
runs, recompute every summary that used them and report any conclusion that changes).

Compares an OLD and a NEW summary for:
  unseen-disaster (shared-lr summary.json, per-fold summary_per_fold_lr.json):
    - every paired test: sign of the mean difference, and significance after Holm (alpha = 0.05; t-test, plus the
      exact Wilcoxon over events), wins / losses over events;
    - FedAvg vs centralized over events: verdict, wins / losses, clear-event counts, per-event outcomes;
    - the method table: change of every mean;
  DP (summary.json, the data behind figure f):
    - per configuration: epsilon (must be identical), pooled macro-F1 mean, and the sign / significance (p < 0.05)
      of the differences to FedAvg E=1 and to local-only.
A "conclusion change" is a flipped sign, a significance crossing, a changed verdict or win/loss count, a changed
per-event outcome, or a changed epsilon. Writes JSON and a Markdown page generated from it.

    python -m tools.silo1_conclusions --dp OLD NEW --unseen OLD NEW --perfold OLD NEW --out-json J --out-md M
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ALPHA = 0.05


def _sign(x):
    return 0 if x is None or x == 0 else (1 if x > 0 else -1)


def _sig(p):
    return None if p is None else bool(p < ALPHA)


def unseen_changes(old: dict, new: dict) -> dict:
    changes, tests = [], {}
    for fam, by_test in old["paired_tests"].items():
        for name, o in by_test.items():
            n = new["paired_tests"][fam][name]
            row = {"old_mean": o["mean"], "new_mean": n["mean"], "delta": n["mean"] - o["mean"]}
            for key in ("p_paired_t_holm", "p_wilcoxon_exact_holm"):
                if key in o:
                    row[key] = [o[key], n.get(key)]
                    if _sig(o[key]) != _sig(n.get(key)):
                        changes.append(f"{fam}/{name}: significance by {key} {_sig(o[key])} -> {_sig(n.get(key))}")
            for key in ("wins", "losses"):
                if key in o:
                    row[key] = [o[key], n.get(key)]
                    if o[key] != n.get(key):
                        changes.append(f"{fam}/{name}: {key} {o[key]} -> {n.get(key)}")
            if _sign(o["mean"]) != _sign(n["mean"]):
                changes.append(f"{fam}/{name}: sign of the mean difference flipped")
            tests[f"{fam}/{name}"] = row
    fo, fn = old["fedavg_vs_centralized_over_events"], new["fedavg_vs_centralized_over_events"]
    verdict = {k: [fo.get(k), fn.get(k)] for k in ("verdict", "wins_by_seed_mean", "losses_by_seed_mean", "clear")}
    for k, (a, b) in verdict.items():
        if a != b:
            changes.append(f"fedavg_vs_centralized_over_events/{k}: {a} -> {b}")
    events = {}
    for ev, o in fo["per_event"].items():
        n = fn["per_event"][ev]
        events[ev] = {"old": o["outcome"], "new": n["outcome"], "mean_diff_delta": n["mean_diff"] - o["mean_diff"]}
        if o["outcome"] != n["outcome"]:
            changes.append(f"per-event outcome {ev}: {o['outcome']} -> {n['outcome']}")
    table = {m: {k: {"old": v["mean"], "new": new["table"][m][k]["mean"], "delta": new["table"][m][k]["mean"] - v["mean"]}
                 for k, v in cells.items() if isinstance(v, dict) and "mean" in v}
             for m, cells in old["table"].items()}
    return {"conclusion_changes": changes, "paired_tests": tests, "fedavg_vs_centralized": verdict,
            "per_event": events, "table_means": table}


def dp_changes(old: dict, new: dict) -> dict:
    changes, rows = [], {}
    for name, o in old["rows"].items():
        n = new["rows"].get(name)
        if n is None:
            changes.append(f"{name}: missing from the new summary")
            continue
        row = {"epsilon": [o["epsilon"], n["epsilon"]],
               "pooled_macro_f1": {"old": o["pooled_macro_f1"]["mean"], "new": n["pooled_macro_f1"]["mean"],
                                   "delta": n["pooled_macro_f1"]["mean"] - o["pooled_macro_f1"]["mean"]}}
        if o["epsilon"] != n["epsilon"]:
            changes.append(f"{name}: epsilon {o['epsilon']} -> {n['epsilon']}")
        for ref in ("delta_vs_fedavg_E1", "delta_vs_local_only"):
            a, b = o[ref], n[ref]
            row[ref] = {"mean": [a["mean"], b["mean"]], "p": [a.get("p"), b.get("p")]}
            if _sign(a["mean"]) != _sign(b["mean"]):
                changes.append(f"{name}: sign of {ref} flipped")
            if _sig(a.get("p")) != _sig(b.get("p")):
                changes.append(f"{name}: {ref} significance (p<{ALPHA}) {_sig(a.get('p'))} -> {_sig(b.get('p'))}")
        rows[name] = row
    for name in set(new["rows"]) - set(old["rows"]):
        changes.append(f"{name}: new in the new summary")
    deltas = [abs(r["pooled_macro_f1"]["delta"]) for r in rows.values()]
    return {"conclusion_changes": changes, "rows": rows,
            "max_abs_pooled_f1_change": max(deltas) if deltas else None,
            "figure_f_inputs": "epsilon and pooled macro-F1 per row (unchanged epsilon => only the F1 axis moves)"}


def check_totals(path: Path) -> dict:
    """Summary of one tools/compare_reruns report: status totals, prediction-file agreement, pooled-F1 deltas."""
    r = json.loads(path.read_text(encoding="utf-8"))
    shares, identical, n_files, f1 = [], 0, 0, []
    for x in r["runs"]:
        for v in (x.get("prediction_files") or {}).values():
            n_files += 1
            if v["status"] == "identical":
                identical += 1
                shares.append(1.0)
            elif v.get("share") is not None:
                shares.append(v["share"])
        f1 += [abs(d["delta"]) for d in x.get("metric_diffs", []) if d["path"] in
               ("/pooled_test_macro_f1", "/seen_test/pooled_macro_f1") and "delta" in d]
    return {"report": path.as_posix(), "group": r["group"], "totals": r["totals"],
            "prediction_files": n_files, "prediction_files_identical": identical,
            "min_prediction_agreement": min(shares) if shares else None,
            "max_abs_pooled_f1_delta": max(f1) if f1 else 0.0}


def markdown(rep: dict) -> str:
    lines = ["# Silo 1 reruns: conclusion changes", "",
             f"Generated by `tools/silo1_conclusions.py` from `{rep['out_json']}`. Old = summaries before the reruns, "
             "new = summaries recomputed from the reruns.", ""]
    if rep.get("checks"):
        lines += ["## Rerun comparisons", "",
                  "| Report | exact | mismatch | prediction files identical | min prediction agreement | "
                  "max abs. pooled-F1 change |", "|---|---|---|---|---|---|"]
        for c in rep["checks"]:
            t = c["totals"]
            agr = "—" if c["min_prediction_agreement"] is None else f"{c['min_prediction_agreement']:.4f}"
            lines.append(f"| `{Path(c['report']).name}` | {t['exact']} | {t['mismatch']} | "
                         f"{c['prediction_files_identical']} / {c['prediction_files']} | {agr} | "
                         f"{c['max_abs_pooled_f1_delta']:.4f} |")
        lines.append("")
    for key, title in (("unseen_shared", "Unseen-disaster, shared lr"), ("unseen_per_fold", "Unseen-disaster, per-fold lr"),
                       ("dp", "DP (the data behind figure f)")):
        part = rep.get(key)
        if part is None:
            continue
        ch = part["conclusion_changes"]
        lines += [f"## {title}", "", f"**Conclusion changes: {len(ch)}**" + (" (none)" if not ch else ""), ""]
        lines += [f"- {c}" for c in ch]
        if key.startswith("unseen"):
            lines += ["", "| Paired test | old mean | new mean | Holm p (t), old → new |", "|---|---|---|---|"]
            for t, r in part["paired_tests"].items():
                p = r.get("p_paired_t_holm", [None, None])
                lines.append(f"| {t} | {r['old_mean']:+.4f} | {r['new_mean']:+.4f} | {p[0]:.2g} → {p[1]:.2g} |")
            v = part["fedavg_vs_centralized"]["verdict"]
            lines += ["", f"FedAvg vs centralized over events: verdict {v[0]} → {v[1]}."]
        else:
            lines += ["", f"Largest change in a row's pooled macro-F1: {part['max_abs_pooled_f1_change']:.4f}."]
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    for k in ("dp", "unseen", "perfold"):
        ap.add_argument(f"--{k}", nargs=2, metavar=("OLD", "NEW"), type=Path)
    ap.add_argument("--checks", nargs="*", type=Path, default=[], help="tools/compare_reruns reports to summarise")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, required=True)
    a = ap.parse_args(argv)
    load = lambda p: json.loads(p.read_text(encoding="utf-8"))  # noqa: E731
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from src.fl.utils import git_info
    rep = {"out_json": a.out_json.as_posix(), "alpha": ALPHA, "git": git_info(),
           "inputs": {k: [str(p) for p in v] for k, v in (("dp", a.dp), ("unseen", a.unseen), ("perfold", a.perfold)) if v}}
    rep["checks"] = [check_totals(p) for p in a.checks]
    if a.unseen:
        rep["unseen_shared"] = unseen_changes(load(a.unseen[0]), load(a.unseen[1]))
    if a.perfold:
        rep["unseen_per_fold"] = unseen_changes(load(a.perfold[0]), load(a.perfold[1]))
    if a.dp:
        rep["dp"] = dp_changes(load(a.dp[0]), load(a.dp[1]))
    a.out_json.parent.mkdir(parents=True, exist_ok=True)
    a.out_json.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    a.out_md.parent.mkdir(parents=True, exist_ok=True)
    a.out_md.write_text(markdown(rep), encoding="utf-8")
    total = sum(len(rep[k]["conclusion_changes"]) for k in ("unseen_shared", "unseen_per_fold", "dp") if k in rep)
    print(f"conclusion changes: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
