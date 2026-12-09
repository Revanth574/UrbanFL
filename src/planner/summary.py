"""
Planner output format (decision of 2026-12-09; output only, no planner rule changes): the repo gets a SUMMARY
metrics.json (< 1 MB); the full DETAIL payload (per-draw regrets, every variant's per-seed results) goes to
C:/data/results_store/<repo-relative run dir>/detail.<sha256[:12]>.json, with its path, size and SHA-256 recorded in the
summary under "detail".

The summary is a strict sub-tree of the detail: keys are only dropped, never computed, so every number in it equals the
detail's number at the same path (tests/test_planner_summary.py checks this on the archived 80f24e5 run, and that the
loop summary rendered from it is byte-identical to the committed one). Dropped:
  - "regret_per_draw" everywhere (the per-draw lists);
  - in every variant except "default": the per-seed "results" tables (per input x rule means), and in the comparisons
    each outcome keeps only "mean" and "sign" (the sign is what the robustness rule uses).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

STORE = Path("C:/data/results_store")
SUMMARY_LIMIT = 1_000_000          # bytes ("< 1 MB"); indented if it fits, else compact


def summary_from_detail(detail: dict) -> dict:
    out = {k: v for k, v in detail.items() if k != "metrics"}
    met = {k: v for k, v in detail["metrics"].items() if k != "variants"}
    variants = {}
    for vname, v in detail["metrics"]["variants"].items():
        if vname == "default":
            per_seed = {}
            for s, r in v["per_seed"].items():
                res = {inp: {rule: {k: x for k, x in rr.items() if k != "regret_per_draw"} for rule, rr in by.items()}
                       for inp, by in r["results"].items()}
                per_seed[s] = {**{k: x for k, x in r.items() if k != "results"}, "results": res}
            variants[vname] = {"per_seed": per_seed, "comparisons": v["comparisons"]}
        else:
            variants[vname] = {
                "per_seed": {s: {k: x for k, x in r.items() if k != "results"} for s, r in v["per_seed"].items()},
                "comparisons": {loop: {c: {k: {"mean": o["mean"], "sign": o["sign"]} for k, o in by.items()}
                                       for c, by in cs.items()} for loop, cs in v["comparisons"].items()}}
    met["variants"] = variants
    out["metrics"] = met
    return out


def store_detail_and_write_summary(detail_path: Path, repo_dir: Path, repo_root: Path, store: Path = STORE) -> dict:
    """Move the detail file written by write_metrics into the store (content-addressed), write the summary to
    repo_dir/metrics.json, and return the "detail" record."""
    raw = Path(detail_path).read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    rel = Path(repo_dir).resolve().relative_to(Path(repo_root).resolve())
    dest = store / rel / f"detail.{sha[:12]}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if Path(detail_path).resolve() != dest.resolve():
        os.replace(detail_path, dest)
    if hashlib.sha256(dest.read_bytes()).hexdigest() != sha:
        raise AssertionError(f"{dest} does not match the detail that was written")
    rec = {"path": str(dest).replace("\\", "/"), "bytes": len(raw), "sha256": sha,
           "format": "full write_metrics payload; the summary is a sub-tree of it (src/planner/summary.py)"}
    summ = {**summary_from_detail(json.loads(raw)), "detail": rec}
    text = json.dumps(summ, indent=1)
    if len(text.encode("utf-8")) > SUMMARY_LIMIT:
        text = json.dumps(summ, separators=(",", ":"))
    if len(text.encode("utf-8")) > SUMMARY_LIMIT:
        raise ValueError(f"summary is {len(text)} B, over {SUMMARY_LIMIT} B")
    Path(repo_dir).mkdir(parents=True, exist_ok=True)
    (Path(repo_dir) / "metrics.json").write_text(text, encoding="utf-8")
    return rec
