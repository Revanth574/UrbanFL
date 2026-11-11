"""
Compare rerun Silo 1 results (working tree) with a reference copy: the committed version (git rev) or a backup folder.

For every run directory under results/<group> that has a metrics.json in the working tree:
  - prediction files (predictions*.json): byte-identical? If not, per-file share of agreeing predictions (y_pred);
  - metrics.json["metrics"]: equal? If not, every differing numeric leaf with old, new and delta;
  - provenance of the rerun: git commit, dirty flag, embedding-cache SHA-256 (environment block), and of the reference.
A run is "exact" when every prediction file is byte-identical and the metrics are equal; "mismatch" otherwise;
"not_rerun" when its metrics.json is byte-identical to the reference (the file was never rewritten); "new" when the
reference has no such run. Writes one JSON report.

    python -m tools.compare_reruns --group silo1_baselines --ref HEAD --out results/silo1_rerun_check/baselines.json
    python -m tools.compare_reruns --group silo1_unseen --runs per_fold_lr --ref-dir C:/backup/results --out ...
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# The ONLY metrics.json["metrics"] fields allowed to differ in an exact match (user decision 2026-11-10): the commit
# the rerun was made at, and the pointer to the probabilities file that runs since the phase-A change also save.
# Differences in them are still listed in the report (ignored_provenance_diffs); every other field must be equal.
IGNORED_PATHS = ("/training_git/commit", "/probabilities_file")

# Fields that may exist ONLY in the rerun (absent from the original because a later commit added them), each with the
# commit that added it (user decision 2026-11-10). They are reported (allowed_added_fields), never compared. Every
# field of the original must still exist in the rerun and match exactly; any other extra or missing field fails.
ADDED_FIELDS = (
    (r"^/history\[\d+\]/dp/client_delta_norms$", "570941f",
     "per-round per-client update norms, added with the DP clip calibration"),
)


# Timing fields: wall-clock measurements stored INSIDE the results by older writers (user decision 2026-11-10: exactly
# one). A difference, or its absence from a rerun (new writers keep timings in a separate top-level `timing` block),
# is listed in the report (timing_diffs) and never fails the match. Any other field, "time" in its name or not, must
# match exactly.
TIMING_PATHS = (r"^/history\[\d+\]/round_time_s$",)


def is_timing(path: str) -> bool:
    return any(re.match(p, path) for p in TIMING_PATHS)


class _Absent:
    """Marks a key that does not exist (distinct from a stored null)."""
    def __repr__(self):
        return "<absent>"


ABSENT = _Absent()


def added_field_commit(path: str) -> str | None:
    """The commit that added this field, if it is on the allowlist."""
    return next((c for pat, c, _ in ADDED_FIELDS if re.match(pat, path)), None)


def _show(v):
    return "<absent>" if v is ABSENT else v


def _ref_reader(ref: str | None, ref_dir: Path | None):
    """bytes-or-None reader for a repo-relative posix path in the reference."""
    if ref_dir is not None:
        def read(rel: str) -> bytes | None:
            p = ref_dir / rel
            return p.read_bytes() if p.is_file() else None
        return read

    def read(rel: str) -> bytes | None:
        r = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{rel}"], capture_output=True)
        return r.stdout if r.returncode == 0 else None
    return read


def _preds(obj, path=""):
    """{json path: y_pred list} for every y_pred list in a predictions file."""
    out = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "y_pred" and isinstance(v, list):
                out[path or "/"] = v
            else:
                out.update(_preds(v, f"{path}/{k}"))
    return out


def _numeric_diffs(old, new, path=""):
    """[(path, old, new)] for leaves that differ (numbers, strings, structure); a missing key is ABSENT."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new), key=str):
            out += _numeric_diffs(old.get(k, ABSENT), new.get(k, ABSENT), f"{path}/{k}")
        return out
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        out = []
        for i, (a, b) in enumerate(zip(old, new)):
            out += _numeric_diffs(a, b, f"{path}[{i}]")
        return out
    return [] if old == new else [(path, old, new)]


def agreement(old_bytes: bytes, new_bytes: bytes) -> dict:
    """Share of predictions that agree between two predictions files (matched by y_pred location)."""
    old, new = _preds(json.loads(old_bytes)), _preds(json.loads(new_bytes))
    n = same = 0
    missing = sorted(set(old) ^ set(new))
    for k in set(old) & set(new):
        a, b = old[k], new[k]
        if len(a) != len(b):
            missing.append(k)
            continue
        n += len(a)
        same += sum(x == y for x, y in zip(a, b))
    return {"n": n, "agree": same, "share": same / n if n else None, "unmatched": missing}


def cache_sha(payload: dict) -> str | None:
    """Embedding-cache SHA-256 a run recorded (config.environment, where the Silo 1 writers put it); None if none."""
    env = (payload.get("config") or {}).get("environment") or payload.get("environment") or {}
    return (env.get("embedding_cache") or {}).get("sha256")


def compare_run(run_dir: Path, rel: str, read_ref) -> dict:
    new_m_bytes = (run_dir / "metrics.json").read_bytes()
    new_m = json.loads(new_m_bytes)
    ref_m_bytes = read_ref(f"{rel}/metrics.json")
    rec = {"run": rel, "git": new_m.get("git"), "embedding_cache": cache_sha(new_m)}
    if ref_m_bytes is None:
        return {**rec, "status": "new"}
    ref_m = json.loads(ref_m_bytes)
    rec["ref_git"] = ref_m.get("git")
    rec["ref_embedding_cache"] = cache_sha(ref_m)
    if ref_m_bytes == new_m_bytes:
        return {**rec, "status": "not_rerun"}
    files = {}
    for p in sorted(run_dir.glob("predictions*.json")):
        old = read_ref(f"{rel}/{p.name}")
        new = p.read_bytes()
        if old is None:
            files[p.name] = {"status": "new"}
        elif old == new:
            files[p.name] = {"status": "identical"}
        else:
            files[p.name] = {"status": "differs", **agreement(old, new)}
    all_diffs = _numeric_diffs(ref_m.get("metrics"), new_m.get("metrics"))
    added = [(p, b) for p, a, b in all_diffs if p not in IGNORED_PATHS and a is ABSENT and added_field_commit(p)]
    added_paths = {p for p, _ in added}
    diffs = [d for d in all_diffs if d[0] not in IGNORED_PATHS and d[0] not in added_paths and not is_timing(d[0])]
    rec["ignored_provenance_diffs"] = [{"path": p, "old": _show(a), "new": _show(b)} for p, a, b in all_diffs
                                       if p in IGNORED_PATHS]
    rec["timing_diffs"] = [{"path": p, "old": _show(a), "new": _show(b)} for p, a, b in all_diffs if is_timing(p)]
    rec["allowed_added_fields"] = [{"path": p, "added_in": added_field_commit(p)} for p, _ in added]
    rec["prediction_files"] = files
    rec["metric_diffs"] = [{"path": p, "old": _show(a), "new": _show(b),
                            **({"delta": b - a} if isinstance(a, (int, float)) and isinstance(b, (int, float))
                               and not isinstance(a, bool) else {})} for p, a, b in diffs]
    exact = not diffs and all(f["status"] == "identical" for f in files.values())
    rec["status"] = "exact" if exact else "mismatch"
    return rec


def family(rel: str) -> str:
    """Run family: seed and held-out event folded, e.g. silo1_unseen/fedavg_E1_holdout-*_seed*."""
    return re.sub(r"holdout-[^/]*?_(seed|lr)", r"holdout-*_\1", re.sub(r"seed\d+", "seed*", rel))


def compare_group(group: str, read_ref, runs: list[str] | None = None, results: Path | None = None) -> dict:
    results = results or REPO / "results"
    base = results / group
    dirs = sorted(p.parent for p in base.rglob("metrics.json"))
    if runs:
        dirs = [d for d in dirs if any(d.relative_to(base).as_posix().startswith(r) for r in runs)]
    recs = [compare_run(d, d.relative_to(results.parent).as_posix(), read_ref) for d in dirs]
    fams: dict[str, dict] = {}
    for r in recs:
        f = fams.setdefault(family(r["run"]), {"exact": 0, "mismatch": 0, "not_rerun": 0, "new": 0})
        f[r["status"]] += 1
    totals = {s: sum(f[s] for f in fams.values()) for s in ("exact", "mismatch", "not_rerun", "new")}
    return {"group": group, "totals": totals, "families": fams, "runs": recs}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, help="results/<group>, e.g. silo1_baselines")
    ap.add_argument("--runs", nargs="+", default=None, help="only run dirs whose path under the group starts so")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--ref", help="git revision holding the reference results (e.g. HEAD)")
    src.add_argument("--ref-dir", type=Path, help="folder laid out like the repo root (results/<group>/...)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-exact", action="store_true", help="exit 1 unless every run is exact")
    a = ap.parse_args(argv)
    ref_desc = {"ref": a.ref} if a.ref else {"ref_dir": str(a.ref_dir)}
    if a.ref:
        sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", a.ref], capture_output=True, text=True).stdout.strip()
        ref_desc["ref_commit"] = sha
    report = {**ref_desc, **compare_group(a.group, _ref_reader(a.ref, a.ref_dir), a.runs)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{a.group}: {report['totals']}")
    for fam, c in report["families"].items():
        print(f"  {fam}: {c}")
    bad = report["totals"]["mismatch"] + report["totals"]["not_rerun"]
    return 1 if a.require_exact and bad else 0


if __name__ == "__main__":
    sys.exit(main())
