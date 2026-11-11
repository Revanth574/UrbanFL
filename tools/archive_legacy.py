"""
Archive the committed Silo 1 runs that used the non-canonical embedding cache (88a4..., CPU fp32 re-encode) before
the reruns replace them (user decision 2026-11-09): every tracked file of the selected run directories, taken from a
git revision, is copied to results/legacy_cache88a4/<same relative path>, and a README with the provenance is written.

    python -m tools.archive_legacy --ref HEAD --runs results/silo1_dp/clip_calibration results/silo1_dp/dp_z0_C0.5_ ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEST = REPO / "results" / "legacy_cache88a4"
CACHE_88A4 = "88a4 (CPU fp32 re-encode of the Silo 1 texts; kept as data/cache/backup_cpu_fp32_20261103_*)"


def tracked_files(ref: str, prefixes: list[str]) -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", ref, "results/"],
                         capture_output=True, text=True, check=True).stdout.split()
    return sorted(f for f in out if any(f.startswith(p) for p in prefixes) and not f.startswith("results/legacy_"))


def archive(ref: str, prefixes: list[str], dest: Path = DEST) -> dict:
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", ref], capture_output=True, text=True,
                         check=True).stdout.strip()
    files = tracked_files(ref, prefixes)
    if not files:
        raise ValueError(f"no tracked files under {prefixes} at {ref}")
    runs, commits = Counter(), {}
    for f in files:
        blob = subprocess.run(["git", "-C", str(REPO), "show", f"{ref}:{f}"], capture_output=True, check=True).stdout
        target = dest / Path(f).relative_to("results")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        run = str(Path(f).parent.relative_to("results")).replace("\\", "/")
        runs[run] += 1
        if Path(f).name == "metrics.json":
            commits[run] = (json.loads(blob).get("git") or {}).get("commit")
    return {"ref": ref, "ref_commit": sha, "n_files": len(files), "runs": dict(runs), "training_commits": commits}


def readme(info: dict, replaced_by: str) -> str:
    by_commit = Counter(info["training_commits"].values())
    n_runs = len(info["training_commits"])                        # directories with a metrics.json
    n_other = len(info["runs"]) - n_runs                          # e.g. the summaries built from those runs
    lines = [
        "# Legacy Silo 1 runs on the non-canonical embedding cache (88a4)", "",
        f"These {n_runs} run directories" + (f" and {n_other} summary location(s)" if n_other else "") +
        f" ({info['n_files']} files) are byte-identical copies of the "
        f"committed versions at `{info['ref_commit']}`. They were trained on the embedding cache {CACHE_88A4}, not "
        "on the canonical Review 1 cache (e83f..., CUDA fp16).", "",
        f"They were replaced in `results/` by reruns on the canonical cache ({replaced_by}). The per-run comparison "
        "(prediction agreement and metric deltas) is in `results/silo1_rerun_check/` (`*_88a4.json`); the "
        "conclusion-change report is `results/silo1_rerun_check/conclusions.json` (rendered in "
        "`docs/SILO1_RERUN_REPORT.md`).", "",
        "Kept for the record only. Do not combine them with canonical-cache runs: the summaries refuse mixed caches.",
        "", "Original training commits: " + ", ".join(f"`{c[:7]}` ({n} runs)" for c, n in sorted(by_commit.items(),
                                                                                              key=str)), ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="HEAD")
    ap.add_argument("--runs", nargs="+", required=True, help="repo-relative path prefixes of the run directories")
    ap.add_argument("--replaced-by", required=True, help="text naming the rerun commit(s)")
    a = ap.parse_args(argv)
    info = archive(a.ref, a.runs)
    (DEST / "README.md").write_text(readme(info, a.replaced_by), encoding="utf-8")
    (DEST / "archive_manifest.json").write_text(json.dumps(info, indent=1) + "\n", encoding="utf-8")
    print(f"archived {info['n_files']} files from {len(info['runs'])} runs at {info['ref_commit'][:7]} -> {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
