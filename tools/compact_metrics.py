"""
Keep a run's metrics.json under the 5 MB limit for files in git without losing anything: the run's original file is
copied byte-for-byte to C:/data/results_store/<repo-relative dir>/metrics.<sha12>.json, and the repo copy is the same
JSON re-serialised without indentation (json.loads of both is equal; checked before writing). A sidecar
`metrics_store.json` records the store path and both SHA-256 values.

    python -m tools.compact_metrics <source metrics.json> <repo results dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

STORE = Path("C:/data/results_store")
LIMIT = 5 * 2**20


def compact(src: Path, dst_dir: Path, repo: Path, store: Path = STORE) -> dict:
    raw = src.read_bytes()
    data = json.loads(raw)
    small = json.dumps(data, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if json.loads(small) != data:
        raise AssertionError("compact JSON differs from the original")
    if len(small) > LIMIT:
        raise ValueError(f"still {len(small)} B after compaction; move per-draw data out instead")
    sha = hashlib.sha256(raw).hexdigest()
    rel = dst_dir.resolve().relative_to(repo.resolve())
    kept = store / rel / f"metrics.{sha[:12]}.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    if not kept.exists():
        shutil.copyfile(src, kept)
    if hashlib.sha256(kept.read_bytes()).hexdigest() != sha:
        raise AssertionError(f"{kept} does not match the original")
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "metrics.json").write_bytes(small)
    rec = {"original": str(kept).replace("\\", "/"), "original_bytes": len(raw), "original_sha256": sha,
           "repo_copy_bytes": len(small), "repo_copy_sha256": hashlib.sha256(small).hexdigest(),
           "note": "repo copy = the original re-serialised without indentation; json.loads of both is equal"}
    (dst_dir / "metrics_store.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst_dir", type=Path)
    a = ap.parse_args()
    print(json.dumps(compact(a.src, a.dst_dir, Path(__file__).resolve().parents[1]), indent=1))


if __name__ == "__main__":
    main()
