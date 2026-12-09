"""Compacting a large metrics.json is lossless and keeps the original byte-for-byte in the store."""

import hashlib
import json

from tools.compact_metrics import compact


def test_compact_is_lossless_and_the_original_is_kept(tmp_path):
    repo = tmp_path / "repo"
    src = tmp_path / "run" / "metrics.json"
    src.parent.mkdir()
    payload = {"a": [1, 2.5, None], "b": {"c": "ü"}}
    src.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    rec = compact(src, repo / "results" / "x", repo, store=tmp_path / "store")
    out = repo / "results" / "x" / "metrics.json"
    assert json.loads(out.read_bytes()) == payload and out.stat().st_size < src.stat().st_size
    kept = tmp_path / "store" / "results" / "x" / f"metrics.{rec['original_sha256'][:12]}.json"
    assert kept.read_bytes() == src.read_bytes()
    assert rec["original_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
