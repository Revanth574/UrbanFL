"""Planner summary writer (2026-12-09): the summary regenerated from the archived 80f24e5 detail reproduces every
committed number exactly, is a strict sub-tree of the detail, renders the committed loop summary byte-for-byte, and
is under 1 MB."""

import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from src.planner.summary import SUMMARY_LIMIT, store_detail_and_write_summary, summary_from_detail
from tools.silo3_loop_summary import summarise

REPO = Path(__file__).resolve().parents[1]
RUN = "results/silo3_plan/palu-tsunami/e2e"
ARCHIVE = Path("C:/data/results_store/results/silo3_plan/palu-tsunami/e2e/metrics.45000e0abc39.json")


def _show(rev_path: str) -> bytes:
    r = subprocess.run(["git", "show", rev_path], cwd=REPO, capture_output=True)
    if r.returncode != 0:
        pytest.skip(f"git show {rev_path} unavailable")
    return r.stdout


@pytest.fixture(scope="module")
def detail_80f24e5() -> dict:
    """The committed 80f24e5 metrics.json: the original re-serialised losslessly (its archived original, when present,
    must parse to the same content and match the recorded SHA-256)."""
    d = json.loads(_show(f"80f24e5:{RUN}/metrics.json"))
    if ARCHIVE.exists():
        rec = json.loads(_show(f"80f24e5:{RUN}/metrics_store.json"))
        raw = ARCHIVE.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == rec["original_sha256"]
        assert json.loads(raw) == d
    return d


def _leaves(o, path=()):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _leaves(v, path + (i,))
    else:
        yield path, o


def _get(o, path):
    for k in path:
        o = o[k]
    return o


def test_every_summary_number_equals_the_committed_number(detail_80f24e5):
    s = summary_from_detail(detail_80f24e5)
    n = 0
    for path, v in _leaves(s):
        assert _get(detail_80f24e5, path) == v, path
        n += 1
    assert n > 10_000
    assert len(json.dumps(s, separators=(",", ":")).encode("utf-8")) < SUMMARY_LIMIT     # the writer's fallback form


def test_the_loop_summary_from_the_summary_is_byte_identical_to_the_committed_one(detail_80f24e5):
    committed = _show(f"80f24e5:{RUN}/loop_summary.md").decode("utf-8").replace("\r\n", "\n")
    assert summarise(summary_from_detail(detail_80f24e5)) == committed


def test_store_moves_the_detail_and_records_its_hash(tmp_path):
    repo = tmp_path / "repo"
    pending = tmp_path / "store" / "results" / "x" / "detail.pending.json"
    pending.parent.mkdir(parents=True)
    detail = {"metrics": {"variants": {"default": {"per_seed": {"0": {"zones": 3, "results": {"a": {"closed": {
        "regret": {"u": 1.0}, "regret_per_draw": {"u": [1.0, 1.0]}}}}}}, "comparisons": {}}}}, "seed": 0}
    pending.write_text(json.dumps(detail, indent=1), encoding="utf-8")
    raw = pending.read_bytes()
    rec = store_detail_and_write_summary(pending, repo / "results" / "x", repo, store=tmp_path / "store")
    kept = Path(rec["path"])
    assert kept.read_bytes() == raw and rec["sha256"] == hashlib.sha256(raw).hexdigest() and not pending.exists()
    summ = json.loads((repo / "results" / "x" / "metrics.json").read_text(encoding="utf-8"))
    assert summ["detail"]["sha256"] == rec["sha256"]
    assert "regret_per_draw" not in summ["metrics"]["variants"]["default"]["per_seed"]["0"]["results"]["a"]["closed"]
