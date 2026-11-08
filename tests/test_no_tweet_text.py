"""Guard: tweet texts are never tracked in git.

QCRI's CrisisNLP terms: "You will keep the contents of these dataset(s) confidential (you can always share the
tweet-ids)". HumAID texts are CC BY-NC-SA 4.0 and are not redistributed here either. The repository keeps tweet IDs,
labels and split files only; the raw files live outside it (src/fl/partition.crisisnlp_root, docs/EXTERNAL_DATA.md).
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

from src.fl.partition import REPO_ROOT

TEXT_EXT = (".tsv", ".csv", ".json", ".jsonl", ".txt", ".md", ".py", ".ps1", ".html", ".js", ".ts", ".tsx")
MAX_BYTES = 30 * 2**20
TEXT_COLUMNS = {"tweet_text", "text", "full_text"}
JSON_TEXT_KEY = re.compile(r'"(tweet_text|full_text|text)"\s*:\s*"')
FORBIDDEN_PATHS = (re.compile(r"(^|/)CrisisNLP_labeled_data", re.I), re.compile(r"(^|/)crisis_reports\.json$"),
                   re.compile(r"(^|/)HumAID", re.I))


def tracked_files() -> list[str]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode("utf-8").split("\0") if p]


def test_no_raw_tweet_files_are_tracked():
    bad = [p for p in tracked_files() if any(rx.search(p) for rx in FORBIDDEN_PATHS)]
    assert not bad, f"raw tweet files are tracked (move them to C:/data/external, see docs/EXTERNAL_DATA.md): {bad[:5]}"


def test_no_tracked_table_or_json_has_a_text_field():
    bad = []
    for p in tracked_files():
        path = REPO_ROOT / p
        if not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        if p.endswith((".tsv", ".csv")):
            head = path.open(encoding="utf-8", errors="replace").readline()
            cols = {c.strip().strip('"').lower() for c in re.split(r"[\t,]", head)}
            if cols & TEXT_COLUMNS:
                bad.append(p)
        elif p.endswith((".json", ".jsonl")) and (p.startswith(("data/", "results/", "frontend/public/"))):
            if JSON_TEXT_KEY.search(path.read_text(encoding="utf-8", errors="replace")):
                bad.append(p)
    assert not bad, f"tracked files carry a tweet-text field: {bad[:5]}"


def _sample_tweets(root: Path, n: int = 400) -> list[str]:
    import pandas as pd
    texts = []
    for tsv in sorted(root.glob("*/*.tsv")):
        df = pd.read_csv(tsv, sep="\t", dtype=str, quoting=3, encoding="utf-8")
        t = [s for s in df["tweet_text"].dropna() if len(s) >= 50]
        texts += t[:: max(1, len(t) // (n // 12 + 1))][: n // 12 + 1]
    return texts


def test_no_tracked_file_contains_a_crisisnlp_tweet():
    from src.fl.config import ConfigError
    from src.fl.partition import crisisnlp_root
    try:
        root = crisisnlp_root()
    except ConfigError:
        pytest.skip("crisisnlp_root not configured on this machine")
    samples = _sample_tweets(root)
    assert len(samples) > 100
    hits = []
    for p in tracked_files():
        path = REPO_ROOT / p
        if not p.endswith(TEXT_EXT) or not path.is_file() or path.stat().st_size > MAX_BYTES:
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        hits += [(p, s[:40]) for s in samples if s in content]
    assert not hits, f"CrisisNLP tweet text found in tracked files: {hits[:5]}"


def test_ids_tables_carry_ids_and_labels_only():
    ids_dir = REPO_ROOT / "data" / "crisisnlp_ids"
    files = sorted(ids_dir.glob("*.tsv"))
    if not files:
        pytest.skip("data/crisisnlp_ids not generated yet (tools/export_crisisnlp_ids.py)")
    for f in files:
        assert f.open(encoding="utf-8").readline().rstrip("\n").split("\t") == ["tweet_id", "label"], f.name
    meta = json.loads((ids_dir / "manifest.json").read_text(encoding="utf-8"))
    assert meta["text_included"] is False
