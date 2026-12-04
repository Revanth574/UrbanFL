"""CLAUDE.md rule (2026-12-05): no new binary outputs or files > 5 MB in git (.npz, .pt, .graphml, .gpickle, .tif); they
live under C:\\data with SHA-256 in a manifest. Small figure PNGs stay.

Files already tracked at RULE_BASE (the last commit on major before the rule) are grandfathered: the 498
probabilities.npz files are read by current code (precision@k), and the large JSONs are cited results. Anything that
is not in that tree fails. The three legacy prototype binaries were untracked by the rule's commit (copies under
C:\\data\\legacy_prototype, see docs/LEGACY_BINARIES.md)."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULE_BASE = "4b23202"
LIMIT = 5 * 1024 * 1024
BINARY_SUFFIXES = {".npz", ".pt", ".pth", ".graphml", ".gpickle", ".pkl", ".tif", ".tiff"}
UNTRACKED_LEGACY = ("data/real/istanbul_roads.gpickle", "data/palu_real/palu_network.graphml",
                    "data/real/tur_pd_2020_1km_UNadj.tif")


def _git_names(*args: str) -> list[str]:
    out = subprocess.run(["git", *args, "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def test_no_new_large_or_binary_files_are_tracked():
    grandfathered = set(_git_names("ls-tree", "-r", "--name-only", RULE_BASE)) - set(UNTRACKED_LEGACY)
    bad = []
    for rel in _git_names("ls-files"):
        if rel in grandfathered:
            continue
        path = ROOT / rel
        if not path.is_file():                      # deleted in the working tree, not yet committed
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            bad.append(f"{rel} (binary type)")
        elif path.stat().st_size > LIMIT:
            bad.append(f"{rel} ({path.stat().st_size / 1e6:.1f} MB)")
    assert not bad, "store these under C:\\data with SHA-256 in a manifest instead: " + ", ".join(bad)


def test_legacy_prototype_binaries_are_no_longer_tracked():
    tracked = set(_git_names("ls-files"))
    assert not tracked & set(UNTRACKED_LEGACY)
