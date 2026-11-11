"""Explicit thread counts (user decision 2026-11-11): every entry point defaults to 4 threads, sets them, and every
metrics.json records the count in force."""

import argparse
import json
import re
from pathlib import Path

import pytest
import torch

from src.fl.utils import DEFAULT_THREADS, add_threads_arg, apply_threads, write_metrics

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
CURRENT = re.compile(r"^(silo[123]_.*|make_figures|comm_cost)\.py$")       # legacy scripts are deprecated


def test_default_is_four_and_applied():
    assert DEFAULT_THREADS == 4
    ap = argparse.ArgumentParser()
    add_threads_arg(ap)
    assert ap.parse_args([]).threads == 4 and ap.parse_args(["--threads", "2"]).threads == 2
    before = torch.get_num_threads()
    try:
        assert apply_threads(3) == 3 and torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
    for bad in (0, -1, None):
        with pytest.raises(ValueError):
            apply_threads(bad)


def test_write_metrics_records_the_thread_count(tmp_path):
    p = write_metrics(tmp_path / "m.json", {"f1": 0.5}, seed=0, config={}, split_sizes={}, runtime_s=1.0)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["torch_threads"] == torch.get_num_threads() and "torch_threads" not in d["metrics"]


def test_every_current_torch_entry_point_sets_explicit_threads():
    checked = []
    for p in sorted(EXPERIMENTS.glob("*.py")):
        if not CURRENT.match(p.name):
            continue
        src = p.read_text(encoding="utf-8")
        if "parse_args(" not in src or not re.search(r"^\s*(import torch|from torch)", src, flags=re.M):
            continue
        checked.append(p.name)
        assert "add_threads_arg(ap)" in src and "apply_threads(args.threads)" in src, p.name
        assert 'add_argument("--threads"' not in src, f"{p.name}: use add_threads_arg (default {DEFAULT_THREADS})"
    assert {"silo1_baselines.py", "silo1_fl.py", "silo1_dp.py", "silo1_unseen.py", "silo1_embed_cache.py",
            "silo2_loc.py", "silo2_dmg.py"} <= set(checked)
