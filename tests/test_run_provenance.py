"""Run provenance (decision of 2026-12-09): git state captured at START from the tree that runs is the provenance;
the write-time state is kept separately; runs launch only from a dedicated linked worktree."""

import json

import pytest

import src.fl.utils as U


def test_start_state_is_the_provenance_and_write_time_state_is_labelled(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "git_info", lambda: {"commit": "b" * 40, "dirty": True})   # someone committed mid-run
    start = {"commit": "a" * 40, "dirty": False, "tree": "C:/dev/UrbanFL-cpu", "linked_worktree": True}
    p = U.write_metrics(tmp_path / "m.json", {"x": 1}, seed=0, config={}, split_sizes={}, runtime_s=1.0,
                        git_start=start)
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["git"]["commit"] == "a" * 40 and d["git"]["captured"] == "start" and d["git"]["linked_worktree"]
    assert d["git_at_write"] == {"commit": "b" * 40, "dirty": True, "captured": "write"}
    assert d["tree_changed_during_run"] is True


def test_unchanged_tree_is_recorded_as_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "git_info", lambda: {"commit": "a" * 40, "dirty": False})
    p = U.write_metrics(tmp_path / "m.json", {}, seed=0, config={}, split_sizes={}, runtime_s=1.0,
                        git_start={"commit": "a" * 40, "dirty": False})
    assert json.loads(p.read_text(encoding="utf-8"))["tree_changed_during_run"] is False


def test_without_a_start_state_the_old_layout_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "git_info", lambda: {"commit": "c" * 40, "dirty": False})
    d = json.loads(U.write_metrics(tmp_path / "m.json", {}, seed=0, config={}, split_sizes={},
                                   runtime_s=1.0).read_text(encoding="utf-8"))
    assert d["git"] == {"commit": "c" * 40, "dirty": False} and "git_at_write" not in d


def test_runs_refuse_the_main_checkout(monkeypatch):
    monkeypatch.setattr(U, "_git_dir_pair", lambda: ("C:/r/.git", "C:/r/.git"))
    with pytest.raises(RuntimeError, match="main checkout"):
        U.require_dedicated_worktree()
    assert U.require_dedicated_worktree(allow_main_tree=True)["linked_worktree"] is False
    monkeypatch.setattr(U, "_git_dir_pair", lambda: ("C:/r/.git/worktrees/cpu", "C:/r/.git"))
    assert U.require_dedicated_worktree()["linked_worktree"] is True


def test_loop_summary_reads_both_provenance_layouts():
    from tools.silo3_loop_summary import provenance
    old = {"metrics": {"training_git": {"commit": "a"}}, "git": {"commit": "b"}}
    new = {"metrics": {}, "git": {"commit": "a"}, "git_at_write": {"commit": "b"}}
    assert provenance(old) == ({"commit": "a"}, {"commit": "b"}) == provenance(new)
