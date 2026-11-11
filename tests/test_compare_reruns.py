"""Rerun comparison: exact, mismatch (with agreement and metric deltas), not rerun, new."""

import json

from tools.compare_reruns import _ref_reader, compare_group, family


def _run(root, rel, preds, metrics, extra=None):
    d = root / "results" / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "predictions.json").write_text(json.dumps({"ev": {"y_true": [0, 1, 2, 3], "y_pred": preds}}))
    (d / "metrics.json").write_text(json.dumps({"metrics": metrics, "git": {"commit": "x"}, **(extra or {})}))


def test_statuses_agreement_and_deltas(tmp_path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    _run(ref, "g/a_seed0", [0, 1, 2, 3], {"f1": 0.5})
    _run(new, "g/a_seed0", [0, 1, 2, 3], {"f1": 0.5},
         {"config": {"environment": {"embedding_cache": {"sha256": "e83f"}}}})
    _run(ref, "g/b_seed0", [0, 1, 2, 3], {"f1": 0.5})
    _run(new, "g/b_seed0", [0, 1, 0, 3], {"f1": 0.4})
    _run(ref, "g/c_seed0", [0, 0, 0, 0], {"f1": 0.1})
    (new / "results" / "g" / "c_seed0").mkdir(parents=True)
    for f in ("predictions.json", "metrics.json"):
        (new / "results" / "g" / "c_seed0" / f).write_bytes((ref / "results" / "g" / "c_seed0" / f).read_bytes())
    _run(new, "g/d_seed0", [1, 1, 1, 1], {"f1": 0.2})
    rep = compare_group("g", _ref_reader(None, ref), results=new / "results")
    by = {r["run"]: r for r in rep["runs"]}
    assert by["results/g/a_seed0"]["status"] == "exact" and by["results/g/a_seed0"]["embedding_cache"] == "e83f"
    b = by["results/g/b_seed0"]
    assert b["status"] == "mismatch"
    assert b["prediction_files"]["predictions.json"]["agree"] == 3 and b["prediction_files"]["predictions.json"]["n"] == 4
    assert b["metric_diffs"][0]["path"] == "/f1" and abs(b["metric_diffs"][0]["delta"] + 0.1) < 1e-12
    assert by["results/g/c_seed0"]["status"] == "not_rerun"
    assert by["results/g/d_seed0"]["status"] == "new"
    assert rep["totals"] == {"exact": 1, "mismatch": 1, "not_rerun": 1, "new": 1}


def test_only_the_two_listed_provenance_fields_are_ignored(tmp_path):
    from tools.compare_reruns import IGNORED_PATHS
    assert IGNORED_PATHS == ("/training_git/commit", "/probabilities_file")
    ref, new = tmp_path / "ref", tmp_path / "new"
    base = {"f1": 0.5, "training_git": {"commit": "a" * 40, "dirty": False}}
    _run(ref, "g/a_seed0", [0, 1, 2, 3], base)
    _run(new, "g/a_seed0", [0, 1, 2, 3], {**base, "training_git": {"commit": "b" * 40, "dirty": False},
                                          "probabilities_file": "probabilities.npz"})
    _run(ref, "g/b_seed0", [0, 1, 2, 3], base)
    _run(new, "g/b_seed0", [0, 1, 2, 3], {**base, "training_git": {"commit": "a" * 40, "dirty": True}})
    _run(ref, "g/c_seed0", [0, 1, 2, 3], base)
    _run(new, "g/c_seed0", [0, 1, 2, 3], {**base, "probabilities": "x"})          # a similar but unlisted name
    by = {r["run"]: r for r in compare_group("g", _ref_reader(None, ref), results=new / "results")["runs"]}
    a = by["results/g/a_seed0"]
    assert a["status"] == "exact" and {d["path"] for d in a["ignored_provenance_diffs"]} == set(IGNORED_PATHS)
    assert by["results/g/b_seed0"]["status"] == "mismatch"                        # dirty flag is not ignored
    assert by["results/g/c_seed0"]["status"] == "mismatch"


def test_added_fields_only_from_the_explicit_allowlist(tmp_path):
    from tools.compare_reruns import ADDED_FIELDS, added_field_commit
    assert [(p, c) for p, c, _ in ADDED_FIELDS] == [(r"^/history\[\d+\]/dp/client_delta_norms$", "570941f")]
    assert added_field_commit("/history[3]/dp/client_delta_norms") == "570941f"
    assert added_field_commit("/dp/client_delta_norms") is None
    ref, new = tmp_path / "ref", tmp_path / "new"
    old = {"f1": 0.5, "history": [{"dp": {"mean_delta_norm": 0.2}}, {"dp": {"mean_delta_norm": 0.3}}]}
    plus = {"f1": 0.5, "history": [{"dp": {"mean_delta_norm": 0.2, "client_delta_norms": [0.1, 0.3]}},
                                   {"dp": {"mean_delta_norm": 0.3, "client_delta_norms": [0.2, 0.4]}}]}
    _run(ref, "g/ok_seed0", [0, 1, 2, 3], old)
    _run(new, "g/ok_seed0", [0, 1, 2, 3], plus)
    _run(ref, "g/extra_seed0", [0, 1, 2, 3], old)
    _run(new, "g/extra_seed0", [0, 1, 2, 3], {**plus, "new_metric": 1.0})                 # unlisted extra field
    _run(ref, "g/missing_seed0", [0, 1, 2, 3], {**old, "gone": 1.0})
    _run(new, "g/missing_seed0", [0, 1, 2, 3], plus)                                     # original field missing
    _run(ref, "g/wrongplace_seed0", [0, 1, 2, 3], old)
    _run(new, "g/wrongplace_seed0", [0, 1, 2, 3], {**plus, "dp": {"client_delta_norms": [1.0]}})
    _run(ref, "g/changed_seed0", [0, 1, 2, 3], old)
    _run(new, "g/changed_seed0", [0, 1, 2, 3], {**plus, "f1": 0.6})
    _run(ref, "g/nullkept_seed0", [0, 1, 2, 3], {**old, "x": None})
    _run(new, "g/nullkept_seed0", [0, 1, 2, 3], plus)                                    # stored null != absent
    by = {r["run"].split("/")[-1]: r for r in compare_group("g", _ref_reader(None, ref), results=new / "results")["runs"]}
    assert by["ok_seed0"]["status"] == "exact"
    assert by["ok_seed0"]["allowed_added_fields"] == [{"path": f"/history[{i}]/dp/client_delta_norms",
                                                      "added_in": "570941f"} for i in (0, 1)]
    for name in ("extra_seed0", "missing_seed0", "wrongplace_seed0", "changed_seed0", "nullkept_seed0"):
        assert by[name]["status"] == "mismatch", name
    assert by["missing_seed0"]["metric_diffs"] == [{"path": "/gone", "old": 1.0, "new": "<absent>"}]


def test_exactly_one_timing_field_is_listed_but_never_fails(tmp_path):
    from tools.compare_reruns import TIMING_PATHS, is_timing
    assert TIMING_PATHS == (r"^/history\[\d+\]/round_time_s$",)
    assert is_timing("/history[7]/round_time_s") and not is_timing("/round_time_s")
    assert not is_timing("/history[7]/eval_time_s") and not is_timing("/history[7]/round_time_s/x")
    ref, new = tmp_path / "ref", tmp_path / "new"
    old = {"f1": 0.5, "history": [{"loss": 1.0, "round_time_s": 0.0}, {"loss": 0.9, "round_time_s": 0.81}]}
    _run(ref, "g/diff_seed0", [0, 1, 2, 3], old)
    _run(new, "g/diff_seed0", [0, 1, 2, 3], {"f1": 0.5, "history": [{"loss": 1.0, "round_time_s": 0.0},
                                                                    {"loss": 0.9, "round_time_s": 1.27}]})
    _run(ref, "g/moved_seed0", [0, 1, 2, 3], old)                     # new writers: timings outside the results
    _run(new, "g/moved_seed0", [0, 1, 2, 3], {"f1": 0.5, "history": [{"loss": 1.0}, {"loss": 0.9}]})
    _run(ref, "g/othertime_seed0", [0, 1, 2, 3], {**old, "history": [{"loss": 1.0, "eval_time_s": 0.1}]})
    _run(new, "g/othertime_seed0", [0, 1, 2, 3], {**old, "history": [{"loss": 1.0, "eval_time_s": 0.2}]})
    _run(ref, "g/toptime_seed0", [0, 1, 2, 3], {**old, "round_time_s": 1.0})
    _run(new, "g/toptime_seed0", [0, 1, 2, 3], {**old, "round_time_s": 2.0})
    _run(ref, "g/lossdiff_seed0", [0, 1, 2, 3], old)
    _run(new, "g/lossdiff_seed0", [0, 1, 2, 3], {"f1": 0.5, "history": [{"loss": 1.0, "round_time_s": 0.0},
                                                                        {"loss": 0.8, "round_time_s": 0.81}]})
    by = {r["run"].split("/")[-1]: r for r in compare_group("g", _ref_reader(None, ref), results=new / "results")["runs"]}
    assert by["diff_seed0"]["status"] == "exact"
    assert by["diff_seed0"]["timing_diffs"] == [{"path": "/history[1]/round_time_s", "old": 0.81, "new": 1.27}]
    assert by["moved_seed0"]["status"] == "exact" and len(by["moved_seed0"]["timing_diffs"]) == 2
    for name in ("othertime_seed0", "toptime_seed0", "lossdiff_seed0"):
        assert by[name]["status"] == "mismatch", name


def test_runner_keeps_wall_clock_out_of_history():
    import torch
    from src.fl.runner import ClientData, run_fl
    g = torch.Generator().manual_seed(0)
    X, y = torch.randn(40, 8, generator=g), torch.randint(0, 3, (40,), generator=g)
    res = run_fl("fedavg", [ClientData("a", X, y, X, y, X, y), ClientData("b", X, y, X, y, X, y)], 3, 1, 0.1, 8, 1.0,
                 0, n_classes=3, head={"hidden": 4, "dropout": 0.0})
    assert all("round_time_s" not in h for h in res["history"])
    assert len(res["round_times_s"]) == 3 and all(t >= 0 for t in res["round_times_s"])


def test_write_metrics_puts_timing_outside_the_results(tmp_path):
    from src.fl.utils import write_metrics
    p = write_metrics(tmp_path / "m.json", {"f1": 0.5}, seed=0, config={}, split_sizes={}, runtime_s=1.0,
                      timing={"round_s": [0.1, 0.2]})
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["timing"] == {"round_s": [0.1, 0.2]} and "timing" not in d["metrics"]
    q = write_metrics(tmp_path / "n.json", {"f1": 0.5}, seed=0, config={}, split_sizes={}, runtime_s=1.0)
    assert "timing" not in json.loads(q.read_text(encoding="utf-8"))


def test_runs_filter_and_family(tmp_path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    for rel in ("g/per_fold_lr/x_seed0", "g/other_seed0"):
        _run(ref, rel, [0, 1, 2, 3], {"f1": 0.5})
        _run(new, rel, [0, 1, 2, 3], {"f1": 0.5}, {"written_at": "later"})
    rep = compare_group("g", _ref_reader(None, ref), runs=["per_fold_lr"], results=new / "results")
    assert [r["run"] for r in rep["runs"]] == ["results/g/per_fold_lr/x_seed0"]
    assert family("silo1_unseen/fedavg_E1_holdout-2013_Pakistan_eq_seed3") == "silo1_unseen/fedavg_E1_holdout-*_seed*"
