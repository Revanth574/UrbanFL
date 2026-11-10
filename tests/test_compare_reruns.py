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
    _run(new, "g/a_seed0", [0, 1, 2, 3], {"f1": 0.5}, {"environment": {"embedding_cache": "e83f"}})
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


def test_runs_filter_and_family(tmp_path):
    ref, new = tmp_path / "ref", tmp_path / "new"
    for rel in ("g/per_fold_lr/x_seed0", "g/other_seed0"):
        _run(ref, rel, [0, 1, 2, 3], {"f1": 0.5})
        _run(new, rel, [0, 1, 2, 3], {"f1": 0.5}, {"written_at": "later"})
    rep = compare_group("g", _ref_reader(None, ref), runs=["per_fold_lr"], results=new / "results")
    assert [r["run"] for r in rep["runs"]] == ["results/g/per_fold_lr/x_seed0"]
    assert family("silo1_unseen/fedavg_E1_holdout-2013_Pakistan_eq_seed3") == "silo1_unseen/fedavg_E1_holdout-*_seed*"
