"""Conclusion-change detection: sign flips, significance crossings, verdict / outcome changes, epsilon changes."""

import copy

from tools.silo1_conclusions import dp_changes, unseen_changes


def _unseen():
    test = {"mean": 0.01, "p_paired_t_holm": 0.01, "p_wilcoxon_exact_holm": 0.02, "wins": 9, "losses": 1}
    return {"paired_tests": {"over_events": {"a_minus_b": dict(test)}, "over_seeds": {"a_minus_b": {"mean": 0.02,
                                                                                                   "p_paired_t_holm": 0.001}}},
            "fedavg_vs_centralized_over_events": {"verdict": "comparable", "wins_by_seed_mean": 9,
                                                  "losses_by_seed_mean": 1, "clear": {"fedavg_better": 3},
                                                  "per_event": {"e1": {"outcome": "fedavg_better", "mean_diff": 0.004}}},
            "table": {"m": {"pooled": {"mean": 0.5, "std": 0.01}}}}


def test_unchanged_unseen_has_no_conclusion_change():
    r = unseen_changes(_unseen(), _unseen())
    assert r["conclusion_changes"] == [] and r["table_means"]["m"]["pooled"]["delta"] == 0


def test_unseen_detects_each_kind_of_change():
    new = copy.deepcopy(_unseen())
    new["paired_tests"]["over_events"]["a_minus_b"].update(mean=-0.001, p_paired_t_holm=0.2, wins=4, losses=6)
    new["fedavg_vs_centralized_over_events"]["verdict"] = "centralized better"
    new["fedavg_vs_centralized_over_events"]["per_event"]["e1"] = {"outcome": "noise", "mean_diff": 0.0001}
    ch = unseen_changes(_unseen(), new)["conclusion_changes"]
    assert any("sign" in c for c in ch) and any("significance by p_paired_t_holm" in c for c in ch)
    assert any("wins 9 -> 4" in c for c in ch) and any("verdict" in c for c in ch)
    assert any("per-event outcome e1" in c for c in ch)


def _dp(f1=0.43, eps=96.1, d_local=-0.17, p_local=0.0001):
    return {"rows": {"dp_z1": {"epsilon": eps, "pooled_macro_f1": {"mean": f1},
                               "delta_vs_fedavg_E1": {"mean": -0.2, "p": 0.0001},
                               "delta_vs_local_only": {"mean": d_local, "p": p_local}}}}


def test_check_totals(tmp_path):
    import json
    from tools.silo1_conclusions import check_totals
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"group": "g", "totals": {"exact": 1, "mismatch": 1}, "runs": [
        {"prediction_files": {"predictions.json": {"status": "identical"}}, "metric_diffs": []},
        {"prediction_files": {"predictions.json": {"status": "differs", "share": 0.99}},
         "metric_diffs": [{"path": "/pooled_test_macro_f1", "delta": -0.002}, {"path": "/x", "delta": 5.0}]}]}))
    c = check_totals(p)
    assert c["prediction_files_identical"] == 1 and c["prediction_files"] == 2
    assert c["min_prediction_agreement"] == 0.99 and c["max_abs_pooled_f1_delta"] == 0.002


def test_dp_small_shift_is_not_a_conclusion_change_but_flips_and_epsilon_are():
    r = dp_changes(_dp(), _dp(f1=0.4317))
    assert r["conclusion_changes"] == [] and abs(r["max_abs_pooled_f1_change"] - 0.0017) < 1e-12
    ch = dp_changes(_dp(), _dp(eps=90.0, d_local=0.01, p_local=0.3))["conclusion_changes"]
    assert any("epsilon" in c for c in ch) and any("sign of delta_vs_local_only" in c for c in ch)
    assert any("delta_vs_local_only significance" in c for c in ch)
