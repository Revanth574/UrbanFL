"""Run comparison: a run against itself has no changes; a changed regret and a flipped sign are both reported."""

import copy
import json
import subprocess
from pathlib import Path

import pytest

from src.planner.summary import summary_from_detail
from tools.silo3_compare_runs import compare, render

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def run_80f24e5() -> dict:
    r = subprocess.run(["git", "show", "80f24e5:results/silo3_plan/palu-tsunami/e2e/metrics.json"], cwd=REPO,
                       capture_output=True)
    if r.returncode != 0:
        pytest.skip("80f24e5 run unavailable")
    return summary_from_detail(json.loads(r.stdout))


def test_a_run_against_itself_has_no_changes(run_80f24e5):
    res = compare(run_80f24e5, run_80f24e5)
    assert res["headline_changed"] == [] and res["variant_sign_flips"] == [] and res["robust_conclusion_changes"] == []
    assert res["headline_unchanged"] > 100


def test_changed_regret_and_flipped_sign_are_reported(run_80f24e5):
    new = copy.deepcopy(run_80f24e5)
    met = new["metrics"]
    met["variants"]["default"]["per_seed"]["0"]["results"]["fedavg"]["closed"]["regret"]["untreated_72h"] += 1.0
    c = met["variants"]["speed_factor_x2"]["comparisons"]["closed"]["fedavg_vs_occupancy_only"]["mean_ttt_all_72h_min"]
    c["sign"] = -c["sign"]
    key = "closed/fedavg_vs_occupancy_only/mean_ttt_all_72h_min"
    met["robust_conclusions"][key]["holds_in_all_variants"] = not met["robust_conclusions"][key]["holds_in_all_variants"]
    res = compare(run_80f24e5, new)
    names = [x["name"] for x in res["headline_changed"]]
    assert names == ["regret/closed/fedavg/untreated_72h"]
    assert abs(res["headline_changed"][0]["delta"] - 1.0 / 3) < 1e-9          # mean over 3 seeds
    assert [(f["variant"], f["comparison"]) for f in res["variant_sign_flips"]] == [
        ("speed_factor_x2", "fedavg_vs_occupancy_only")]
    assert [r["key"] for r in res["robust_conclusion_changes"]] == [key]
    md = render(res, "old", "new")
    assert "regret/closed/fedavg/untreated_72h" in md and "speed_factor_x2" in md
