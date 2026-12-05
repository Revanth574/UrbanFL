"""Hold-out cost estimate: read from committed runs only; scales by the kept share of training pairs."""

import pytest

from tools.estimate_holdout_cost import estimate


def test_estimate_scales_measured_runtimes_by_the_kept_training_share():
    e = estimate("freeze-silo12", "palu-tsunami")
    for s, r in e["per_seed"].items():
        assert 0 < r["train_fraction_kept"] < 1
        assert r["estimated_h"] == pytest.approx(sum(r["measured_full_run_h"].values()) * r["train_fraction_kept"])
    assert e["gpu_hours_total"] == pytest.approx(sum(r["estimated_h"] for r in e["per_seed"].values()))
    assert e["kept_checkpoints"] == 12
