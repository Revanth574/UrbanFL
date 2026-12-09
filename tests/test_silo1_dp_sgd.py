"""The record-level DP-SGD grid is exactly the pre-registered one and reuses the committed non-private lrs."""

from experiments.silo1_dp_sgd import BATCH, CONFIGS, ROUNDS, method_lr


def test_grid_is_the_preregistered_one():
    dp = {k: v for k, v in CONFIGS.items() if v["target_epsilon"] is not None}
    assert len(dp) == 3 * 3 * 2                                    # methods x eps* {1, 3, 8} x C {0.1, 1.0}
    assert {v["target_epsilon"] for v in dp.values()} == {1.0, 3.0, 8.0}
    assert {v["clip"] for v in dp.values()} == {0.1, 1.0}
    assert sorted(k for k in CONFIGS if k.startswith("np_uniform_")) == [
        "np_uniform_centralized", "np_uniform_fedavg", "np_uniform_local_only"]
    assert BATCH == 64 and ROUNDS == {"fedavg": 100, "local_only": 100, "centralized": 100}


def test_lrs_come_from_the_committed_nonprivate_sweeps():
    assert method_lr("fedavg") == 0.1 and method_lr("local_only") == 0.1 and method_lr("centralized") == 0.01
