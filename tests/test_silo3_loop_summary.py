"""The loop summary reads only the run's metrics.json and reports mean +- sd over seeds of per-seed draw means."""

from tools.silo3_loop_summary import _ms


def test_mean_and_sd_over_seeds_use_ddof_1_and_skip_missing():
    assert _ms([1.0, 2.0, 3.0]) == "2.00 ± 1.00"
    assert _ms([None, 4.0, 6.0]) == "5.00 ± 1.41"
    assert _ms([None]) == "n/a"
