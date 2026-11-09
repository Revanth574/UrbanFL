"""The baselines summary carries a provenance string next to the method rows; the table must skip it."""

from experiments.silo1_baselines import print_table


def test_print_table_skips_provenance_entries(capsys):
    cell = {"mean": 0.5, "std": 0.01, "values": [0.49, 0.51]}
    print_table({"embedding_cache_sha256": "e83f",
                 "centralized": {"n_seeds": 2, "pooled_test_macro_f1": cell, "pooled_test_accuracy": cell,
                                 "client_mean_macro_f1": cell}})
    out = capsys.readouterr().out
    assert "centralized" in out and "e83f" not in out
