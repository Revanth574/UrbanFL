"""Leave-one-event-out prerequisites (docs/LEAVE_PALU_OUT.md): the split filter, separate result directories and
checkpoint tags, the resume signature, the launcher steps, stage-1/stage-2 consistency, and the store writer."""

import json
import sys

import numpy as np
import pytest

from src.fl.checkpoint import CheckpointManager
from src.fl.holdout import (PALU, check_methods, exclude_clients, excluded_pairs, holdout_dir, holdout_signature,
                            holdout_tag)


def _part():
    c = lambda n: {"train": [f"{n}_t{i}" for i in range(3)], "val": [f"{n}_v"], "test": [f"{n}_x"]}  # noqa: E731
    return {"clients": {PALU: c("p"), "a": c("a"), "b": c("b")}, "heldout": {"g": ["g_1"]}}


def test_exclude_moves_the_client_out_of_training_and_keeps_all_its_pairs():
    part = _part()
    out = exclude_clients(part, [PALU])
    assert sorted(out["clients"]) == ["a", "b"] and list(out["excluded"]) == [PALU]
    assert excluded_pairs(out)[PALU] == ["p_t0", "p_t1", "p_t2", "p_v", "p_x"]
    assert PALU in part["clients"] and "excluded" not in part                     # input untouched
    assert exclude_clients(part, []) is part                                       # headline: unchanged object
    with pytest.raises(ValueError, match="not training clients"):
        exclude_clients(part, ["guatemala"])
    with pytest.raises(ValueError, match="nothing to train"):
        exclude_clients(part, [PALU, "a", "b"])


def test_names_and_signature_differ_only_for_holdout_runs():
    assert holdout_dir("silo2_loc", []) == "silo2_loc" and holdout_tag("fedavg", []) == "fedavg"
    assert holdout_signature([]) == {}                      # headline signatures (and their checkpoints) unchanged
    assert holdout_dir("silo2_loc", [PALU]) == "silo2_lpo_loc" and holdout_dir("silo2_dmg", [PALU]) == "silo2_lpo_dmg"
    assert holdout_tag("fedavg", [PALU]) == "lpo_fedavg"
    assert holdout_signature([PALU]) == {"exclude_clients": [PALU]}
    assert holdout_dir("silo2_loc", ["b", "a"]) == "silo2_loc_excl_a+b" and holdout_tag("x", ["b", "a"]) == "excl-a+b_x"
    with pytest.raises(SystemExit):
        check_methods(["local_only"], [PALU])
    check_methods(["local_only", "fedavg_ft"], [])                                 # headline: anything goes


def test_resume_is_refused_when_the_excluded_clients_differ(tmp_path):
    base = {"method": "fedavg", "seed": 0, "commit": "abc"}
    CheckpointManager(tmp_path, 1, signature={**base, **holdout_signature([PALU])}).save({"w": 1}, 1)
    assert CheckpointManager(tmp_path, 1, signature={**base, **holdout_signature([PALU])}).load_latest()["w"] == 1
    for other in ([], ["socal-fire"], [PALU, "socal-fire"]):
        with pytest.raises(ValueError, match="refusing to resume"):
            CheckpointManager(tmp_path, 1, signature={**base, **holdout_signature(other)}).load_latest()


def test_real_split_without_palu():
    from src.fl.partition_xbd import load_xbd_partition, split_path
    if not split_path(0).exists():
        pytest.skip("split file missing")
    full = load_xbd_partition(0)
    out = exclude_clients(full, [PALU])
    assert len(out["clients"]) == len(full["clients"]) - 1 and PALU not in out["clients"]
    n = sum(len(full["clients"][PALU][s]) for s in ("train", "val", "test"))
    assert len(excluded_pairs(out)[PALU]) == n == 112                              # all Palu pairs (plan: 112)
    assert out["heldout"] == full["heldout"]


def test_launcher_steps():
    from experiments.silo2_campaign import holdout_steps
    loc = holdout_steps("silo2_loc", [PALU], (0, 1), ["--smoke", "4"])
    assert [n for n, _ in loc] == ["centralized_seed0", "fedavg_seed0", "centralized_seed1", "fedavg_seed1"]
    assert all(a[-2:] == ["--exclude-clients", PALU] and "--smoke" in a for _, a in loc)
    assert not any("--lr-sweep" in a for _, a in loc)
    dmg = holdout_steps("silo2_dmg", [PALU], (0,))
    assert dmg[-1] == ("building_probs_all_pairs", ["--building-probs", "--seeds", "0", "--exclude-clients", PALU])


def test_cli_refuses_non_holdout_methods(monkeypatch):
    from experiments import silo2_dmg, silo2_loc
    for mod in (silo2_loc, silo2_dmg):
        monkeypatch.setattr(sys, "argv", ["x", "--method", "local_only", "--exclude-clients", PALU])
        with pytest.raises(SystemExit):
            mod.main()
    monkeypatch.setattr(sys, "argv", ["x", "--lr-sweep", "--exclude-clients", PALU])
    with pytest.raises(SystemExit):
        silo2_loc.main()


def test_stage2_refuses_a_stage1_source_with_other_exclusions(tmp_path):
    from experiments.silo2_dmg import stage1_source
    run = tmp_path / "fedavg_seed0"
    run.mkdir()
    rec = {"metrics": {"checkpoint_dir": "C:/x", "training_git": {"commit": "abc"}}, "config": {"exclude_clients": []}}
    (run / "metrics.json").write_text(json.dumps(rec), encoding="utf-8")
    assert stage1_source("fedavg", 0, tmp_path)["best_model"].endswith("best_model.pt")
    with pytest.raises(ValueError, match="excluded"):
        stage1_source("fedavg", 0, tmp_path, exclude=[PALU])
    del rec["config"]                                     # runs from before the flag count as excluding nothing
    (run / "metrics.json").write_text(json.dumps(rec), encoding="utf-8")
    assert stage1_source("fedavg", 0, tmp_path)["training_commit"] == "abc"


def test_save_arrays_keeps_dtypes_and_records_the_hash(tmp_path):
    from src.fl.probs import STORE_KEY, load_probabilities, save_arrays, store_records
    run = tmp_path / "repo" / "results" / "r"
    run.mkdir(parents=True)
    arr = {"pair_id": np.array(["p1", "p2"]), "n_px": np.array([3, 4], np.int64),
           "probs": np.array([[0.1, 0.2, 0.3, 0.4], [np.nan] * 4], np.float32)}
    rec = save_arrays(run / "probs.npz", arr, root=tmp_path / "store", repo=tmp_path / "repo")
    assert not (run / "probs.npz").exists() and rec["logical"] == "results/r/probs.npz"
    (run / "metrics.json").write_text(json.dumps({"metrics": store_records(a=rec)}), encoding="utf-8")
    back = load_probabilities(run / "probs.npz")
    assert back["pair_id"].tolist() == ["p1", "p2"] and back["n_px"].dtype == np.int64
    np.testing.assert_array_equal(back["probs"], arr["probs"])
    assert STORE_KEY in store_records(a=rec)
    with pytest.raises(TypeError):
        save_arrays(run / "bad.npz", {"x": np.array([{"a": 1}], dtype=object)}, root=tmp_path / "store",
                    repo=tmp_path / "repo")
