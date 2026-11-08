"""Per-building probabilities: same buildings, pixel counts and localised shares as the committed building records."""

import json

import numpy as np
import pytest
import torch

from src.fl.dmg_eval import _building_probs, _building_records, building_probabilities, xview2_evaluate

LABEL = {"features": {"xy": [
    {"wkt": "POLYGON ((0 0, 4 0, 4 4, 0 4, 0 0))", "properties": {"uid": "a", "subtype": "destroyed"}},
    {"wkt": "POLYGON ((6 6, 9 6, 9 9, 6 9, 6 6))", "properties": {"uid": "b", "subtype": "no-damage"}}]}}


def test_building_probs_are_pixel_means_and_agree_with_the_records(tmp_path):
    p = tmp_path / "x_post_disaster.json"
    p.write_text(json.dumps(LABEL))
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4, 12, 12))
    probs = np.exp(z) / np.exp(z).sum(0, keepdims=True)
    lp = (rng.random((12, 12)) < 0.6).astype(np.float32)
    got = _building_probs(p, probs, lp)
    ref = _building_records(p, ((probs.argmax(0) + 1) * lp).astype(np.int64), lp)
    assert got["uid"] == ref["uid"] and got["true"] == ref["true"] and got["n_px"] == ref["n_px"]
    assert [round(f, 3) for f in got["frac_localised"]] == ref["frac_localised"]
    for n in (16, 48, 160, 2000):                          # .xxx5 boundaries: float32 like the records, not float64
        for k in range(n + 1):
            assert round(float(np.float32(k) / np.float32(n)), 3) == round(float(np.float32(np.r_[np.ones(k), np.zeros(n - k)].astype(np.float32).mean())), 3)
    from src.fl.xbd_data import building_instances, post_buildings
    inst = building_instances(post_buildings(p), (12, 12))
    for k in range(2):
        mask = inst == k + 1
        assert got["probs"][k] == pytest.approx(probs[:, mask].mean(1).tolist())
        assert sum(got["probs"][k]) == pytest.approx(1.0)


class _Loader:
    def __init__(self, batches):
        self.batches = batches

    def run(self, keys):
        for key, _, _ in keys:
            for b in self.batches:
                yield key, b


def test_building_probabilities_match_xview2_evaluate_records(tmp_path):
    (tmp_path / "labels").mkdir()
    for pid in ("p0", "p1"):
        (tmp_path / "labels" / f"{pid}_post_disaster.json").write_text(json.dumps(LABEL))
    torch.manual_seed(0)
    post = torch.zeros(2, 12, 12, dtype=torch.long)
    post[:, 0:5, 0:5], post[:, 6:10, 6:10] = 4, 1
    batch = {"pre": torch.randn(2, 3, 12, 12), "post": torch.randn(2, 3, 12, 12), "target": post.clone(),
             "pre_target": (post > 0).long(), "post_target": post, "pair_id": ["p0", "p1"]}
    loc, dmg = torch.nn.Conv2d(3, 1, 3, padding=1), torch.nn.Conv2d(6, 4, 3, padding=1)
    ref = xview2_evaluate(loc, dmg, _Loader([batch]), "test/", ["c"], tmp_path, "cpu")["c"]["buildings"]
    got = building_probabilities(loc, dmg, _Loader([batch]), "test/", ["c"], tmp_path, "cpu")["c"]
    assert got.keys() == ref.keys()
    for pid in ref:
        assert got[pid]["uid"] == ref[pid]["uid"] and got[pid]["n_px"] == ref[pid]["n_px"]
        assert [round(f, 3) for f in got[pid]["frac_localised"]] == ref[pid]["frac_localised"]
        assert all(sum(v) == pytest.approx(1.0, abs=1e-5) for v in got[pid]["probs"])


def test_flatten_rows_and_shapes():
    from experiments.silo2_dmg_probs import flatten
    rec = {"uid": ["a", "b"], "true": ["destroyed", "no-damage"], "n_px": [16, 9], "frac_localised": [0.5, 1.0],
           "probs": [[0.1, 0.2, 0.3, 0.4], [0.7, 0.1, 0.1, 0.1]]}
    single = flatten({"ev-1": {"p0": rec}}, per_model=False)
    assert single["probs"].shape == (2, 4) and list(single["model"]) == ["ev-1", "ev-1"]
    per = flatten({"m1": {"held": {"p0": rec}}, "m2": {"held": {"p0": rec}}}, per_model=True)
    assert len(per["uid"]) == 4 and list(per["model"]) == ["m1", "m1", "m2", "m2"] and set(per["event"]) == {"held"}
