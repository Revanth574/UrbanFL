"""Feasibility helpers: label mapping, distance, track parsers (the parser tests skip without the external files)."""

import pytest

import experiments.silo3_feasibility as F
from src.fl.partition import LABELS


def test_humaid_mapping_targets_are_silo1_labels_and_cover_all_humaid_labels():
    assert len(F.HUMAID_TO_SILO1) == 11
    targets = {v for v in F.HUMAID_TO_SILO1.values() if v is not None}
    assert targets <= set(LABELS) and len(targets) == 9                    # every Silo 1 class reachable, once
    assert [k for k, v in F.HUMAID_TO_SILO1.items() if v is None] == ["requests_or_urgent_needs", "dont_know_cant_judge"]


def test_haversine():
    assert F.haversine_km(0, 0, 0, 1) == pytest.approx(111.19, abs=0.05)
    assert F.haversine_km(30.1, -85.6, 30.1, -85.6) == 0


@pytest.mark.skipif(not (F.EXT / "nhc_hurdat2" / "hurdat2-1851-2025-092326.txt").exists(), reason="HURDAT2 not present")
def test_hurdat2_michael():
    pts = F.hurdat2_storm("AL142018")
    assert len(pts) == 38 and pts[0]["time"] == "20181006 1800" and pts[0]["lon"] < 0
    assert any(p["landfall"] for p in pts) and max(p["vmax_kt"] for p in pts) >= 130
    rmw = [p["rmw_nm"] for p in pts]
    assert all(isinstance(v, int) for v in rmw)                            # the RMW column is parsed
    assert sum(v == -999 for v in rmw) >= 0.9 * len(rmw)                  # missing for almost all 2018 points


@pytest.mark.skipif(not (F.EXT / "cira_ebtrk").exists(), reason="EBTRK not present")
def test_ebtrk_michael_has_rmax():
    pts = F.ebtrk_storm("AL142018")
    assert pts and all(p["lon"] < 0 for p in pts if p["lon"] != 0)
    assert any(p["rmax_nm"] > 0 for p in pts)
