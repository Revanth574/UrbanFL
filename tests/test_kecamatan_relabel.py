"""Documented OSM kecamatan name correction for Palu (decision of 2026-12-09): Palu Barat <-> Ulujadi."""

from pathlib import Path

import pytest

from src.planner import occupancy as O

BARAT, ULUJADI = 4274696, 4278549          # OSM relation ids


def test_palu_barat_and_ulujadi_are_swapped_and_others_untouched():
    recs = [{"id": BARAT, "name": "Kecamatan Palu Barat"}, {"id": ULUJADI, "name": "Kecamatan Ulujadi"},
            {"id": 4278548, "name": "Kecamatan Tatanga"}]
    out = {r["id"]: r for r in O.relabel_kecamatan("palu-tsunami", recs)}
    assert out[BARAT]["name"] == "Ulujadi" and out[BARAT]["osm_name"] == "Palu Barat" and out[BARAT]["corrected"]
    assert out[ULUJADI]["name"] == "Palu Barat" and out[ULUJADI]["corrected"]
    assert out[4278548]["name"] == "Tatanga" and not out[4278548]["corrected"]


def test_a_corrected_osm_extract_fails_instead_of_swapping_back():
    recs = [{"id": BARAT, "name": "Kecamatan Ulujadi"}, {"id": ULUJADI, "name": "Kecamatan Palu Barat"}]
    with pytest.raises(ValueError, match="no longer applies"):
        O.relabel_kecamatan("palu-tsunami", recs)


def test_missing_relation_fails_and_other_events_pass_through():
    with pytest.raises(ValueError, match="missing"):
        O.relabel_kecamatan("palu-tsunami", [{"id": BARAT, "name": "Palu Barat"}])
    assert O.relabel_kecamatan("hurricane-harvey", [{"id": 1, "name": "X"}])[0]["name"] == "X"


@pytest.mark.skipif(not (O.EXT / "osm" / "palu-tsunami_admin_boundaries.geojson").exists(), reason="no OSM extract")
def test_loaded_areas_match_bps_after_the_correction():
    """BPS Table 1.1.1: Palu Barat 8.28 km2, Ulujadi 40.25 km2."""
    import geopandas as gpd
    k = {r["name"]: r["geometry"] for r in O.load_kecamatan("palu-tsunami")}
    area = lambda g: gpd.GeoSeries([g], crs="EPSG:4326").to_crs(32750).area.iloc[0] / 1e6  # noqa: E731
    assert abs(area(k["Palu Barat"]) - 8.28) < 0.5
    assert area(k["Ulujadi"]) > 30
