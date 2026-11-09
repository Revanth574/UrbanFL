"""Harvey flood coverage: layer naming and the 'unknown outside the mapped boundary' rule on synthetic shapes."""

import geopandas as gpd
import pytest
from shapely.geometry import Point, box

from experiments import silo3_harvey_flood as hf


def test_layer_kind_matches_the_release_file_names():
    assert hf.layer_kind("brazos_lower_bndy") == "boundary" and hf.layer_kind("bnd_sandbernard_lower") == "boundary"
    assert hf.layer_kind("brazos_lower_final") == "inundation" and hf.layer_kind("polygon_polygon_middle") == "inundation"
    assert hf.layer_kind("sj_hwm") == "hwm" and hf.layer_kind("hwm_sanbernard_upper") == "hwm"
    assert hf.layer_kind("readme") is None


def test_coverage_counts_and_unknown_status(tmp_path):
    crs = "EPSG:32615"
    gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10)], crs=crs).to_file(tmp_path / "b.shp")
    gpd.GeoDataFrame(geometry=[box(0, 0, 5, 10)], crs=crs).to_file(tmp_path / "i.shp")
    gpd.GeoDataFrame(geometry=[Point(1, 1), Point(50, 50)], crs=crs).to_file(tmp_path / "h.shp")
    pts = gpd.GeoDataFrame({"damage": ["destroyed", "no-damage", "no-damage"]},
                           geometry=[Point(2, 2), Point(8, 8), Point(30, 30)], crs=crs)
    fp = gpd.GeoSeries([box(0, 0, 40, 40)], crs=crs)
    cov = hf.coverage(pts, {"r": {"boundary": tmp_path / "b.shp", "inundation": tmp_path / "i.shp",
                                  "hwm": tmp_path / "h.shp"}}, fp)
    assert cov["in_any_mapped_boundary"] == 2 and cov["in_any_inundation"] == 1 and cov["unknown_flood_status"] == 1
    assert cov["by_damage_class"]["destroyed"]["share_inundated_of_mapped"] == 1.0
    assert cov["by_damage_class"]["no-damage"]["share_inundated_of_mapped"] == 0.0
    assert cov["by_damage_class"]["no-damage"]["share_in_mapped_boundary"] == pytest.approx(0.5)
    assert cov["per_reach"]["r"]["hwm_in_xbd_footprint"] == 1
