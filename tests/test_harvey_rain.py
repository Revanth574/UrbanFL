"""Harvey rainfall proxy: raster sampling and summation, AUC, and the weak-agreement verdict, on synthetic inputs."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from experiments import silo3_harvey_rain as hr


def _tif(path, values, nodata=-9999.0):
    with rasterio.open(path, "w", driver="GTiff", height=2, width=2, count=1, dtype="float32", crs="EPSG:4326",
                       transform=from_origin(0.0, 2.0, 1.0, 1.0), nodata=nodata) as r:
        r.write(np.asarray(values, dtype="float32"), 1)


def test_storm_total_sums_days_and_marks_missing(tmp_path):
    _tif(tmp_path / "nws_precip_1day_d1_conus.tif", [[1, 2], [3, -9999]])
    _tif(tmp_path / "nws_precip_1day_d2_conus.tif", [[10, 20], [30, 40]])
    lon, lat = np.array([0.5, 1.5, 0.5, 1.5, 5.0]), np.array([1.5, 1.5, 0.5, 0.5, 5.0])
    total, cell = hr.storm_total(lon, lat, days=["d1", "d2"], root=tmp_path)
    np.testing.assert_allclose(total[:3], [11, 22, 33])
    assert np.isnan(total[3]) and np.isnan(total[4])          # nodata on one day; outside the raster
    assert list(cell[:4]) == [0, 1, 2, 3] and cell[4] == -1


def test_auc():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    assert hr.auc(s, np.array([False, False, True, True])) == 1.0
    assert hr.auc(s, np.array([True, True, False, False])) == 0.0
    assert hr.auc(np.ones(4), np.array([True, False, True, False])) == pytest.approx(0.5)
    assert hr.auc(s, np.zeros(4, bool)) is None


def test_rules_are_the_confirmed_ones():
    assert hr.MIN_CELLS == 10 and hr.AUC_EDGES == (0.60, 0.70) and hr.RHO_EDGES == (0.30, 0.50)


def test_bands_and_band_edge_cis():
    E = hr.AUC_EDGES
    assert hr.metric_band(0.50, 0.58, E) == "no useful signal"
    assert hr.metric_band(0.61, 0.69, E) == "weak"
    assert hr.metric_band(0.70, 0.95, E) == "usable"                  # 0.70 itself is usable
    assert hr.metric_band(0.65, 0.75, E) == "inconclusive"            # crosses 0.70
    assert hr.metric_band(0.55, 0.62, E) == "inconclusive"            # crosses 0.60
    assert hr.metric_band(None, 0.9, E) == "inconclusive"
    R = hr.RHO_EDGES
    assert hr.metric_band(0.10, 0.29, R) == "no useful signal" and hr.metric_band(0.31, 0.49, R) == "weak"
    assert hr.metric_band(0.50, 0.80, R) == "usable" and hr.metric_band(0.45, 0.55, R) == "inconclusive"
    assert hr.overall_band("usable", "usable") == "usable"
    assert hr.overall_band("usable", "weak") == "weak"
    assert hr.overall_band("weak", "no useful signal") == "no useful signal"
    assert hr.overall_band("no useful signal", "inconclusive") == "inconclusive"


def test_too_few_cells_is_uninformative():
    rain = np.array([10.0, 10.0, 12.0, 12.0])
    cc = hr.cross_check(rain, np.array([1, 1, 2, 2]), np.array([True, False, True, False]),
                        np.array([1.0, np.nan, 2.0, np.nan]))
    assert cc["distinct_stageiv_cells_mapped"] == 2 and cc["verdict"] == "uninformative"
    assert "uniform" in cc["consequence"] and "auc_inundation" not in cc


def test_cluster_bootstrap_resamples_cells_not_buildings_and_is_seeded():
    cells = np.array([0, 0, 0, 1, 2, 2])
    seen = []
    def stat(idx):
        seen.append(idx)
        return (float(len(idx)),)
    b1 = hr.cluster_bootstrap(cells, stat, n=50, seed=3)
    for idx in seen:                                 # every replicate is a union of whole cells
        ids, counts = np.unique(cells[idx], return_counts=True)
        sizes = {0: 3, 1: 1, 2: 2}
        assert all(c % sizes[i] == 0 for i, c in zip(ids, counts))
    b2 = hr.cluster_bootstrap(cells, lambda idx: (float(len(idx)),), n=50, seed=3)
    assert b1["stats"] == b2["stats"] and b1["n_cells"] == 3


def test_cross_check_bands_a_clear_signal_as_usable():
    rng = np.random.default_rng(0)
    cells = np.repeat(np.arange(30), 20)
    rain = cells.astype(float)                       # constant within a cell, like Stage IV
    inundated = rain + rng.normal(0, 2, len(rain)) > 15
    depth = np.where(inundated, rain / 10 + rng.normal(0, 0.1, len(rain)), np.nan)
    cc = hr.cross_check(rain, cells, inundated, depth)
    assert cc["distinct_stageiv_cells_mapped"] == 30
    assert cc["auc_inundation"]["band"] == "usable" and cc["spearman_depth"]["band"] == "usable"
    assert cc["verdict"] == "usable" and cc["consequence"] == "Harvey's hazard-only plan stands"
