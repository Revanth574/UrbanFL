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


def test_auc_and_verdict():
    s = np.array([1.0, 2.0, 3.0, 4.0])
    assert hr.auc(s, np.array([False, False, True, True])) == 1.0
    assert hr.auc(s, np.array([True, True, False, False])) == 0.0
    assert hr.auc(np.ones(4), np.array([True, False, True, False])) == pytest.approx(0.5)
    assert hr.auc(s, np.zeros(4, bool)) is None
    assert hr.verdict(0.8, 0.5) == "adequate"
    assert hr.verdict(0.55, 0.5) == "WEAK" and hr.verdict(0.8, 0.1) == "WEAK"
    assert hr.verdict(None, 0.5).startswith("undetermined")
