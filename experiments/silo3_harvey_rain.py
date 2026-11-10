"""
Harvey hazard-only proxy and its cross-check (docs/SILO3_V2_PLAN.md, user decision 2026-11-10, option 2).

Proxy: storm-total rainfall at each xBD hurricane-harvey building = sum over 2017-08-25 .. 2017-09-01 of the NOAA/NWS
Stage IV daily (12Z-12Z) observation band (inches, ~4.76 km HRAP grid), sampled at the building centroid. It is a
PROXY for flood hazard and is labelled so wherever it is used.

Cross-check, only on the buildings inside a USGS mapped boundary (doi:10.5066/F7VH5N3N):
  - inundation: AUC of the rainfall proxy separating inundated from not-inundated mapped buildings;
  - depth: Spearman correlation of the proxy with the USGS depth raster value at inundated buildings.
Also reported (information, not part of the rule): AUC of the proxy for major+destroyed vs no+minor damage over all
classified buildings, and how many distinct rainfall cells the buildings fall in.

Weak-agreement rule, stated before any number is computed (thresholds PROPOSED, awaiting the user's confirmation):
agreement is WEAK if AUC_inundation < WEAK_AUC or Spearman_depth < WEAK_RHO. Weak -> Harvey's hazard-only plan is
reported as weak and Palu carries the two-phase result.

Run:  python -m experiments.silo3_harvey_rain     writes results/silo3_feasibility/harvey_rain/metrics.json
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import time
from pathlib import Path

import numpy as np


def use_rasterio_proj_data() -> str | None:
    """Point this process's PROJ (used by rasterio/GDAL) at rasterio's own bundled database. A machine-wide PROJ_LIB
    (here set by a PostgreSQL/PostGIS install) otherwise wins and is too old ('DATABASE.LAYOUT.VERSION.MINOR'). Only
    this process's environment changes; system settings are left alone."""
    spec = importlib.util.find_spec("rasterio")
    if spec is None or spec.origin is None:
        return None
    d = Path(spec.origin).parent / "proj_data"
    if not d.is_dir():
        return None
    os.environ["PROJ_DATA"] = str(d)
    import rasterio.env
    rasterio.env.set_proj_data_search_path(str(d))
    return str(d)


PROJ_DATA_USED = use_rasterio_proj_data()

from experiments.silo3_feasibility import EXT, OUT_DIR, sha256, xbd_event
from experiments.silo3_harvey_flood import REACHES, SRC as USGS_DIR, reach_layers
from src.fl.utils import require_clean_tree, write_metrics

STAGEIV_DIR = EXT / "noaa_stageiv"
DAYS = [f"201708{d}" for d in range(25, 32)] + ["20170901"]
WEAK_AUC, WEAK_RHO = 0.60, 0.30            # PROPOSED thresholds (docs/SILO3_V2_PLAN.md), confirm before running
DEPTH_RASTERS = {                          # the release's file names; the upper Brazos file is named "lower" too
    "Brazos_upper": "Depth_Brazos_upper/brazos_lower_depth.tif",
    "Brazos_lower": "Depth_Brazos_lower/brazos_lower_depth.tif",
    "San_Jacinto": "Depth_San_Jacinto/sj_depth.tif",
    "San_Bernard_upper": "Depth_SanBernard_upper/depth_sbup",
    "San_Bernard_middle": "Depth_SanBernard_middle/depth_sbmid",
    "San_Bernard_lower": "Depth_SanBernard_lower/depth_sblow",
}


def sample_raster(path: Path, lon: np.ndarray, lat: np.ndarray, band: int = 1) -> np.ndarray:
    """Raster value at each lon/lat (nearest cell); NaN for nodata or outside the raster."""
    import rasterio
    from rasterio.warp import transform
    with rasterio.open(path) as r:
        xs, ys = transform("EPSG:4326", r.crs, lon.tolist(), lat.tolist())
        x, y = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        inv = ~r.transform                                    # pixel = inverse affine of the map coordinate
        cols = np.floor(inv.a * x + inv.b * y + inv.c).astype(np.int64)
        rows = np.floor(inv.d * x + inv.e * y + inv.f).astype(np.int64)
        inside = (rows >= 0) & (rows < r.height) & (cols >= 0) & (cols < r.width)
        data = r.read(band, masked=False)
        vals = np.full(len(x), np.nan)
        vals[inside] = data[rows[inside], cols[inside]]
        bad = ~np.isfinite(vals)
        if r.nodata is not None:
            bad |= np.isclose(vals, r.nodata)
        vals[bad] = np.nan
        cell = np.where(inside, rows * r.width + cols, -1)
    return vals, cell


def storm_total(lon: np.ndarray, lat: np.ndarray, days=DAYS, root: Path = STAGEIV_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(inches summed over the days, NaN if any day is missing at that point; Stage IV cell id per point)."""
    total, cell = np.zeros(len(lon)), None
    for d in days:
        v, c = sample_raster(root / f"nws_precip_1day_{d}_conus.tif", lon, lat, band=1)
        total += v
        cell = c if cell is None else cell
    return total, cell


def auc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """P(score of a positive > score of a negative), ties count 1/2 (Mann-Whitney U / n1 n0); None if a class is empty."""
    from scipy.stats import mannwhitneyu
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def verdict(auc_inundation: float | None, rho_depth: float | None) -> str:
    if auc_inundation is None or rho_depth is None or not np.isfinite(rho_depth):
        return "undetermined (too few mapped / inundated buildings with values)"
    weak = auc_inundation < WEAK_AUC or rho_depth < WEAK_RHO
    return "WEAK" if weak else "adequate"


def main() -> None:
    import geopandas as gpd
    from scipy.stats import spearmanr
    ap = argparse.ArgumentParser(description="Harvey rainfall proxy and its USGS cross-check")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    git = require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    xb = xbd_event("hurricane-harvey")
    pts = xb["_points"]
    lon, lat = pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy()
    rain, cell = storm_total(lon, lat)

    crs = xb["_footprint"].crs
    p = pts.to_crs(crs)
    in_bnd = np.zeros(len(p), bool)
    in_inu = np.zeros(len(p), bool)
    for reach in REACHES:
        lay = reach_layers(reach)
        in_bnd |= p.within(gpd.read_file(lay["boundary"]).to_crs(crs).union_all()).to_numpy()
        in_inu |= p.within(gpd.read_file(lay["inundation"]).to_crs(crs).union_all()).to_numpy()
    depth = np.full(len(p), np.nan)
    for name, rel in DEPTH_RASTERS.items():
        v, _ = sample_raster(USGS_DIR / rel, lon, lat)
        take = np.isfinite(v) & (np.isnan(depth) | (v > np.nan_to_num(depth, nan=-np.inf)))
        depth[take] = v[take]

    ok = np.isfinite(rain)
    mapped = in_bnd & ok
    a_inu = auc(rain[mapped], in_inu[mapped])
    dmask = mapped & in_inu & np.isfinite(depth)
    rho = float(spearmanr(rain[dmask], depth[dmask]).statistic) if dmask.sum() >= 3 else None
    dmg = pts["damage"].to_numpy()
    classified = np.isin(dmg, ["no-damage", "minor-damage", "major-damage", "destroyed"]) & ok
    a_dmg = auc(rain[classified], np.isin(dmg[classified], ["major-damage", "destroyed"]))
    res = {
        "proxy": "Stage IV storm-total rainfall 2017-08-25..09-01 (inches) at the building centroid: a PROXY",
        "buildings": int(len(p)), "with_rainfall": int(ok.sum()),
        "distinct_stageiv_cells": int(len(np.unique(cell[ok]))),
        "rainfall_in": {"min": float(np.nanmin(rain)), "median": float(np.nanmedian(rain)), "max": float(np.nanmax(rain))},
        "cross_check": {"mapped_buildings": int(mapped.sum()), "mapped_inundated": int((mapped & in_inu).sum()),
                        "auc_inundation": a_inu, "inundated_with_depth": int(dmask.sum()), "spearman_depth": rho,
                        "thresholds": {"weak_auc_below": WEAK_AUC, "weak_rho_below": WEAK_RHO,
                                       "status": "proposed 2026-11-10, confirmed by the user before this run"},
                        "verdict": verdict(a_inu, rho)},
        "information_only": {"auc_major_destroyed_vs_no_minor": a_dmg, "classified_buildings": int(classified.sum())},
        "stageiv_files": {d: sha256(STAGEIV_DIR / f"nws_precip_1day_{d}_conus.tif") for d in DAYS},
        "training_git": git,
    }
    run_dir = OUT_DIR / "harvey_rain"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(run_dir / "metrics.json", res, seed=0,
                  config={"event": "hurricane-harvey", "days": DAYS, "band": "1 (Observation, inches)",
                          "depth_rasters": DEPTH_RASTERS, "weak_auc": WEAK_AUC, "weak_rho": WEAK_RHO},
                  split_sizes={"buildings": int(len(p))}, runtime_s=time.perf_counter() - t0)
    print({k: res[k] for k in ("with_rainfall", "distinct_stageiv_cells", "rainfall_in", "cross_check",
                               "information_only")})


if __name__ == "__main__":
    main()
