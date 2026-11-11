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

Rules (confirmed by the user 2026-11-11, recorded in docs/SILO3_V2_PLAN.md before any number was computed):
  1. fewer than MIN_CELLS distinct Stage IV cells cover the mapped buildings -> "uninformative", hazard treated as
     uniform for Harvey's hazard-only plan;
  2. otherwise AUC and Spearman with 95% CIs from a cluster bootstrap over rainfall cells (seeded, simulated);
  3. bands per metric (AUC / Spearman): < 0.60 / < 0.30 "no useful signal", 0.60-0.70 / 0.30-0.50 "weak",
     >= 0.70 / >= 0.50 "usable"; a CI crossing a band edge -> "inconclusive";
  4. only "usable" lets Harvey's hazard-only plan stand; otherwise Palu carries the two-phase result.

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
MIN_CELLS = 10                             # rule 1 (user, 2026-11-11)
AUC_EDGES, RHO_EDGES = (0.60, 0.70), (0.30, 0.50)
BANDS = ("no useful signal", "weak", "usable")
N_BOOT, BOOT_SEED = 2000, 0                # cluster bootstrap over rainfall cells (simulation, seeded)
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


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman correlation; NaN if fewer than 3 points or either side is constant."""
    from scipy.stats import spearmanr
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def band_index(value: float, edges: tuple[float, float]) -> int:
    return 0 if value < edges[0] else (1 if value < edges[1] else 2)


def metric_band(lo: float | None, hi: float | None, edges: tuple[float, float]) -> str:
    """Band of a metric from its 95% CI; 'inconclusive' if the CI crosses a band edge (or could not be computed)."""
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive"
    a, b = band_index(lo, edges), band_index(hi, edges)
    return BANDS[a] if a == b else "inconclusive"


def overall_band(b_auc: str, b_rho: str) -> str:
    bands = (b_auc, b_rho)
    for b in ("inconclusive", "no useful signal", "weak"):
        if b in bands:
            return b
    return "usable"


def cluster_bootstrap(cells: np.ndarray, stat, n: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Resample CELLS with replacement (all buildings of a drawn cell come along, with multiplicity) and evaluate
    stat(indices) -> tuple of floats per replicate. Returns per-statistic 2.5 / 97.5 percentiles over the replicates
    where it is finite, and how many replicates that was."""
    uniq = np.unique(cells)
    members = [np.flatnonzero(cells == c) for c in uniq]
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n):
        draw = rng.integers(0, len(uniq), len(uniq))
        reps.append(stat(np.concatenate([members[k] for k in draw])))
    reps = np.array(reps, dtype=np.float64)
    out = []
    for j in range(reps.shape[1]):
        v = reps[:, j][np.isfinite(reps[:, j])]
        out.append({"ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None],
                    "valid_replicates": int(len(v))})
    return {"n_cells": int(len(uniq)), "replicates": n, "seed": seed, "stats": out}


def cross_check(rain: np.ndarray, cell: np.ndarray, inundated: np.ndarray, depth: np.ndarray) -> dict:
    """Rules 1-4 on the mapped buildings (arrays restricted to mapped buildings with a rainfall value)."""
    n_cells = int(len(np.unique(cell)))
    out = {"mapped_buildings": int(len(rain)), "mapped_inundated": int(inundated.sum()),
           "distinct_stageiv_cells_mapped": n_cells, "min_cells": MIN_CELLS}
    if n_cells < MIN_CELLS:
        return {**out, "verdict": "uninformative",
                "consequence": "rainfall cannot resolve within-footprint variation: Harvey's hazard-only plan treats "
                               "the hazard as uniform; Palu carries the two-phase result"}
    has_depth = inundated & np.isfinite(depth)

    def stat(idx):
        a = auc(rain[idx], inundated[idx])
        d = idx[has_depth[idx]]
        return (np.nan if a is None else a, spearman(rain[d], depth[d]))

    a_hat = auc(rain, inundated)
    r_hat = spearman(rain[has_depth], depth[has_depth])
    boot = cluster_bootstrap(cell, stat)
    (alo, ahi), (rlo, rhi) = boot["stats"][0]["ci95"], boot["stats"][1]["ci95"]
    b_auc, b_rho = metric_band(alo, ahi, AUC_EDGES), metric_band(rlo, rhi, RHO_EDGES)
    verdict = overall_band(b_auc, b_rho)
    return {**out, "inundated_with_depth": int(has_depth.sum()),
            "auc_inundation": {"estimate": a_hat, "ci95": [alo, ahi], "band": b_auc},
            "spearman_depth": {"estimate": None if not np.isfinite(r_hat) else r_hat, "ci95": [rlo, rhi], "band": b_rho},
            "bootstrap": {k: boot[k] for k in ("n_cells", "replicates", "seed")} | {
                "valid_replicates": [s["valid_replicates"] for s in boot["stats"]],
                "note": "cluster bootstrap over Stage IV cells: simulation randomness, seeded"},
            "verdict": verdict,
            "consequence": "Harvey's hazard-only plan stands" if verdict == "usable"
            else "Harvey's hazard-only plan does not stand; Palu carries the two-phase result"}


def main() -> None:
    import geopandas as gpd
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
    cc = cross_check(rain[mapped], cell[mapped], in_inu[mapped], depth[mapped])
    dmg = pts["damage"].to_numpy()
    classified = np.isin(dmg, ["no-damage", "minor-damage", "major-damage", "destroyed"]) & ok
    a_dmg = auc(rain[classified], np.isin(dmg[classified], ["major-damage", "destroyed"]))
    res = {
        "proxy": "Stage IV storm-total rainfall 2017-08-25..09-01 (inches) at the building centroid: a PROXY",
        "buildings": int(len(p)), "with_rainfall": int(ok.sum()),
        "distinct_stageiv_cells": int(len(np.unique(cell[ok]))),
        "rainfall_in": {"min": float(np.nanmin(rain)), "median": float(np.nanmedian(rain)), "max": float(np.nanmax(rain))},
        "mapped_without_rainfall": int((in_bnd & ~ok).sum()),
        "cross_check": cc,
        "rules": {"min_cells": MIN_CELLS, "auc_edges": AUC_EDGES, "spearman_edges": RHO_EDGES, "bands": BANDS,
                  "source": "docs/SILO3_V2_PLAN.md, confirmed by the user 2026-11-11 before this run"},
        "information_only": {"auc_major_destroyed_vs_no_minor": a_dmg, "classified_buildings": int(classified.sum())},
        "stageiv_files": {d: sha256(STAGEIV_DIR / f"nws_precip_1day_{d}_conus.tif") for d in DAYS},
        "training_git": git,
    }
    run_dir = OUT_DIR / "harvey_rain"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(run_dir / "metrics.json", res, seed=0,
                  config={"event": "hurricane-harvey", "days": DAYS, "band": "1 (Observation, inches)",
                          "depth_rasters": DEPTH_RASTERS, "min_cells": MIN_CELLS, "auc_edges": AUC_EDGES,
                          "spearman_edges": RHO_EDGES, "bootstrap_replicates": N_BOOT, "bootstrap_seed": BOOT_SEED},
                  split_sizes={"buildings": int(len(p))}, runtime_s=time.perf_counter() - t0)
    print({k: res[k] for k in ("with_rainfall", "distinct_stageiv_cells", "rainfall_in", "cross_check",
                               "information_only")})


if __name__ == "__main__":
    main()
