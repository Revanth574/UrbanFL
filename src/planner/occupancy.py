"""
Occupancy for the planner (user decision 2026-12-05): GHS-POP R2023A (JRC, CC BY 4.0; 3 arc-second residential
population, the epoch nearest each event) allocated to buildings by footprint area within each grid cell:

    occupants(b) = pop(cell(b)) x area(b) / sum of the areas of all xBD buildings of the event in that cell

using every xBD building of the event (all pairs), not only the planning region, as the denominator.
Stated limitations:
  - buildings outside the xBD imagery but inside a cell are unknown, so cells cut by the image edge give their whole
    population to the imaged buildings (over-allocation at edges);
  - xBD has no building use: every building is treated as residential;
  - GHS-POP is RESIDENTIAL night-time population: people away from home at the event time (e.g. on the Palu shore at
    about 18:02 local time on 28 Sep 2018) are not represented.
A household-size variant (kecamatan persons per household x 1 household per building) is a sensitivity run only.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

EXT = Path("C:/data/external")
GHS = {"palu-tsunami": ("E2020", ("R9_C30", "R10_C30")), "hurricane-harvey": ("E2015", ("R6_C9",))}


def ghs_paths(event: str) -> list[str]:
    epoch, tiles = GHS[event]
    out = []
    for t in tiles:
        name = f"GHS_POP_{epoch}_GLOBE_R2023A_4326_3ss_V1_0_{t}"
        out.append(f"/vsizip/{(EXT / 'ghsl_ghs_pop' / (name + '.zip')).as_posix()}/{name}.tif")
    return out


def ghs_grid(event: str, bounds_lonlat: tuple[float, float, float, float], margin_deg: float = 0.05):
    """(population array, affine transform) over bounds (+ margin), tiles merged; negative / nodata cells -> 0."""
    import experiments.silo3_harvey_rain  # noqa: F401  (rasterio uses its bundled PROJ data)
    import rasterio
    from rasterio.merge import merge
    l, b, r, t = bounds_lonlat
    srcs = [rasterio.open(p) for p in ghs_paths(event)]
    try:
        arr, transform = merge(srcs, bounds=(l - margin_deg, b - margin_deg, r + margin_deg, t + margin_deg))
    finally:
        for s in srcs:
            s.close()
    pop = arr[0].astype(np.float64)
    pop[~np.isfinite(pop) | (pop < 0)] = 0.0
    return pop, transform


def cell_index(transform, lon: np.ndarray, lat: np.ndarray, shape) -> np.ndarray:
    """Flat cell index of each point (-1 outside the grid)."""
    inv = ~transform
    col = np.floor(inv.a * lon + inv.b * lat + inv.c).astype(np.int64)
    row = np.floor(inv.d * lon + inv.e * lat + inv.f).astype(np.int64)
    ok = (row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
    return np.where(ok, row * shape[1] + col, -1)


def population_in(pop: np.ndarray, transform, polygon) -> float:
    """Sum of the cells whose centre lies inside the polygon (lon/lat)."""
    from rasterio.features import geometry_mask
    inside = geometry_mask([polygon], out_shape=pop.shape, transform=transform, invert=True, all_touched=False)
    return float(pop[inside].sum())


def event_footprints(event: str, label_dir: Path | None = None) -> dict:
    """{(pair_id, uid): (lon, lat, area_m2)} for every building of the event (areas in the event's UTM zone)."""
    import geopandas as gpd
    from shapely import wkt
    if label_dir is None:
        from src.fl.config import xbd_split_dir
        label_dir = xbd_split_dir("train") / "labels"
    keys, geoms = [], []
    for f in sorted(label_dir.glob(f"{event}_*_post_disaster.json")):
        pid = f.name.replace("_post_disaster.json", "")
        for ft in json.loads(f.read_text(encoding="utf-8"))["features"]["lng_lat"]:
            if ft["properties"].get("feature_type", "building") == "building":
                keys.append((pid, ft["properties"]["uid"]))
                geoms.append(wkt.loads(ft["wkt"]))
    g = gpd.GeoSeries(geoms, crs="EPSG:4326")
    area = g.to_crs(g.estimate_utm_crs()).area.to_numpy()
    c = g.centroid
    return {k: (x, y, a) for k, x, y, a in zip(keys, c.x.to_numpy(), c.y.to_numpy(), area)}


def allocate(pop: np.ndarray, transform, lon: np.ndarray, lat: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Occupants per building: each cell's population shared by footprint area among the buildings in it."""
    cell = cell_index(transform, lon, lat, pop.shape)
    ok = cell >= 0
    area_sum = np.bincount(cell[ok], weights=area[ok], minlength=pop.size)
    occ = np.zeros(len(lon))
    occ[ok] = pop.ravel()[cell[ok]] * area[ok] / np.where(area_sum[cell[ok]] > 0, area_sum[cell[ok]], 1.0)
    return occ


def _ll_bounds(lonlat: np.ndarray) -> tuple[float, float, float, float]:
    return float(lonlat[:, 0].min()), float(lonlat[:, 1].min()), float(lonlat[:, 0].max()), float(lonlat[:, 1].max())


def region_occupants(event: str, region_keys: list[tuple[str, str]]) -> tuple[np.ndarray, dict]:
    """GHS-POP occupants for the region's buildings, allocated with ALL the event's buildings as the denominator."""
    fp = event_footprints(event)
    keys = list(fp)
    arr = np.array([fp[k] for k in keys])
    pop, transform = ghs_grid(event, _ll_bounds(arr[:, :2]))
    occ = dict(zip(keys, allocate(pop, transform, arr[:, 0], arr[:, 1], arr[:, 2])))
    out = np.array([occ[k] for k in region_keys])
    return out, {"event_buildings": len(keys), "event_occupants": float(sum(occ.values())),
                 "region_occupants": float(out.sum()), "source": ghs_paths(event)}


def kecamatan_name(name: str) -> str:
    return re.sub(r"^\s*Kecamatan\s+", "", str(name)).strip()


# Documented data corrections to OSM admin_level-6 names, keyed by OSM relation id: (name in OSM, correct name).
# Palu (decision of 2026-12-09; docs/SILO3_V2_PLAN.md, "Kecamatan area check"): OSM has the names Palu Barat and
# Ulujadi on each other's polygons. Evidence: the BPS map (Kota Palu Dalam Angka 2019, p. iii) draws Ulujadi as the
# large area west of the bay and Palu Barat as the small one at the head of the bay; BPS Table 2.2.4 lists Ulujadi's
# kelurahan as the west-coast villages (Buluri, Donggala Kodi, Kabonena, Silae, Tipo, Watusampu); the areas match
# BPS Table 1.1.1 only when swapped (8.07 vs 8.28 km2). The OSM name is checked before relabelling, so a corrected
# OSM extract makes the loader fail instead of swapping the names back.
KECAMATAN_RELABEL = {
    "palu-tsunami": {4274696: ("Palu Barat", "Ulujadi"), 4278549: ("Ulujadi", "Palu Barat")},
}


def relabel_kecamatan(event: str, records: list[dict]) -> list[dict]:
    """records: {"id": OSM relation id, "name": OSM name (with or without "Kecamatan "), ...}. Returns copies with
    "name" = the corrected kecamatan name, "osm_name" and "corrected" (bool)."""
    fixes = KECAMATAN_RELABEL.get(event, {})
    seen, out = set(), []
    for r in records:
        osm = kecamatan_name(r["name"])
        rid = int(r["id"])
        name = osm
        if rid in fixes:
            expected, name = fixes[rid]
            if osm != expected:
                raise ValueError(f"OSM relation {rid} is now named {osm!r}, not {expected!r}: the documented "
                                 "relabel no longer applies; re-check the kecamatan area check before running")
            seen.add(rid)
        out.append({**r, "name": name, "osm_name": osm, "corrected": rid in fixes})
    if missing := set(fixes) - seen:
        raise ValueError(f"OSM relations {sorted(missing)} named in KECAMATAN_RELABEL[{event!r}] are missing")
    return out


def load_kecamatan(event: str) -> list[dict]:
    """The event's OSM admin_level-6 polygons (lon/lat) with the documented name corrections applied:
    [{"id", "name", "osm_name", "corrected", "geometry"}]."""
    import geopandas as gpd
    adm = gpd.read_file(EXT / "osm" / f"{event}_admin_boundaries.geojson")
    adm = adm[adm.geom_type.isin(["Polygon", "MultiPolygon"]) & (adm["admin_level"].astype(str) == "6")]
    return relabel_kecamatan(event, [{"id": i, "name": n, "geometry": g}
                                     for i, n, g in zip(adm["id"], adm["name"], adm.geometry)])
