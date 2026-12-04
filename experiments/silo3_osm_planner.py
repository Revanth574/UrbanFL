"""
OSM refetch for the planner (user approval 2026-12-05): the drivable network over the convex hull of the event's xBD
buildings and its hospitals, buffered by BUFFER_M, plus the coastline and the administrative boundaries
(admin_level 5 = kota/kabupaten, 6 = kecamatan) used to cross-check occupancy. Files go to C:/data/external/osm/ and
are listed with SHA-256 in results/silo3_plan/osm/fetched_files.json (merged into the manifest by
tools/fetch_external.ps1). OSM is TODAY's map, not the 2018 network: stated wherever it is used.

    python -m experiments.silo3_osm_planner --event palu-tsunami
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.silo3_feasibility import EXT, OVERPASS_ENDPOINTS, sha256
from src.fl.utils import RESULTS_DIR, require_clean_tree, write_metrics

BUFFER_M = 2000
LICENCE = "ODbL 1.0 (OpenStreetMap contributors)"
OUT = RESULTS_DIR / "silo3_plan" / "osm"


def event_points(event: str) -> np.ndarray:
    """lon/lat of every xBD building of the event (all pairs: the hull must cover any test split)."""
    import re
    from src.fl.config import xbd_split_dir
    pts = []
    for f in sorted((xbd_split_dir("train") / "labels").glob(f"{event}_*_post_disaster.json")):
        for ft in json.loads(f.read_text(encoding="utf-8"))["features"]["lng_lat"]:
            n = list(map(float, re.findall(r"-?\d+\.\d+", ft["wkt"])))
            pts.append((float(np.mean(n[0::2])), float(np.mean(n[1::2]))))
    return np.array(pts)


def _with_mirrors(fn):
    import osmnx as ox
    errors = []
    for endpoint in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = endpoint
        try:
            return fn(), endpoint
        except Exception as e:  # noqa: BLE001
            errors.append(f"{endpoint}: {type(e).__name__}: {e}")
    raise RuntimeError("; ".join(errors))


def main() -> None:
    import geopandas as gpd
    import osmnx as ox
    from shapely.geometry import MultiPoint
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--allow-dirty", action="store_true")
    a = ap.parse_args()
    git = require_clean_tree(a.allow_dirty)
    t0 = time.perf_counter()
    ox.settings.use_cache, ox.settings.cache_folder, ox.settings.log_console = True, str(EXT / "osm" / "cache"), False
    pts = event_points(a.event)
    hosp = gpd.read_file(EXT / "osm" / f"{a.event}_facilities_25km.geojson")
    hosp_ll = np.column_stack([hosp.geometry.centroid.x, hosp.geometry.centroid.y])
    allp = gpd.GeoSeries(gpd.points_from_xy(*np.vstack([pts, hosp_ll]).T), crs="EPSG:4326")
    utm = allp.estimate_utm_crs()
    hull = MultiPoint(list(allp.to_crs(utm))).convex_hull.buffer(BUFFER_M)
    poly = gpd.GeoSeries([hull], crs=utm).to_crs("EPSG:4326").iloc[0]
    fetched, out = [], {}

    def record(path: Path, what: str, endpoint: str) -> None:
        fetched.append({"source": "osm", "file": path.name, "url": f"Overpass API ({endpoint}) via osmnx: {what}",
                        "licence": LICENCE, "status": "downloaded", "bytes": path.stat().st_size,
                        "sha256": sha256(path), "accessed": time.strftime("%Y-%m-%d"),
                        "appended_by": "experiments/silo3_osm_planner.py"})

    G, ep = _with_mirrors(lambda: ox.graph_from_polygon(poly, network_type="drive", retain_all=True))
    gpath = EXT / "osm" / f"{a.event}_drive_planner.graphml"
    ox.save_graphml(G, gpath)
    record(gpath, f"graph_from_polygon(hull of buildings + hospitals, +{BUFFER_M} m, network_type='drive')", ep)
    out["graph"] = {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(), "file": gpath.name}
    for tag, tags in (("coastline", {"natural": "coastline"}),
                      ("admin_boundaries", {"boundary": "administrative", "admin_level": ["5", "6"]})):
        try:
            f, ep = _with_mirrors(lambda: ox.features_from_polygon(poly, tags))
            keep = [c for c in ("name", "natural", "boundary", "admin_level") if c in f]
            path = EXT / "osm" / f"{a.event}_{tag}.geojson"
            f[["geometry"] + keep].to_file(path, driver="GeoJSON")
            record(path, f"features_from_polygon({tags})", ep)
            out[tag] = {"features": int(len(f)), "file": path.name}
        except Exception as e:  # noqa: BLE001  (recorded, not hidden)
            out[tag] = {"status": f"FAILED: {type(e).__name__}: {e}"}
    OUT.mkdir(parents=True, exist_ok=True)
    existing = json.loads((OUT / "fetched_files.json").read_text(encoding="utf-8")) if (OUT / "fetched_files.json").exists() else []
    keyed = {f["file"]: f for f in existing}
    keyed.update({f["file"]: f for f in fetched})
    (OUT / "fetched_files.json").write_text(json.dumps(list(keyed.values()), indent=1), encoding="utf-8")
    write_metrics(OUT / f"{a.event}_metrics.json", {**out, "note": "OSM is today's map, not the 2018 network",
                                                    "training_git": git},
                  seed=0, config={"event": a.event, "buffer_m": BUFFER_M, "utm": str(utm)},
                  split_sizes={"xbd_buildings": int(len(pts)), "osm_facility_features": int(len(hosp))},
                  runtime_s=time.perf_counter() - t0)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
