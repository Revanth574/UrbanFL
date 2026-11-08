"""
Silo 3 v2 feasibility (roadmap phase B, docs/SILO3_V2_PLAN.md). Measurement only, no planner.

For palu-tsunami and the hurricane candidates (harvey, florence, michael):
  xBD        footprint of the event's image pairs (union of per-pair building hulls, buffered), building counts, test
             size and damage mix per split seed
  OSM        drivable road graph over the footprint (osmnx), road km, share of buildings within 100 / 250 m of a drivable
             edge; hospitals / ambulance / fire stations within 25 km
  HIFLD      hospitals within 25 / 50 km and field completeness (US events; needs the manual download)
  hazard     palu: both ShakeMap grids (spacing, extent, MMI at buildings, mean MMI per damage class) and NCEI runups
             near the footprint; hurricanes: HURDAT2 track (closest approach, Vmax, radii, RMW field), EBTRK Rmax, USGS
             STN high-water marks near the footprint
  HumAID     tweets per event and label distribution, with the draft label mapping to Silo 1 (needs the manual download)
Every file fetched from the web is stored under C:/data/external/<source>/ and listed with its SHA-256 in
results/silo3_feasibility/<run>/fetched_files.json (tools/fetch_external.ps1 merges it into docs/EXTERNAL_DATA.md).

Run:  python -m experiments.silo3_feasibility            (after the GPU jobs; needs network)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math

import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np

from src.fl.config import xbd_split_dir
from src.fl.partition_xbd import load_xbd_partition
from src.fl.utils import RESULTS_DIR, require_clean_tree, write_metrics

EXT = Path("C:/data/external")
OUT_DIR = RESULTS_DIR / "silo3_feasibility"
EVENTS = ("palu-tsunami", "hurricane-harvey", "hurricane-florence", "hurricane-michael")
STORMS = {"hurricane-harvey": ("AL092017", "HARVEY"), "hurricane-florence": ("AL062018", "FLORENCE"),
          "hurricane-michael": ("AL142018", "MICHAEL")}
STN_NAMES = {"hurricane-harvey": "Harvey", "hurricane-florence": "Florence", "hurricane-michael": "Michael"}
HUMAID_DIR = EXT / "humaid" / "hf_QCRI_HumAID-events"     # QCRI/HumAID-events @ 2e7ea23 (see the manifest)
HUMAID_EVENT_OF = {"palu-tsunami": None, "hurricane-harvey": "hurricane_harvey_2017",
                   "hurricane-florence": "hurricane_florence_2018", "hurricane-michael": None}   # None: not in HumAID
HUMAID_TO_SILO1 = {   # draft mapping (docs/SILO3_V2_PLAN.md 3.5); None = excluded from scoring
    "caution_and_advice": "caution_and_advice",
    "displaced_people_and_evacuations": "displaced_people_and_evacuations",
    "infrastructure_and_utility_damage": "infrastructure_and_utilities_damage",
    "injured_or_dead_people": "injured_or_dead_people",
    "missing_or_found_people": "missing_trapped_or_found_people",
    "not_humanitarian": "not_related_or_irrelevant",
    "other_relevant_information": "other_useful_information",
    "sympathy_and_support": "sympathy_and_emotional_support",
    "rescue_volunteering_or_donation_effort": "donation_needs_or_offers_or_volunteering_services",
    "requests_or_urgent_needs": None,
    "dont_know_cant_judge": None,
}
DAMAGE = ("no-damage", "minor-damage", "major-damage", "destroyed", "un-classified")
FOOTPRINT_BUFFER_M, FACILITY_BUFFER_M, MAX_GRAPH_AREA_KM2 = 300, 25_000, 4_000
OVERPASS_ENDPOINTS = ("https://overpass-api.de/api", "https://overpass.kumi.systems/api",
                      "https://maps.mail.ru/osm/tools/overpass/api")
FETCHED: list[dict] = []


# â”€â”€ helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def record(source: str, path: Path, url: str, licence: str) -> None:
    FETCHED.append({"source": source, "file": str(path.relative_to(EXT / source)).replace("\\", "/"), "url": url,
                    "licence": licence, "status": "downloaded", "bytes": path.stat().st_size, "sha256": sha256(path),
                    "accessed": time.strftime("%Y-%m-%d"), "appended_by": "experiments/silo3_feasibility.py"})


def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    s = requests.Session()
    s.mount("https://", HTTPAdapter(max_retries=Retry(total=6, backoff_factor=3, status_forcelist=(429, 500, 502,
                                                                                                    503, 504))))
    return s


def fetch_json(url: str, source: str, name: str, licence: str, params: dict | None = None):
    path = EXT / source / name
    path.parent.mkdir(parents=True, exist_ok=True)
    r = session().get(url, params=params, timeout=120, headers={"Accept": "application/json"})
    r.raise_for_status()
    if "json" not in r.headers.get("content-type", "").lower():   # e.g. a retired API redirecting to a web app
        raise ValueError(f"non-JSON response ({r.headers.get('content-type')}) from {r.url}: endpoint moved or retired")
    path.write_bytes(r.content)
    record(source, path, r.url, licence)
    return r.json()


def haversine_km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2 +
         math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


# â”€â”€ xBD â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def label_buildings(path: Path) -> list[tuple[str, object]]:
    """(subtype or 'building', shapely polygon in lon/lat) for every building of a label file."""
    from shapely import wkt
    d = json.loads(path.read_text(encoding="utf-8"))
    return [(f["properties"].get("subtype", "building"), wkt.loads(f["wkt"])) for f in d["features"]["lng_lat"]
            if f["properties"].get("feature_type") == "building"]


def xbd_event(event: str) -> dict:
    """Footprint (projected union of buffered per-pair hulls), building centroids with damage, test mix per seed."""
    import geopandas as gpd
    from shapely.geometry import MultiPoint
    labels = xbd_split_dir("train") / "labels"
    parts = {s: load_xbd_partition(s) for s in (0, 1, 2)}
    c = parts[0]["clients"][event]
    pairs = sorted({p for split in ("train", "val", "test") for p in c[split]})
    hulls, pts, dmg, no_buildings = [], [], [], 0
    for pid in pairs:
        b = label_buildings(labels / f"{pid}_post_disaster.json")
        if not b:
            no_buildings += 1
            continue
        hulls.append(MultiPoint([p.centroid for _, p in b]).convex_hull)
        pts += [p.centroid for _, p in b]
        dmg += [s for s, _ in b]
    g = gpd.GeoSeries(hulls, crs="EPSG:4326")
    utm = g.estimate_utm_crs()
    fp = g.to_crs(utm).buffer(FOOTPRINT_BUFFER_M).union_all()
    mix = {}
    for s, part in parts.items():
        cnt = Counter()
        for pid in part["clients"][event]["test"]:
            cnt.update(st for st, _ in label_buildings(labels / f"{pid}_post_disaster.json"))
        mix[f"seed{s}"] = {"test_pairs": len(part["clients"][event]["test"]), "buildings": dict(cnt)}
    return {"pairs": len(pairs), "pairs_without_buildings": no_buildings, "buildings": len(pts),
            "damage_counts_all_pairs": dict(Counter(dmg)), "test_mix_by_seed": mix,
            "footprint_area_km2": fp.area / 1e6, "utm_crs": str(utm),
            "_footprint": gpd.GeoSeries([fp], crs=utm), "_points": gpd.GeoDataFrame({"damage": dmg}, geometry=pts,
                                                                                     crs="EPSG:4326")}


# â”€â”€ OSM â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def osm_event(event: str, xb: dict) -> dict:
    import osmnx as ox
    ox.settings.use_cache, ox.settings.cache_folder = True, str(EXT / "osm" / "cache")
    ox.settings.log_console = False
    fp = xb["_footprint"]
    if xb["footprint_area_km2"] > MAX_GRAPH_AREA_KM2:
        return {"status": f"skipped: footprint {xb['footprint_area_km2']:.0f} km2 > {MAX_GRAPH_AREA_KM2} km2 guard"}
    poly = fp.buffer(1000).to_crs("EPSG:4326").iloc[0]
    G = ox.graph_from_polygon(poly, network_type="drive", retain_all=True)
    gpath = EXT / "osm" / f"{event}_drive.graphml"
    gpath.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, gpath)
    record("osm", gpath, "Overpass API via osmnx graph_from_polygon(network_type='drive')", "ODbL 1.0 (OpenStreetMap)")
    Gp = ox.project_graph(G, to_crs=xb["utm_crs"])
    edges = ox.graph_to_gdfs(Gp, nodes=False)
    pts = xb["_points"].to_crs(xb["utm_crs"])
    _, dist = ox.distance.nearest_edges(Gp, pts.geometry.x.to_numpy(), pts.geometry.y.to_numpy(), return_dist=True)
    dist = np.asarray(dist)
    area = xb["footprint_area_km2"]
    fac_poly = fp.buffer(FACILITY_BUFFER_M).to_crs("EPSG:4326").iloc[0]
    tags = {"amenity": ["hospital", "fire_station"], "healthcare": "hospital", "emergency": "ambulance_station"}
    try:
        feats, served_by, errors = None, None, []
        for endpoint in OVERPASS_ENDPOINTS:            # public mirrors: the main server is often at capacity
            ox.settings.overpass_url = endpoint
            try:
                feats, served_by = ox.features_from_polygon(fac_poly, tags), endpoint
                break
            except Exception as e:  # noqa: BLE001
                errors.append(f"{endpoint}: {type(e).__name__}")
        ox.settings.overpass_url = OVERPASS_ENDPOINTS[0]
        if feats is None:
            raise RuntimeError("; ".join(errors))
        fpath = EXT / "osm" / f"{event}_facilities_25km.geojson"
        feats[["geometry"] + [c for c in ("name", "amenity", "healthcare", "emergency", "beds") if c in feats]].to_file(
            fpath, driver="GeoJSON")
        record("osm", fpath, "Overpass API via osmnx features_from_polygon", "ODbL 1.0 (OpenStreetMap)")
        col = lambda k: feats[k] if k in feats else None   # noqa: E731
        hosp = ((col("amenity") == "hospital") if col("amenity") is not None else False) | \
               ((col("healthcare") == "hospital") if col("healthcare") is not None else False)
        facilities = {"overpass_endpoint": served_by, "hospitals": int(np.sum(hosp)),
                      "hospitals_with_beds_tag": int(np.sum(hosp & feats["beds"].notna())) if "beds" in feats else 0,
                      "fire_stations": int(np.sum(col("amenity") == "fire_station")) if col("amenity") is not None else 0,
                      "ambulance_stations": int(np.sum(col("emergency") == "ambulance_station"))
                      if col("emergency") is not None else 0}
    except Exception as e:  # noqa: BLE001  (osmnx raises when nothing matches)
        facilities = {"status": f"none found or query failed: {type(e).__name__}: {e}"}
    return {"nodes": G.number_of_nodes(), "edges": G.number_of_edges(),
            "drivable_km": float(edges["length"].sum() / 1000), "road_km_per_km2": float(edges["length"].sum() / 1000 / area),
            "buildings_per_km2": xb["buildings"] / area,
            "share_buildings_within_100m": float((dist <= 100).mean()), "share_buildings_within_250m": float((dist <= 250).mean()),
            "median_building_to_road_m": float(np.median(dist)), "facilities_within_25km": facilities,
            "osm_snapshot": "current OSM at fetch time (not the 2017/2018 network): stated limitation"}


# â”€â”€ HIFLD â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def hifld_event(xb: dict) -> dict:
    import geopandas as gpd
    files = sorted((EXT / "hifld").glob("*geojson*.zip")) + sorted((EXT / "hifld").rglob("*.geojson"))
    if not files:
        return {"status": "missing: manual download of hospitals-3-geojson.zip pending"}
    f = files[0]
    h = gpd.read_file(f"zip://{f}" if f.suffix == ".zip" else f).to_crs(xb["utm_crs"])
    fp = xb["_footprint"].iloc[0]
    out = {"file": f.name, "snapshot": "2024-06-30 (after the event: facilities may differ from 2017/2018)"}
    for km in (25, 50):
        sel = h[h.geometry.within(fp.buffer(km * 1000))]
        beds = sel["BEDS"] if "BEDS" in sel else None
        out[f"within_{km}km"] = {
            "hospitals": int(len(sel)),
            "open": int((sel["STATUS"] == "OPEN").sum()) if "STATUS" in sel else None,
            "beds_filled": int((beds > 0).sum()) if beds is not None else None,
            "beds_total_where_filled": float(beds[beds > 0].sum()) if beds is not None else None,
            "trauma_filled": int((~sel["TRAUMA"].isin(["NOT AVAILABLE", "", None])).sum()) if "TRAUMA" in sel else None,
            "helipad_filled": int(sel["HELIPAD"].isin(["Y", "N"]).sum()) if "HELIPAD" in sel else None,
            "types": dict(Counter(sel["TYPE"])) if "TYPE" in sel else None}
    return out


# â”€â”€ hazard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def shakemap(grid_path: Path, xb: dict) -> dict:
    ns = {"s": "http://earthquake.usgs.gov/eqcenter/shakemap"}
    root = ET.parse(grid_path).getroot()
    spec = root.find("s:grid_specification", ns).attrib
    fields = [f.attrib["name"] for f in root.findall("s:grid_field", ns)]
    data = np.array(root.find("s:grid_data", ns).text.split(), dtype=float).reshape(-1, len(fields))
    nlon, nlat = int(spec["nlon"]), int(spec["nlat"])
    lon0, lat1 = float(spec["lon_min"]), float(spec["lat_max"])
    dlon, dlat = float(spec["nominal_lon_spacing"]), float(spec["nominal_lat_spacing"])
    mmi = data[:, fields.index("MMI")].reshape(nlat, nlon)           # rows from lat_max downwards
    pts = xb["_points"]
    i = np.clip(np.rint((lat1 - pts.geometry.y.to_numpy()) / dlat).astype(int), 0, nlat - 1)
    j = np.clip(np.rint((pts.geometry.x.to_numpy() - lon0) / dlon).astype(int), 0, nlon - 1)
    inside = ((pts.geometry.x >= lon0) & (pts.geometry.x <= float(spec["lon_max"])) &
              (pts.geometry.y >= float(spec["lat_min"])) & (pts.geometry.y <= lat1)).to_numpy()
    at = mmi[i, j]
    return {"fields": fields, "spacing_deg": [dlon, dlat], "extent": [lon0, float(spec["lat_min"]),
                                                                      float(spec["lon_max"]), lat1],
            "grid": [nlon, nlat], "share_buildings_inside_grid": float(inside.mean()),
            "mmi_at_buildings": {"min": float(at.min()), "median": float(np.median(at)), "max": float(at.max())},
            "mean_mmi_by_damage": {d: float(at[(pts["damage"] == d).to_numpy()].mean())
                                   for d in DAMAGE if (pts["damage"] == d).any()}}


def runups(xb: dict) -> dict:
    url = "https://www.ngdc.noaa.gov/hazel/hazard-service/api/v1/tsunamis/runups"
    recs, page = [], 1
    while True:
        d = fetch_json(url, "noaa_ncei_runups", f"event5689_page{page}.json", "NOAA NCEI, public domain (U.S. Government work)",
                       {"tsunamiEventId": 5689, "page": page})
        recs += d.get("items", [])
        if page >= d.get("totalPages", 1):
            break
        page += 1
    import geopandas as gpd
    ok = [r for r in recs if r.get("latitude") is not None and r.get("longitude") is not None]
    g = gpd.GeoDataFrame(ok, geometry=gpd.points_from_xy([r["longitude"] for r in ok], [r["latitude"] for r in ok]),
                         crs="EPSG:4326").to_crs(xb["utm_crs"])
    fp = xb["_footprint"].iloc[0]
    out = {"records": len(recs), "with_coordinates": len(ok)}
    for km in (0, 10):
        sel = g[g.geometry.within(fp.buffer(km * 1000))] if km else g[g.geometry.within(fp)]
        ht = sel["runupHt"].dropna() if "runupHt" in sel else []
        out[f"within_footprint_plus_{km}km"] = {"n": int(len(sel)), "with_runupHt": int(len(ht)),
                                                "runupHt_m": {"median": float(np.median(ht)), "max": float(np.max(ht))}
                                                if len(ht) else None}
    return out


def hurdat2_storm(storm_id: str) -> list[dict]:
    lines = (EXT / "nhc_hurdat2" / "hurdat2-1851-2025-092326.txt").read_text().splitlines()
    out, k = [], 0
    while k < len(lines):
        head = [x.strip() for x in lines[k].split(",")]
        n = int(head[2])
        if head[0] == storm_id:
            for row in lines[k + 1:k + 1 + n]:
                f = [x.strip() for x in row.split(",")]
                lat = float(f[4][:-1]) * (1 if f[4][-1] == "N" else -1)
                lon = float(f[5][:-1]) * (-1 if f[5][-1] == "W" else 1)
                out.append({"time": f"{f[0]} {f[1]}", "landfall": f[2] == "L", "status": f[3], "lat": lat, "lon": lon,
                            "vmax_kt": int(f[6]), "mslp_hpa": int(f[7]), "radii_nm": [int(x) for x in f[8:20]],
                            "rmw_nm": int(f[20]) if len(f) > 20 and f[20] else None})
            return out
        k += n + 1
    return out


def ebtrk_storm(storm_id: str) -> list[dict]:
    """First 12 whitespace fields of the new-format EBTRK: id name MMDDHH YYYY lat lon(W>0) vmax mslp rmax eye poci roci."""
    out = []
    for line in (EXT / "cira_ebtrk" / "EBTRK_AL_final_1851-2021_new_format_02-Sep-2022-1.txt").read_text().splitlines():
        t = line.split()
        if t and t[0] == storm_id:
            out.append({"time": f"{t[3]}{t[2]}", "lat": float(t[4]), "lon": -float(t[5]), "vmax_kt": int(t[6]),
                        "rmax_nm": int(t[8])})
    return out


def track_event(event: str, xb: dict) -> dict:
    sid, name = STORMS[event]
    c = xb["_points"].geometry.union_all().centroid
    best = hurdat2_storm(sid)
    ext = ebtrk_storm(sid)
    near = lambda pts, km: [p for p in pts if haversine_km(p["lat"], p["lon"], c.y, c.x) <= km]   # noqa: E731
    d = [haversine_km(p["lat"], p["lon"], c.y, c.x) for p in best]
    nb, ne = near(best, 300), near(ext, 300)
    return {"storm": f"{sid} {name}", "hurdat2_points": len(best),
            "closest_approach_km": float(min(d)) if d else None,
            "landfall_points": sum(p["landfall"] for p in best),
            "within_300km": {"points": len(nb), "max_vmax_kt": max((p["vmax_kt"] for p in nb), default=None),
                             "points_with_nonzero_radii": sum(any(r > 0 for r in p["radii_nm"]) for p in nb),
                             "hurdat2_rmw_present": sum(p["rmw_nm"] not in (None, -999) for p in nb)},
            "ebtrk_within_300km": {"points": len(ne), "rmax_valid": sum(p["rmax_nm"] > 0 for p in ne),
                                   "rmax_nm": [p["rmax_nm"] for p in ne]}}


def stn_hwms(event: str, xb: dict) -> dict:
    base = "https://stn.wim.usgs.gov/STNServices"
    lic = "USGS Short-Term Network (STN), public domain (U.S. Government work)"
    events = fetch_json(f"{base}/Events.json", "usgs_stn", "Events.json", lic)
    year = {"hurricane-harvey": "2017", "hurricane-florence": "2018", "hurricane-michael": "2018"}[event]
    cand = [e for e in events if STN_NAMES[event].lower() in e.get("event_name", "").lower()
            and year in str(e.get("event_start_date", ""))]
    if not cand:
        return {"status": f"no STN event named {STN_NAMES[event]} {year}"}
    import geopandas as gpd
    out = {"stn_events": [{"id": e["event_id"], "name": e["event_name"]} for e in cand]}
    hw = []
    for e in cand:
        hw += fetch_json(f"{base}/HWMs/FilteredHWMs.json", "usgs_stn", f"hwms_event{e['event_id']}.json", lic,
                         {"Event": e["event_id"]})
    ok = [h for h in hw if h.get("latitude_dd") is not None and h.get("longitude_dd") is not None]
    g = gpd.GeoDataFrame(ok, geometry=gpd.points_from_xy([h["longitude_dd"] for h in ok], [h["latitude_dd"] for h in ok]),
                         crs="EPSG:4326").to_crs(xb["utm_crs"])
    fp = xb["_footprint"].iloc[0]
    for km in (0, 10):
        sel = g[g.geometry.within(fp.buffer(km * 1000))] if km else g[g.geometry.within(fp)]
        out[f"within_footprint_plus_{km}km"] = {
            "hwms": int(len(sel)),
            "with_height_above_ground": int(sel["height_above_gnd"].notna().sum()) if "height_above_gnd" in sel else 0}
    out["hwms_total"] = len(hw)
    return out


# â”€â”€ HumAID â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def humaid() -> dict:
    """Tweets and label distribution per xBD event from QCRI's per-event files (JSON arrays of
    {tweet_text, class_label}), with the draft mapping applied. Events absent from HumAID are listed as such."""
    if not HUMAID_DIR.exists():
        return {"status": f"missing: {HUMAID_DIR}"}
    out = {"source": "QCRI/HumAID-events @ 2e7ea23332006f075068b90d401b178d847b447a",
           "humaid_events_available": sorted(p.name for p in HUMAID_DIR.iterdir() if p.is_dir()), "by_event": {}}
    for xbd, hev in HUMAID_EVENT_OF.items():
        if hev is None:
            out["by_event"][xbd] = {"status": "not in HumAID (no text layer)"}
            continue
        per_split, labels = {}, Counter()
        for sp in ("train", "dev", "test"):
            rows = json.loads((HUMAID_DIR / hev / f"{sp}.json").read_text(encoding="utf-8"))
            per_split[sp] = len(rows)
            labels.update(r["class_label"] for r in rows)
        mapped = Counter()
        for k, v in labels.items():
            mapped[HUMAID_TO_SILO1.get(k, f"UNMAPPED:{k}") or "excluded"] += v
        out["by_event"][xbd] = {"humaid_event": hev, "tweets_by_split": per_split, "tweets": sum(per_split.values()),
                                "humaid_labels": dict(labels), "silo1_labels_after_mapping": dict(mapped),
                                "unmapped_labels": sorted(k for k in labels if k not in HUMAID_TO_SILO1),
                                "excluded_by_mapping": int(mapped.get("excluded", 0)),
                                "rescue_volunteering_or_donation_effort": int(labels.get(
                                    "rescue_volunteering_or_donation_effort", 0))}
    return out


# â”€â”€ driver â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def strip(d):
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--events", nargs="+", default=list(EVENTS))
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    git = require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    res = {}
    for ev in args.events:
        r = {}
        xb = xbd_event(ev)
        r["xbd"] = strip(xb)
        for key, fn in (("osm", lambda: osm_event(ev, xb)), ("hifld", lambda: hifld_event(xb) if ev != "palu-tsunami"
                                                                  else {"status": "not applicable (US-only layer)"})):
            try:
                r[key] = fn()
            except Exception as e:  # noqa: BLE001  (one failing source must not hide the others; it is recorded)
                r[key] = {"status": f"FAILED: {type(e).__name__}: {e}"}
        hazard = {}
        try:
            if ev == "palu-tsunami":
                for tag, sub in (("shakemap_us_reviewed", "us_1543306574233"), ("shakemap_atlas", "atlas_1594396557034")):
                    hazard[tag] = shakemap(EXT / "usgs_shakemap" / "us1000h3p4" / sub / "grid.xml", xb)
                hazard["ncei_runups"] = runups(xb)
            else:
                hazard["track"] = track_event(ev, xb)
                hazard["stn_hwms"] = stn_hwms(ev, xb)
        except Exception as e:  # noqa: BLE001
            hazard["status"] = f"FAILED: {type(e).__name__}: {e}"
        r["hazard"] = hazard
        res[ev] = r
        print(f"{ev}: {json.dumps(strip(r['xbd']), default=str)[:300]}", flush=True)
    try:
        hum = humaid()
    except Exception as e:  # noqa: BLE001
        hum = {"status": f"FAILED: {type(e).__name__}: {e}"}
    run_dir = OUT_DIR / "feasibility"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "fetched_files.json").write_text(json.dumps(FETCHED, indent=1), encoding="utf-8")
    write_metrics(run_dir / "metrics.json", {"events": res, "humaid": hum, "humaid_label_mapping": HUMAID_TO_SILO1,
                                             "fetched_files": len(FETCHED), "training_git": git},
                  seed=0, config={"events": args.events, "footprint_buffer_m": FOOTPRINT_BUFFER_M,
                                  "facility_buffer_m": FACILITY_BUFFER_M, "max_graph_area_km2": MAX_GRAPH_AREA_KM2,
                                  "external_root": str(EXT)},
                  split_sizes={ev: res[ev]["xbd"]["test_mix_by_seed"] for ev in res}, runtime_s=time.perf_counter() - t0)
    print(f"wrote {run_dir / 'metrics.json'} ({len(FETCHED)} fetched files)")


if __name__ == "__main__":
    main()
