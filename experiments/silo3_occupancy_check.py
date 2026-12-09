"""
Occupancy and facility cross-check for Palu (user decision 2026-12-05). BPS figures are used ONLY to check, never to
calibrate, the GHS-POP occupancy that goes into the planner.

  (a) GHS-POP population inside the OSM Kota Palu boundary vs the BPS 2018 population (Kota Palu Dalam Angka 2019,
      Table 3.1.4; the municipal 2018 population PROJECTION, not a census). If the ratio is off by more than 25%, the
      run stops (exit 2) before occupancy enters the planner.
  (b) Per kecamatan (OSM admin_level 6, names corrected by O.load_kecamatan): GHS-POP population vs BPS population, and the implied persons per xBD
      building (GHS-POP allocated to buildings by footprint area) next to BPS persons per household
      (population / households). Buildings are not households.
  (c) Hospitals: the cleaned OSM hospital layer per kecamatan vs BPS Table 4.2.4 (2018 counts of general and
      maternity hospitals and puskesmas). BPS counts facilities; they are not post-earthquake functional status.

    python -m experiments.silo3_occupancy_check        -> results/silo3_plan/occupancy_check/palu-tsunami/metrics.json
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time

import numpy as np

from src.fl.utils import RESULTS_DIR, require_clean_tree, require_dedicated_worktree, write_metrics
from src.planner import occupancy as O
from src.planner import facilities as F
from src.planner.facilities import load_osm

EVENT = "palu-tsunami"
BPS_DIR = O.EXT / "bps_palu"
MAX_RATIO_OFF = 0.25


def _bps_csv(name: str) -> list[dict]:
    with open(BPS_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def facility_kind(name) -> str:
    n = str(name or "").lower()
    if "puskesmas" in n:
        return "puskesmas"
    if "bersalin" in n:
        return "maternity"
    return "general_hospital"


def main() -> None:
    import geopandas as gpd
    from shapely.geometry import Point
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--allow-main-tree", action="store_true", help="smoke only: run from the main checkout")
    a = ap.parse_args()
    git = {**require_clean_tree(a.allow_dirty), **require_dedicated_worktree(a.allow_main_tree)}  # START provenance
    t0 = time.perf_counter()
    adm = gpd.read_file(O.EXT / "osm" / f"{EVENT}_admin_boundaries.geojson")
    adm = adm[adm.geom_type.isin(["Polygon", "MultiPolygon"]) & adm["admin_level"].astype(str).isin(["5", "6"])]
    kota = adm[(adm["admin_level"].astype(str) == "5") & (adm["name"] == "Palu")].geometry.iloc[0]
    kec_rec = O.load_kecamatan(EVENT)                     # documented OSM name corrections applied
    kec = {k["name"]: k["geometry"] for k in kec_rec}
    relabelled = {k["name"]: {"osm_name": k["osm_name"], "osm_relation": int(k["id"])} for k in kec_rec if k["corrected"]}
    hh = {r["kecamatan"]: r for r in _bps_csv("bps_palu_2019_table_3_1_4_households_2018.csv")}
    hosp_bps = {r["kecamatan"]: r for r in _bps_csv("bps_palu_2019_table_4_2_4_health_facilities.csv")}
    pop, transform = O.ghs_grid(EVENT, kota.bounds)

    # (a)
    ghs_kota = O.population_in(pop, transform, kota)
    bps_kota = int(hh["Kota Palu (total)"]["population_2018_projection"])
    ratio = ghs_kota / bps_kota
    a_res = {"ghs_pop_in_kota_palu": ghs_kota, "bps_population_2018_projection": bps_kota, "ratio_ghs_to_bps": ratio,
             "within_25_percent": bool(abs(ratio - 1) <= MAX_RATIO_OFF)}

    # (b)
    fp = O.event_footprints(EVENT)
    keys = list(fp)
    arr = np.array([fp[k] for k in keys])
    pop_b, tr_b = O.ghs_grid(EVENT, (arr[:, 0].min(), arr[:, 1].min(), arr[:, 0].max(), arr[:, 1].max()))
    occ = O.allocate(pop_b, tr_b, arr[:, 0], arr[:, 1], arr[:, 2])
    pts = gpd.GeoSeries(gpd.points_from_xy(arr[:, 0], arr[:, 1]), crs="EPSG:4326")
    b_res, utm = {}, pts.estimate_utm_crs()
    for name, g in sorted(kec.items()):
        inside = pts.within(g).to_numpy()
        n_b = int(inside.sum())
        b_res[name] = {
            "osm_area_km2": float(gpd.GeoSeries([g], crs="EPSG:4326").to_crs(utm).area.iloc[0] / 1e6),
            "ghs_population": O.population_in(pop, transform, g),
            "bps_population_2018_projection": int(hh[name]["population_2018_projection"]) if name in hh else None,
            "bps_persons_per_household": float(hh[name]["persons_per_household"]) if name in hh else None,
            "xbd_buildings": n_b,
            "implied_persons_per_xbd_building": float(occ[inside].sum() / n_b) if n_b else None}
    b_res["note"] = "buildings are not households; xBD covers only part of each kecamatan"

    # (c)
    utm_h = str(utm)
    h = load_osm(O.EXT / "osm" / f"{EVENT}_facilities_25km.geojson", utm_h, beds_default=50)
    h_ll = gpd.GeoSeries(gpd.points_from_xy(h.xy[:, 0], h.xy[:, 1]), crs=utm_h).to_crs("EPSG:4326")
    raw = gpd.read_file(O.EXT / "osm" / f"{EVENT}_facilities_25km.geojson")
    rc = raw.to_crs(utm_h).geometry.centroid
    tag_cols = [c for c in raw.columns if c not in ("geometry", "element", "id")]
    osm_by = {}
    for name, xy, p in zip(h.name, h.xy, h_ll):
        where = next((k for k, g in kec.items() if g.contains(p)), "outside Kota Palu")
        d = np.hypot(rc.x.to_numpy() - xy[0], rc.y.to_numpy() - xy[1])
        src = [j for j in range(len(raw)) if d[j] < 1e-6 or
               (d[j] <= F.MERGE_SAME_NAME_M and F._norm(name) and F._norm(raw["name"].iloc[j]) == F._norm(name))]
        osm_by.setdefault(where, []).append({
            "name": name, "kind": facility_kind(name), "lon": round(float(p.x), 6), "lat": round(float(p.y), 6),
            "osm_features": [{"element": raw["element"].iloc[j], "id": int(raw["id"].iloc[j]),
                              "tags": {c: raw[c].iloc[j] for c in tag_cols if raw[c].iloc[j] is not None
                                       and raw[c].iloc[j] == raw[c].iloc[j]}} for j in src]})
    c_res = {}
    for name in sorted(set(hosp_bps) | set(osm_by)):
        if name == "Kota Palu":
            continue
        listed = osm_by.get(name, [])
        cnt = {k: sum(1 for x in listed if x["kind"] == k) for k in ("general_hospital", "maternity", "puskesmas")}
        bps = hosp_bps.get(name)
        exp = {"general_hospital": int(bps["general_hospital_2018"]), "maternity": int(bps["maternity_2018"]),
               "puskesmas": int(bps["puskesmas_2018"])} if bps else None
        c_res[name] = {"osm": listed, "osm_counts": cnt, "bps_2018": exp,
                       "osm_minus_bps": {k: cnt[k] - exp[k] for k in cnt} if exp else None}
    c_res["note"] = ("OSM layer = hospital-tagged features within 25 km after the cleaning rule (src/planner/facilities.py),"
                     " so most puskesmas are not in it by design; BPS = facility counts, not functional status")

    out = RESULTS_DIR / "silo3_plan" / "occupancy_check" / EVENT
    write_metrics(out / "metrics.json",
                  {"a_kota_total": a_res, "b_by_kecamatan": b_res, "c_hospitals": c_res, "training_git": git,
                   "kecamatan_relabelled": relabelled,
                   "limitations": ["GHS-POP is residential population: people at the coast at ~18:02 local time on "
                                   "28 Sep 2018 are missed (to verify)",
                                   "BPS 2018 figures are a municipal projection, not a census",
                                   "OSM boundaries and facilities are today's map"]},
                  seed=0, config={"event": EVENT, "max_ratio_off": MAX_RATIO_OFF, "ghs": O.ghs_paths(EVENT)},
                  split_sizes={"xbd_buildings": len(keys)}, runtime_s=time.perf_counter() - t0, git_start=git)
    print(f"(a) GHS-POP in Kota Palu {ghs_kota:,.0f} vs BPS {bps_kota:,} -> ratio {ratio:.3f}")
    for name, r in b_res.items():
        if isinstance(r, dict):
            print(f"  {name:13s} area {r['osm_area_km2']:6.1f} km2  GHS {r['ghs_population']:9,.0f}  BPS "
                  f"{r['bps_population_2018_projection'] or 0:7,}  hh {r['bps_persons_per_household']}  xBD bldgs "
                  f"{r['xbd_buildings']:6d}  persons/bldg {r['implied_persons_per_xbd_building']}")
    for name, r in c_res.items():
        if isinstance(r, dict):
            print(f"  hospitals {name:18s} OSM {r['osm_counts']}  BPS {r['bps_2018']}")
    if not a_res["within_25_percent"]:
        print("STOP: GHS-POP total differs from BPS by more than 25%; occupancy must not enter the planner yet.")
        sys.exit(2)


if __name__ == "__main__":
    main()
