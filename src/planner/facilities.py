"""
Hospitals for the planner, from the OSM facility file saved by the feasibility study
(C:/data/external/osm/<event>_facilities_25km.geojson) or, for US events, HIFLD (BEDS field).

OSM cleaning rule (stated, applied in code, counted in the output):
  - keep features tagged amenity=hospital or healthcare=hospital (polygons -> centroid);
  - drop names marking a former facility ("Ex." / "Eks." prefix);
  - drop primary-care facilities mis-tagged as hospitals: names starting with "Puskesmas" or "Klinik" (data fix of
    2026-12-09; Palu: Puskesmas Birobuli carried amenity=hospital);
  - merge features with the same normalised name within MERGE_SAME_NAME_M metres (OSM often maps a hospital as a
    node and as a building polygon);
  - keep unnamed hospital features (counted, and flagged by OSM id in the cleaning record).
Beds: a numeric OSM `beds` tag if present, else Assumptions.beds_default (labelled assumption).
Available beds = max(1, round(bed_fraction x beds)), bed_fraction in the x0.5 / x2 grid.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

MERGE_SAME_NAME_M = 500.0
FORMER = re.compile(r"^\s*(ex|eks)\.?\s", re.IGNORECASE)
PRIMARY_CARE = re.compile(r"^\s*(puskesmas|klinik)\b", re.IGNORECASE)


@dataclass
class Hospitals:
    name: list
    xy: np.ndarray          # (H, 2) metres
    beds: np.ndarray        # (H,) beds before bed_fraction
    beds_source: list       # "osm beds tag" | "assumption (beds_default)" | "HIFLD BEDS"
    cleaning: dict


def _norm(name) -> str:
    return re.sub(r"\s+", " ", str(name).strip().lower()) if isinstance(name, str) and name.strip() else ""


def _beds(value) -> float | None:
    try:
        b = float(value)
        return b if b > 0 else None
    except (TypeError, ValueError):
        return None


def clean_osm(names, xy, beds_tags, is_hospital, beds_default: int, ids=None) -> Hospitals:
    names, xy = list(names), np.asarray(xy, float)
    ids = list(ids) if ids is not None else [None] * len(names)
    keep, counts = [], {"features": len(names), "not_hospital": 0, "former": 0, "primary_care": 0,
                        "merged_duplicates": 0}
    dropped_primary = []
    for i, n in enumerate(names):
        if not is_hospital[i]:
            counts["not_hospital"] += 1
        elif isinstance(n, str) and FORMER.match(n):
            counts["former"] += 1
        elif isinstance(n, str) and PRIMARY_CARE.match(n):
            counts["primary_care"] += 1
            dropped_primary.append({"name": n, "osm": ids[i]})
        else:
            keep.append(i)
    out = []
    for i in keep:
        dup = next((j for j in out if _norm(names[i]) and _norm(names[i]) == _norm(names[j])
                    and np.hypot(*(xy[i] - xy[j])) <= MERGE_SAME_NAME_M), None)
        if dup is None:
            out.append(i)
        else:
            counts["merged_duplicates"] += 1
    beds, src = [], []
    for i in out:
        b = _beds(beds_tags[i])
        beds.append(b if b is not None else float(beds_default))
        src.append("osm beds tag" if b is not None else "assumption (beds_default)")
    counts["kept"] = len(out)
    counts["unnamed_kept"] = sum(1 for i in out if not _norm(names[i]))
    counts["primary_care_dropped"] = dropped_primary
    counts["flagged_unnamed_kept"] = [{"osm": ids[i], "flag": "unnamed hospital feature; kept, identity unverified"}
                                      for i in out if not _norm(names[i])]
    return Hospitals(name=[names[i] if isinstance(names[i], str) else None for i in out], xy=xy[out],
                     beds=np.array(beds), beds_source=src, cleaning=counts)


def load_osm(path, crs: str, beds_default: int) -> Hospitals:
    import geopandas as gpd
    f = gpd.read_file(path).to_crs(crs)
    col = lambda k: f[k] if k in f else None              # noqa: E731
    is_h = np.zeros(len(f), bool)
    for k in ("amenity", "healthcare"):
        if col(k) is not None:
            is_h |= (f[k] == "hospital").to_numpy()
    cent = f.geometry.centroid
    return clean_osm(f["name"].tolist() if "name" in f else [None] * len(f),
                     np.column_stack([cent.x.to_numpy(), cent.y.to_numpy()]),
                     f["beds"].tolist() if "beds" in f else [None] * len(f), is_h, beds_default,
                     ids=[f"{e}/{i}" for e, i in zip(f["element"], f["id"])] if {"element", "id"} <= set(f.columns)
                     else None)


def available_beds(h: Hospitals, bed_fraction: float) -> np.ndarray:
    return np.maximum(1, np.round(h.beds * bed_fraction)).astype(np.int64)
