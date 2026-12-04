"""
Palu hazard-only damage prior (phase 1 of two-phase planning). Rules fixed and recorded in docs/SILO3_V2_PLAN.md on
2026-12-05 BEFORE any comparison with xBD damage; the prior's AUC against true damage is reported, never tuned on.

Flow depth at a building, from the NOAA NCEI runup records of the event (water heights H, horizontal inundation
distances L) and the OSM coastline (distance d from the building to the nearest coastline):
  H(b) = inverse-distance-weighted (power 1) runup height over the K nearest records with a height within SEARCH_M;
         0 if there is none (no recorded tsunami nearby)
  L(b) = IDW of the horizontal inundation distance over the K nearest records that have one within SEARCH_M; if none,
         the median inundation distance of all such records of the event (a data constant, not tuned on damage)
  Option A (primary):    depth = H x max(0, 1 - d / (f x L))        linear decay from the coast to the inundation limit
  Option B (robustness): depth = H if d <= f x L else 0
  f = Assumptions.inundation_distance_factor (1.0; in the x0.5 / x2 grid).
This is the same idea as Mas et al. (2020), who interpolated surveyed flow-depth points into a depth surface.

Fragility (flow depth in metres):
  primary (chosen before any comparison with xBD damage): Lahcene et al. (2021), Table E2, 2018 Sulawesi-Palu,
    simulated flow depth, logit GLM, eta_i = theta_0i + theta_1 ln(x), P(DS >= ds_i) = 1 / (1 + exp(-eta_i));
    ds1 partial damage repairable, ds2 partial damage unrepairable, ds3 complete damage; confined masonry with
    unreinforced clay brick (~95% of the surveyed buildings). Mapped to xBD: ds1 -> minor, ds2 -> major,
    ds3 -> destroyed (label: damage-scale mapping is an assumption).
  variant: Mas et al. (2020), field survey (n = 307), lognormal CDF, P(damaged) = Phi((ln x - 0.318) / 0.748), where
    "damaged" = complete + unrepairable partial damage -> xBD major + destroyed (labelled mapping); its split into
    major vs destroyed follows the Lahcene ratio P(>= ds3) / P(>= ds2) at the same depth; P(minor) = 0.
Damage that is not caused by tsunami inundation (earthquake shaking, liquefaction, e.g. Balaroa and Petobo) is not in
this prior by construction; Mas et al.'s satellite-based curves show damage at zero depth for the same reason.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

K_NEAREST, SEARCH_M = 3, 5000.0
LAHCENE_PALU_SIM = {"theta0": (2.37, -0.79, -2.20), "theta1": 0.91, "link": "logit",
                    "source": "Lahcene et al. 2021, NHESS 21:2313, Table E2, simulated flow depth (best estimates)"}
LAHCENE_PALU_OBS = {"theta0": (2.33, -0.71, -2.09), "theta1": 0.57, "link": "logit",
                    "source": "Lahcene et al. 2021, NHESS 21:2313, Table E2, observed flow depth (best estimates)"}
MAS_FS = {"mean": 0.318, "sd": 0.748, "form": "lognormal",
          "source": "Mas et al. 2020, Pure Appl. Geophys. 177:2437, field survey (n = 307), R2 = 0.92"}


def lahcene_exceedance(depth: np.ndarray, coef=LAHCENE_PALU_SIM) -> np.ndarray:
    """(N, 3) P(DS >= ds1..ds3); 0 where depth <= 0."""
    d = np.asarray(depth, float)
    out = np.zeros((len(d), 3))
    pos = d > 0
    for i, t0 in enumerate(coef["theta0"]):
        out[pos, i] = 1.0 / (1.0 + np.exp(-(t0 + coef["theta1"] * np.log(d[pos]))))
    return out


def mas_damaged(depth: np.ndarray, coef=MAS_FS) -> np.ndarray:
    d = np.asarray(depth, float)
    out = np.zeros(len(d))
    pos = d > 0
    if pos.any():
        from scipy.special import ndtr
        out[pos] = ndtr((np.log(d[pos]) - coef["mean"]) / coef["sd"])
    return out


def state_probs(depth: np.ndarray, curve: str = "lahcene") -> np.ndarray:
    """(N, 4) probabilities over xBD states (no, minor, major, destroyed)."""
    ex = lahcene_exceedance(depth)
    if curve == "lahcene":
        p = np.column_stack([1 - ex[:, 0], ex[:, 0] - ex[:, 1], ex[:, 1] - ex[:, 2], ex[:, 2]])
    elif curve == "mas":
        dmg = mas_damaged(depth)
        r = np.divide(ex[:, 2], ex[:, 1], out=np.zeros(len(dmg)), where=ex[:, 1] > 0)
        p = np.column_stack([1 - dmg, np.zeros(len(dmg)), dmg * (1 - r), dmg * r])
    else:
        raise ValueError(curve)
    return np.clip(p, 0.0, 1.0)


def load_runups(path_glob_dir: Path, utm: str) -> dict:
    """NCEI runup records with coordinates, projected: xy, height (NaN if absent), horizontal inundation (NaN)."""
    import geopandas as gpd
    recs = []
    for f in sorted(Path(path_glob_dir).glob("event*_page*.json")):
        recs += json.loads(f.read_text(encoding="utf-8")).get("items", [])
    recs = [r for r in recs if r.get("latitude") is not None and r.get("longitude") is not None]
    g = gpd.GeoSeries(gpd.points_from_xy([r["longitude"] for r in recs], [r["latitude"] for r in recs]),
                      crs="EPSG:4326").to_crs(utm)
    num = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in recs])  # noqa: E731
    return {"xy": np.column_stack([g.x.to_numpy(), g.y.to_numpy()]), "height": num("runupHt"),
            "horiz": num("runupHoriz"), "n": len(recs)}


def idw(points_xy: np.ndarray, values: np.ndarray, query_xy: np.ndarray, k: int = K_NEAREST,
        radius: float = SEARCH_M) -> np.ndarray:
    """Inverse-distance (power 1) mean of the k nearest finite values within radius; NaN where none."""
    from scipy.spatial import cKDTree
    ok = np.isfinite(values)
    out = np.full(len(query_xy), np.nan)
    if not ok.any():
        return out
    tree = cKDTree(points_xy[ok])
    kk = min(k, int(ok.sum()))
    d, i = tree.query(query_xy, k=kk, distance_upper_bound=radius)
    d, i = d.reshape(len(query_xy), kk), i.reshape(len(query_xy), kk)
    v = values[ok]
    valid = np.isfinite(d)
    w = np.where(valid, 1.0 / np.maximum(d, 1.0), 0.0)
    vals = np.where(valid, v[np.minimum(i, len(v) - 1)], 0.0)
    has = valid.any(axis=1)
    out[has] = (w[has] * vals[has]).sum(1) / w[has].sum(1)
    return out


def coast_distance(coast_lines_utm, query_xy: np.ndarray) -> np.ndarray:
    """Distance (m) from each point to the nearest coastline geometry."""
    import shapely
    from shapely.ops import unary_union
    line = unary_union(list(coast_lines_utm))
    return shapely.distance(line, shapely.points(query_xy[:, 0], query_xy[:, 1]))


def flow_depth(H: np.ndarray, L: np.ndarray, d: np.ndarray, option: str, factor: float = 1.0) -> np.ndarray:
    H = np.nan_to_num(H, nan=0.0)
    reach = factor * L
    if option == "A":
        return H * np.clip(1.0 - d / reach, 0.0, None)
    if option == "B":
        return np.where(d <= reach, H, 0.0)
    raise ValueError(option)


def auc(score: np.ndarray, positive: np.ndarray) -> float | None:
    from scipy.stats import mannwhitneyu
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return None
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))
