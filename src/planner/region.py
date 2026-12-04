"""
Planner region: the buildings of one xBD event in one split seed's TEST pairs (the only pairs where every Silo 2 method
made out-of-sample predictions), with

  - the true damage state from the xBD post label (the oracle and the patient draws use it);
  - each Silo 2 method's per-building class probabilities (results/silo2_dmg/building_probs/<method>_seed<k>/
    probs_test.npz: the stage-2 softmax averaged over the building's own pixels);
  - whether that method's stage-1 model DETECTED the building: at least half of its pixels localised, the same
    majority rule as the committed per-building records. A method plans only for the buildings it detected;
  - the building centroid (lon/lat from the label polygon, metres in the event's UTM zone).

Buildings labelled "un-classified" (no true state) and buildings with no own pixel (fully covered by a later polygon,
NaN probabilities) are dropped and counted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.fl.utils import RESULTS_DIR
from src.planner.assumptions import DAMAGE_STATES

METHODS = ("centralized", "local_only", "fedavg", "fedavg_ft")
DETECTED_MIN_FRAC = 0.5


@dataclass
class Region:
    event: str
    seed: int
    pair_id: np.ndarray
    uid: np.ndarray
    state: np.ndarray                    # (N,) 0..3 index into DAMAGE_STATES
    lonlat: np.ndarray                   # (N, 2)
    xy: np.ndarray                       # (N, 2) metres, UTM
    crs: str
    probs: dict[str, np.ndarray]         # method -> (N, 4)
    detected: dict[str, np.ndarray]      # method -> (N,) bool
    dropped: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.state)


def _centroids(label_dir: Path, pair_ids) -> dict[tuple[str, str], tuple[float, float]]:
    from shapely import wkt
    out = {}
    for pid in sorted(set(pair_ids)):
        d = json.loads((label_dir / f"{pid}_post_disaster.json").read_text(encoding="utf-8"))
        for f in d["features"]["lng_lat"]:
            if f["properties"].get("feature_type", "building") != "building":
                continue
            c = wkt.loads(f["wkt"]).centroid
            out[(pid, f["properties"]["uid"])] = (c.x, c.y)
    return out


def load_region(event: str, seed: int, methods=METHODS, results: Path = RESULTS_DIR,
                label_dir: Path | None = None) -> Region:
    import geopandas as gpd
    if label_dir is None:
        from src.fl.config import xbd_split_dir
        label_dir = xbd_split_dir("train") / "labels"
    tables = {}
    for m in methods:
        z = np.load(results / "silo2_dmg" / "building_probs" / f"{m}_seed{seed}" / "probs_test.npz")
        keep = z["event"] == event
        tables[m] = {k: z[k][keep] for k in ("pair_id", "uid", "true", "n_px", "frac_localised", "probs")}
    ref = tables[methods[0]]
    for m in methods[1:]:                  # every method scored the same buildings with the same labels
        t = tables[m]
        if not (np.array_equal(t["pair_id"], ref["pair_id"]) and np.array_equal(t["uid"], ref["uid"])
                and np.array_equal(t["true"], ref["true"])):
            raise AssertionError(f"{event} seed {seed}: {m} has different buildings than {methods[0]}")
    n_total = len(ref["uid"])
    classified = np.isin(ref["true"], DAMAGE_STATES)
    has_px = ref["n_px"] > 0
    keep = classified & has_px
    cent = _centroids(label_dir, ref["pair_id"][keep])
    lonlat = np.array([cent[(p, u)] for p, u in zip(ref["pair_id"][keep], ref["uid"][keep])], dtype=np.float64)
    pts = gpd.GeoSeries(gpd.points_from_xy(lonlat[:, 0], lonlat[:, 1]), crs="EPSG:4326")
    utm = pts.estimate_utm_crs()
    p = pts.to_crs(utm)
    state = np.array([DAMAGE_STATES.index(s) for s in ref["true"][keep]], dtype=np.int64)
    probs = {m: tables[m]["probs"][keep].astype(np.float64) for m in methods}
    for m, pr in probs.items():
        if np.isnan(pr).any():
            raise AssertionError(f"{m}: NaN probabilities left after dropping buildings without pixels")
    return Region(event=event, seed=seed, pair_id=ref["pair_id"][keep], uid=ref["uid"][keep], state=state,
                  lonlat=lonlat, xy=np.column_stack([p.x.to_numpy(), p.y.to_numpy()]), crs=str(utm), probs=probs,
                  detected={m: tables[m]["frac_localised"][keep] >= DETECTED_MIN_FRAC for m in methods},
                  dropped={"total_in_test_pairs": int(n_total), "unclassified": int((~classified).sum()),
                           "no_own_pixel": int((classified & ~has_px).sum()), "kept": int(keep.sum())})
