"""
Harvey flood hazard coverage (docs/SILO3_V2_PLAN.md, decision 1 of 2026-11-09). Measurement only.

Source: USGS data release doi:10.5066/F7VH5N3N (inundation layers for the August-September 2017 flood in Texas),
items Brazos (upper, lower), San Bernard (upper, middle, lower) and San Jacinto, downloaded by hand from ScienceBase
(the site blocks automated access) to C:/data/external/usgs_harvey_inundation/. Per reach the release has a mapped
boundary (where flooding was mapped), the final inundation polygon, and high-water marks (HWM points).

For every xBD hurricane-harvey building centroid: inside a mapped boundary? inside an inundation polygon? Reported
overall, per reach and per damage class. A building OUTSIDE every mapped boundary has UNKNOWN flood status (not
mapped), never "not flooded". Also: HWMs inside the xBD footprint, and whether the two Brazos depth rasters are the
same file (both are named brazos_lower_depth.tif). Depth at buildings needs a raster reader (not installed): missing.

Run:  python -m experiments.silo3_harvey_flood        writes results/silo3_feasibility/harvey_flood/metrics.json
"""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from experiments.silo3_feasibility import DAMAGE, EXT, OUT_DIR, sha256, xbd_event
from src.fl.utils import require_clean_tree, write_metrics

SRC = EXT / "usgs_harvey_inundation"
DOI = "10.5066/F7VH5N3N"
REACHES = ("Brazos_upper", "Brazos_lower", "San_Bernard_upper", "San_Bernard_middle", "San_Bernard_lower",
           "San_Jacinto")


def layer_kind(name: str) -> str | None:
    n = name.lower()
    if "hwm" in n:
        return "hwm"
    if "bnd" in n:
        return "boundary"
    if "final" in n or "polygon" in n:
        return "inundation"
    return None


def reach_layers(reach: str) -> dict[str, Path]:
    """{kind: shapefile} for one reach folder; exactly one file per kind."""
    out: dict[str, Path] = {}
    for shp in sorted((SRC / reach).glob("*.shp")):
        kind = layer_kind(shp.stem)
        if kind is None:
            continue
        if kind in out:
            raise ValueError(f"{reach}: two {kind} layers ({out[kind].name}, {shp.name})")
        out[kind] = shp
    missing = {"boundary", "inundation", "hwm"} - set(out)
    if missing:
        raise FileNotFoundError(f"{reach}: missing {sorted(missing)} in {SRC / reach}")
    return out


def coverage(points, layers: dict[str, dict[str, Path]], footprint) -> dict:
    import geopandas as gpd
    crs = footprint.crs
    pts = points.to_crs(crs)
    n = len(pts)
    in_bnd_any = in_inu_any = None
    per_reach = {}
    for reach, lay in layers.items():
        bnd = gpd.read_file(lay["boundary"]).to_crs(crs).union_all()
        inu = gpd.read_file(lay["inundation"]).to_crs(crs).union_all()
        hwm = gpd.read_file(lay["hwm"]).to_crs(crs)
        ib, ii = pts.within(bnd).to_numpy(), pts.within(inu).to_numpy()
        in_bnd_any = ib if in_bnd_any is None else in_bnd_any | ib
        in_inu_any = ii if in_inu_any is None else in_inu_any | ii
        per_reach[reach] = {"files": {k: p.name for k, p in lay.items()},
                            "buildings_in_mapped_boundary": int(ib.sum()), "buildings_in_inundation": int(ii.sum()),
                            "hwm_points": len(hwm), "hwm_in_xbd_footprint": int(hwm.within(footprint.iloc[0]).sum())}
    dmg = points["damage"].to_numpy()
    by_class = {}
    for d in DAMAGE:
        m = dmg == d
        k = int(m.sum())
        if not k:
            continue
        mb = int((m & in_bnd_any).sum())
        by_class[d] = {"buildings": k, "in_mapped_boundary": mb, "in_inundation": int((m & in_inu_any).sum()),
                       "share_in_mapped_boundary": mb / k,
                       "share_inundated_of_mapped": float((m & in_inu_any).sum() / mb) if mb else None}
    return {"buildings": n, "in_any_mapped_boundary": int(in_bnd_any.sum()),
            "in_any_inundation": int(in_inu_any.sum()), "share_in_any_mapped_boundary": float(in_bnd_any.mean()),
            "share_in_any_inundation": float(in_inu_any.mean()),
            "unknown_flood_status": int((~in_bnd_any).sum()),
            "note": "outside every mapped boundary = flood status unknown (not mapped), not 'dry'",
            "by_damage_class": by_class, "per_reach": per_reach}


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvey flood-layer coverage of the xBD buildings")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()
    git = require_clean_tree(args.allow_dirty)
    t0 = time.perf_counter()
    xb = xbd_event("hurricane-harvey")
    layers = {r: reach_layers(r) for r in REACHES}
    cov = coverage(xb["_points"], layers, xb["_footprint"])
    up = SRC / "Depth_Brazos_upper" / "brazos_lower_depth.tif"
    lo = SRC / "Depth_Brazos_lower" / "brazos_lower_depth.tif"
    rasters = {"brazos_upper_file": "Depth_Brazos_upper/brazos_lower_depth.tif",
               "brazos_lower_file": "Depth_Brazos_lower/brazos_lower_depth.tif",
               "same_sha256": sha256(up) == sha256(lo), "depth_at_buildings": "missing (no raster reader installed)"}
    run_dir = OUT_DIR / "harvey_flood"
    run_dir.mkdir(parents=True, exist_ok=True)
    write_metrics(run_dir / "metrics.json",
                  {"source": f"USGS data release doi:{DOI}", "coverage": cov, "depth_rasters": rasters,
                   "damage_counts": dict(Counter(xb["_points"]["damage"])), "training_git": git},
                  seed=0, config={"event": "hurricane-harvey", "reaches": list(REACHES), "source_dir": str(SRC)},
                  split_sizes={"buildings": int(len(xb["_points"]))}, runtime_s=time.perf_counter() - t0)
    print(f"buildings {cov['buildings']}: in a mapped boundary {cov['in_any_mapped_boundary']} "
          f"({cov['share_in_any_mapped_boundary']:.1%}), inundated {cov['in_any_inundation']}; "
          f"Brazos depth rasters identical: {rasters['same_sha256']}")
    for d, r in cov["by_damage_class"].items():
        print(f"  {d:14s} n={r['buildings']:6d} mapped {r['share_in_mapped_boundary']:.1%} "
              f"inundated-of-mapped {r['share_inundated_of_mapped']}")


if __name__ == "__main__":
    main()
