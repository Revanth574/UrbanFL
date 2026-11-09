"""
Planner parameters that no real data source provides. Each one is an ASSUMPTION: it is written into every planner
output under "assumptions", and is one of the parameters of the x0.5 / x2 sensitivity rule (docs/SILO3_V2_PLAN.md,
section 3.4). A planner conclusion is reported only if it holds at the default and at both ends for every parameter.

The defaults below are placeholders awaiting the user's confirmation (status "to confirm"); none is presented as a
measured quantity. Real fields (HIFLD BEDS, OSM road classes, xBD damage labels) never pass through this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

DAMAGE_STATES = ("no-damage", "minor-damage", "major-damage", "destroyed")


@dataclass(frozen=True)
class Assumptions:
    occupants_per_building: float = 2.5          # people per residential building (no population layer yet)
    p_assist: tuple = (0.0, 0.02, 0.2, 0.6)      # hurricane: P(occupant needs assistance | damage state)
    bed_fraction: float = 0.1                    # available beds = bed_fraction x HIFLD BEDS
    beds_default: int = 50                       # hospitals without a BEDS field (OSM-only regions, e.g. Palu)
    ambulances_per_base: int = 2
    on_scene_min: float = 10.0                   # minutes at the patient before leaving for hospital
    handover_min: float = 15.0                   # minutes at hospital before the ambulance is free again
    speed_factor: float = 1.0                    # multiplies free-flow road speeds
    impair_factor: float = 3.0                   # travel-time multiplier on edges next to damaged buildings

    def as_record(self) -> dict:
        return {"status": "assumption (to confirm)", **{k: list(v) if isinstance(v, tuple) else v
                                                         for k, v in asdict(self).items()}}


INTEGER = {"beds_default", "ambulances_per_base"}
PROBABILITY_VECTORS = {"p_assist"}
SENSITIVE = tuple(f.name for f in fields(Assumptions))


def scaled(a: Assumptions, name: str, factor: float) -> Assumptions:
    """One parameter times factor; integers rounded and kept >= 1, probabilities clipped to [0, 1]."""
    v = getattr(a, name)
    if name in PROBABILITY_VECTORS:
        new = tuple(min(1.0, p * factor) for p in v)
    elif name in INTEGER:
        new = max(1, round(v * factor))
    else:
        new = v * factor
    return replace(a, **{name: new})


def sensitivity_grid(a: Assumptions, factors=(0.5, 2.0)):
    """('default', None, 1.0, a), then (name, factor, a') for every parameter at x0.5 and x2, one at a time."""
    yield "default", None, 1.0, a
    for name in SENSITIVE:
        for f in factors:
            yield f"{name}_x{f:g}", name, f, scaled(a, name, f)
