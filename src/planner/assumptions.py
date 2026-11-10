"""
Planner parameters that no event-specific data field provides. Every one is written into every planner output under
"assumptions" with its status and source, and every one is a parameter of the x0.5 / x2 sensitivity rule
(docs/SILO3_V2_PLAN.md, section 3.4): a planner conclusion is reported only if it holds at the default and at both ends
for every parameter.

Status of a default:
  - "sourced":    a published or government figure, checked on the source (or its index record) on the access date;
  - "reported":   a published figure seen only in a search result (the page refused automated access); to re-check;
  - "assumption": no source found; labelled as an assumption.
All sourced defaults are normal-operations figures (routine EMS, a peacetime fleet, census households); disaster-day
realism comes from the x0.5 / x2 range, so every one is in the sensitivity grid like the rest. Real event data (HIFLD BEDS, OSM roads and speeds, xBD labels) never
passes through this module.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

DAMAGE_STATES = ("no-damage", "minor-damage", "major-damage", "destroyed")
ACCESSED = "2026-11-09"


@dataclass(frozen=True)
class Assumptions:
    occupants_per_building: float = 2.73         # people per building (all buildings treated as residential)
    p_assist: tuple = (0.0, 0.02, 0.2, 0.6)      # hurricane: P(occupant needs assistance | damage state)
    bed_fraction: float = 0.1                    # available beds = bed_fraction x HIFLD BEDS
    beds_default: int = 50                       # hospitals without a BEDS field (OSM-only regions, e.g. Palu)
    ambulances_per_base: float = 1.03            # fleet = round(ratio x number of bases), spread over the bases
    on_scene_min: float = 15.5                   # minutes at the patient before leaving for hospital
    handover_min: float = 28.9                   # minutes at hospital (offload) before the ambulance is free again
    speed_factor: float = 1.0                    # multiplies the OSM free-flow edge speeds
    impair_factor: float = 3.0                   # travel-time multiplier on edges next to damaged buildings


SOURCES = {
    "occupants_per_building": {
        "status": "reported",
        "source": "US Census Bureau QuickFacts, Harris County, Texas: persons per household, 2019-2023 (ACS 5-year) "
                  "= 2.73. https://www.census.gov/quickfacts/harriscountytexas",
        "note": "Persons per household (Census), used as an approximation of occupants per building; underestimates "
                "multi-unit buildings. Seen in a search result; census.gov refused automated access on the access "
                "date (re-check in a browser). Part of the Harvey footprint is in Fort Bend County (not yet "
                "checked). Palu: no figure yet."},
    "p_assist": {
        "status": "assumption",
        "source": None,
        "note": "No published P(needs assistance | damage state) for flooded homes was found."},
    "bed_fraction": {
        "status": "assumption",
        "source": None,
        "note": "Candidate source to check: national community-hospital occupancy (NCHS, Health, United States, from "
                "the AHA Annual Survey). Not used until verified."},
    "beds_default": {
        "status": "assumption",
        "source": None,
        "note": "Only for hospitals without a BEDS field (Palu: OSM has no beds tags)."},
    "ambulances_per_base": {
        "status": "sourced",
        "source": "Houston Fire Department station list, https://houstontx.gov/fire/about/firestations.html: "
                  "89 active stations; 92 full-time transport units (55 Ambulance, incl. 1 temporarily reassigned, "
                  "and 37 Medic) -> 1.03 per station. Counted from the page table by script.",
        "note": "A 2026 snapshot used for 2017; excludes 4 peak-time ambulances and supervisor units. Bases are the "
                "OSM fire and ambulance stations. Palu: no stations in OSM, bases are themselves an assumption."},
    "on_scene_min": {
        "status": "sourced",
        "source": "Medrano NW et al. Activation and On-Scene Intervals for Severe Trauma EMS Interventions: An "
                  "Analysis of the NEMSIS Database. Prehosp Emerg Care 2023;27(1):46-53. doi:10.1080/"
                  "10903127.2022.2053615. Urban ground on-scene interval, mean 15.50 +/- 10.46 min (NEMSIS 2016-2019).",
        "note": "Routine US trauma calls (checked on the Europe PMC record); a flood rescue may take longer."},
    "handover_min": {
        "status": "sourced",
        "source": "Feldmeier M et al. Patterns in California Ambulance Patient Offload Times by Local Emergency "
                  "Medical Services Agency. JAMA Netw Open 2024;7(12):e2451022. Median monthly hospital-level "
                  "APOT-1 28.9 min (IQR 14.9-46.3); statewide weighted mean 42.8 min; state standard 30 min.",
        "note": "California 2021-2023, used for Texas 2017 and Palu 2018."},
    "speed_factor": {
        "status": "assumption",
        "source": "Edge speeds themselves are data: OSM maxspeed tags, missing values imputed per highway type "
                  "(osmnx add_edge_speeds).",
        "note": "1.0 = ambulances drive at the mapped / imputed free-flow speed."},
    "impair_factor": {
        "status": "assumption",
        "source": None,
        "note": "Slow-down on roads next to damaged buildings; replaced by the flood layer where it exists (Harvey)."},
}


def as_record(a: Assumptions) -> dict:
    """{parameter: {value, status, source, note}}, for every planner output."""
    vals = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(a).items()}
    return {"accessed": ACCESSED, "parameters": {k: {"value": vals[k], **SOURCES[k]} for k in vals}}


INTEGER = {"beds_default"}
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


def fleet_size(n_bases: int, ambulances_per_base: float) -> int:
    """Total ambulances: round(ratio x bases), at least 1."""
    return max(1, round(ambulances_per_base * n_bases))
