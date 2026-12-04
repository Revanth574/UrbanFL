"""
Demand: expected people needing help per building from damage-state probabilities, and seeded patient draws from the
TRUE damage states for evaluation.

    expected[i] = occupants[i] * sum_s P(state s | building i) * rate[s]

rate[s] is P(needs assistance | s) for the hurricane (assumption) or a cited casualty rate per occupant for Palu (Hazus;
extracted later). Patient draws are Poisson(occupants * rate[true state]) per building: simulation randomness for
scenario generation only, seeded and labelled "simulated" wherever it is reported (CLAUDE.md rule 2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.planner.assumptions import DAMAGE_STATES


HAZUS_CSV = Path(__file__).resolve().parents[2] / "data" / "planner" / "hazus_eq_indoor_casualty_rates.csv"
# xBD state -> Hazus structural damage state (assumption, labelled; docs/SILO3_V2_PLAN.md section 3.4)
XBD_TO_HAZUS = {"no-damage": None, "minor-damage": "slight", "major-damage": "extensive", "destroyed": "complete"}
AMBULANCE_SEVERITIES = (2, 3)      # Hazus severity 2 (hospital care) and 3 (life-threatening); 1 = paraprofessional
                                   # aid, 4 = killed: neither needs ambulance transport to hospital


def hazus_rates(building_type: str = "URML", path: Path = HAZUS_CSV) -> np.ndarray:
    """(4,) ambulance-demand rate per occupant for xBD states (no, minor, major, destroyed) from the Hazus 6.1
    earthquake indoor casualty rates: sum of severities 2 and 3; complete damage = collapse share x the collapse rates
    + (1 - collapse share) x the no-collapse rates. A DAMAGE-STATE PROXY for Palu 2018 (earthquake + tsunami +
    liquefaction), labelled as such."""
    import csv
    with open(path, encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith("#"))
                if r["building_type"] == building_type]
    by = {r["damage_state"]: r for r in rows}
    sev = lambda r: sum(float(r[f"severity{k}_pct"]) for k in AMBULANCE_SEVERITIES) / 100.0   # noqa: E731
    share = float(by["complete_collapse"]["collapse_share_pct"]) / 100.0
    complete = share * sev(by["complete_collapse"]) + (1 - share) * sev(by["complete_no_collapse"])
    level = {"slight": sev(by["slight"]), "extensive": sev(by["extensive"]), "complete": complete}
    return np.array([0.0 if XBD_TO_HAZUS[s] is None else level[XBD_TO_HAZUS[s]] for s in DAMAGE_STATES])


def one_hot(states: np.ndarray) -> np.ndarray:
    """(N,) damage-state indices 0..3 -> (N, 4) probabilities (the oracle's input)."""
    out = np.zeros((len(states), len(DAMAGE_STATES)))
    out[np.arange(len(states)), states] = 1.0
    return out


def expected_demand(probs: np.ndarray, occupants: np.ndarray, rate) -> np.ndarray:
    """(N, 4) probabilities, (N,) occupants (0 for non-residential), (4,) rates -> (N,) expected people."""
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != len(DAMAGE_STATES):
        raise ValueError(f"probs must be (N, {len(DAMAGE_STATES)}), got {probs.shape}")
    if np.isnan(probs).any():
        raise ValueError("probs contain NaN (a building with no own pixel); drop or impute it explicitly first")
    return np.asarray(occupants, dtype=np.float64) * (probs @ np.asarray(rate, dtype=np.float64))


def realise_patients(true_states: np.ndarray, occupants: np.ndarray, rate, seed: int) -> np.ndarray:
    """(N,) patient counts under the true damage. Simulated, seeded."""
    lam = np.asarray(occupants, dtype=np.float64) * np.asarray(rate, dtype=np.float64)[true_states]
    return np.random.default_rng(seed).poisson(lam)


def grid_zones(xy: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Square grid zones over projected building centroids (metres). Returns (zone id per building, zone centroid
    (Z, 2) as the mean of its buildings). Only non-empty cells become zones, numbered in row-major cell order."""
    cells = np.floor((xy - xy.min(0)) / cell_m).astype(np.int64)
    keys = cells[:, 1] * (cells[:, 0].max() + 1) + cells[:, 0]
    uniq, zone = np.unique(keys, return_inverse=True)
    cent = np.zeros((len(uniq), 2))
    np.add.at(cent, zone, xy)
    return zone, cent / np.bincount(zone)[:, None]


def by_zone(values: np.ndarray, zone: np.ndarray, n_zones: int) -> np.ndarray:
    return np.bincount(zone, weights=values, minlength=n_zones)
