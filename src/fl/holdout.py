"""
Leave-one-event-out runs (docs/LEAVE_PALU_OUT.md): the same recipes trained without some xBD clients.

One place decides everything that must differ from a headline run, so no headline result or checkpoint can be
overwritten or resumed by a hold-out run:
  - the split: excluded clients are removed from part["clients"] and kept, with all their pairs, under
    part["excluded"] (they are evaluated, never trained on);
  - the result directory: results/silo2_lpo_loc|dmg for Palu, results/<base>_excl_<events> otherwise;
  - the checkpoint tag: "lpo_<tag>" / "excl-<events>_<tag>";
  - the resume signature: gains "exclude_clients" (a headline signature is unchanged, so headline checkpoints
    stay resumable exactly as before).
"""

from __future__ import annotations

import copy

PALU = "palu-tsunami"
HOLDOUT_METHODS = ("centralized", "fedavg")     # local-only reuses the headline local models; no FedAvg+FT (it
                                                # would need the held-out event's labels)


def normalise(exclude) -> tuple[str, ...]:
    return tuple(sorted(set(exclude or ())))


def exclude_clients(part: dict, exclude) -> dict:
    """A copy of the partition without the excluded clients; their splits move to part["excluded"]."""
    ex = normalise(exclude)
    if not ex:
        return part
    unknown = [e for e in ex if e not in part["clients"]]
    if unknown:
        raise ValueError(f"cannot exclude {unknown}: not training clients ({sorted(part['clients'])})")
    if len(ex) >= len(part["clients"]):
        raise ValueError("excluding every client leaves nothing to train on")
    out = copy.deepcopy(part)
    out["excluded"] = {e: out["clients"].pop(e) for e in ex}
    return out


def excluded_pairs(part: dict) -> dict[str, list[str]]:
    """Every pair of each excluded client (train + val + test of its same-disaster split), in split order."""
    return {e: [p for s in ("train", "val", "test") for p in c[s]] for e, c in part.get("excluded", {}).items()}


def _label(ex: tuple[str, ...]) -> str:
    return "+".join(ex)


def holdout_dir(base: str, exclude) -> str:
    """Result directory name: base itself for a headline run; silo2_lpo_<stage> for leave-Palu-out."""
    ex = normalise(exclude)
    if not ex:
        return base
    if ex == (PALU,) and base.startswith("silo2_"):
        return "silo2_lpo_" + base[len("silo2_"):]
    return f"{base}_excl_{_label(ex)}"


def holdout_tag(tag: str, exclude) -> str:
    ex = normalise(exclude)
    if not ex:
        return tag
    return f"lpo_{tag}" if ex == (PALU,) else f"excl-{_label(ex)}_{tag}"


def holdout_signature(exclude) -> dict:
    ex = normalise(exclude)
    return {"exclude_clients": list(ex)} if ex else {}


def check_methods(methods, exclude) -> None:
    if normalise(exclude):
        bad = [m for m in methods or () if m not in HOLDOUT_METHODS]
        if bad:
            raise SystemExit(f"{bad} are not hold-out methods (allowed with --exclude-clients: {HOLDOUT_METHODS})")
