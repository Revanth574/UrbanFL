"""
Class probabilities for Silo 1 runs, saved NEXT TO the predictions (never instead of them).

predict_with_probs() does one forward pass and returns the argmax prediction, computed exactly as before
(logits.argmax(dim=1) of the same forward pass), plus the softmax. Predictions files therefore stay byte-identical,
which is what the exact-match rerun check compares. Probabilities go to a separate compressed .npz (float32, one array
per key, columns in src.fl.partition.LABELS order). They feed precision@k and expected-damage style downstream use.

Storage (CLAUDE.md: no new binaries in git, 2026-12-06): the .npz is written OUTSIDE the repo, content-addressed, at
    <data root>/results_npz/<run dir relative to the repo>/<stem>.<sha256[:12]>.npz
(data root: env URBANFL_DATA, default C:\\data). save_probabilities() returns the record {path, sha256, bytes, logical};
callers put it into metrics.json under metrics["probabilities_store"][<file name>]. load_probabilities() reads a
grandfathered in-repo .npz if one exists, otherwise follows that record and verifies the SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
STORE_KEY = "probabilities_store"


def data_root() -> Path:
    return Path(os.environ.get("URBANFL_DATA", r"C:\data"))


@torch.no_grad()
def predict_with_probs(model: torch.nn.Module, X) -> tuple[np.ndarray, np.ndarray]:
    """(argmax prediction int64 [n], softmax probabilities float32 [n, n_classes]) from one forward pass."""
    model.eval()
    if not isinstance(X, torch.Tensor):
        X = torch.as_tensor(X, device=next(model.parameters()).device)
    logits = model(X)
    pred = logits.argmax(dim=1).cpu().numpy()
    probs = torch.softmax(logits.float(), dim=1).cpu().numpy().astype(np.float32)
    return pred, probs


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _logical(path: Path, repo: Path) -> Path:
    path = path.resolve()
    return path.relative_to(repo) if path.is_relative_to(repo) else Path(path.parent.name) / path.name


def save_probabilities(path: Path | str, probs: dict[str, np.ndarray], root: Path | None = None,
                       repo: Path = REPO) -> dict:
    """One float32 array per key (e.g. a client name, or 'heldout'); keys may contain '/'. `path` is the file's
    logical place next to the run's metrics.json; nothing is written there. Returns the store record."""
    return save_arrays(path, {k: np.asarray(v, dtype=np.float32) for k, v in probs.items()}, root, repo)


def save_arrays(path: Path | str, arrays: dict[str, np.ndarray], root: Path | None = None, repo: Path = REPO) -> dict:
    """Like save_probabilities, with every array's own dtype kept (e.g. string id columns next to float32 probs);
    no object arrays, so the file loads without pickle."""
    path = Path(path)
    logical = _logical(path, repo)
    out_dir = (root or data_root()) / "results_npz" / logical.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f"{logical.stem}.part.npz"
    if any(np.asarray(v).dtype == object for v in arrays.values()):
        raise TypeError("object arrays would need pickle to load")
    np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    sha = _sha256(tmp)
    final = out_dir / f"{logical.stem}.{sha[:12]}.npz"
    os.replace(tmp, final)                                    # same content -> same name; never a silent overwrite
    return {"path": str(final), "sha256": sha, "bytes": final.stat().st_size, "logical": logical.as_posix()}


def store_records(**records: dict) -> dict:
    """{STORE_KEY: {file name: record}} to merge into a run's metrics dict."""
    return {STORE_KEY: {Path(r["logical"]).name: r for r in records.values()}}


def resolve_probabilities(path: Path | str) -> Path:
    """The file to read for a logical probabilities path: the in-repo file if it exists (runs from before the rule),
    else the external file recorded in the sibling metrics.json, after checking its SHA-256."""
    path = Path(path)
    if path.exists():
        return path
    mpath = path.parent / "metrics.json"
    if not mpath.exists():
        raise FileNotFoundError(f"{path}: no in-repo file and no metrics.json beside it")
    m = json.loads(mpath.read_text(encoding="utf-8-sig"))
    rec = m.get("metrics", m).get(STORE_KEY, {}).get(path.name)
    if rec is None:
        raise FileNotFoundError(f"{path}: not in repo and {mpath} has no {STORE_KEY} record for it")
    ext = Path(rec["path"])
    if _sha256(ext) != rec["sha256"]:
        raise ValueError(f"{ext}: SHA-256 does not match the record in {mpath}")
    return ext


def load_probabilities(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(resolve_probabilities(path)) as z:
        return {k: z[k] for k in z.files}
