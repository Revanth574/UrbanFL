"""
Class probabilities for Silo 1 runs, saved NEXT TO the predictions (never instead of them).

predict_with_probs() does one forward pass and returns the argmax prediction, computed exactly as before
(logits.argmax(dim=1) of the same forward pass), plus the softmax. Predictions files therefore stay byte-identical,
which is what the exact-match rerun check compares. Probabilities go to a separate compressed .npz (float32, one array
per key, columns in src.fl.partition.LABELS order). They feed precision@k and expected-damage style downstream use.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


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


def save_probabilities(path: Path | str, probs: dict[str, np.ndarray]) -> Path:
    """One float32 array per key (e.g. a client name, or 'heldout'); keys may contain '/'."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v, dtype=np.float32) for k, v in probs.items()})
    return path


def load_probabilities(path: Path | str) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}
