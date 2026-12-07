"""Overlap metrics between two segmentations."""
from __future__ import annotations

import numpy as np


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 1.0  # both empty: perfect agreement by convention
    return 2.0 * int(np.logical_and(a, b).sum()) / denom


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    union = int(np.logical_or(a, b).sum())
    return 1.0 if union == 0 else int(np.logical_and(a, b).sum()) / union


def per_slice_dice(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Dice per slice (NaN where both are empty) - shows *where* two methods disagree."""
    out = np.full(a.shape[0], np.nan)
    for k in range(a.shape[0]):
        if a[k].any() or b[k].any():
            out[k] = dice(a[k], b[k])
    return out
