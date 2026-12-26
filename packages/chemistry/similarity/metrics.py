"""Exact binary fingerprint Tanimoto and Dice chemical similarity metrics."""
from __future__ import annotations

import numpy as np


def tanimoto_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    a = fp_a.astype(bool)
    b = fp_b.astype(bool)
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return float(inter / union)


def dice_similarity(fp_a: np.ndarray, fp_b: np.ndarray) -> float:
    a = fp_a.astype(bool)
    b = fp_b.astype(bool)
    inter = int(np.logical_and(a, b).sum())
    denom = int(a.sum()) + int(b.sum())
    if denom == 0:
        return 0.0
    return float(2.0 * inter / denom)


def pairwise_tanimoto_matrix(fps: list[np.ndarray]) -> np.ndarray:
    n = len(fps)
    mat = np.eye(n, dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            sim = tanimoto_similarity(fps[i], fps[j])
            mat[i, j] = sim
            mat[j, i] = sim
    return mat
