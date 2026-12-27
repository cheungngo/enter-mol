"""Parametric and Nonparametric Effect Sizes (Cohen's d_z, Hedges' g, Cliff's delta)."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def paired_cohens_dz(differences: list[float]) -> float:
    d = np.asarray(differences, dtype=float)
    if d.size < 2 or not np.isfinite(d).all():
        raise EpistemicInvariantError("paired_cohens_dz requires >= 2 finite differences.")
    sd = float(np.std(d, ddof=1))
    if sd <= 1e-15:
        return 0.0
    return float(np.mean(d)) / sd


def hedges_g_independent(group_a: list[float], group_b: list[float]) -> float:
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.size < 2 or b.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise EpistemicInvariantError("hedges_g_independent requires two finite groups of size >= 2.")
    df = int(a.size + b.size - 2)
    s_pool = math.sqrt(((a.size - 1) * float(np.var(a, ddof=1)) + (b.size - 1) * float(np.var(b, ddof=1))) / df)
    if s_pool <= 1e-15:
        return 0.0
    d = (float(np.mean(a)) - float(np.mean(b))) / s_pool
    j_corr = 1.0 - (3.0 / (4.0 * df - 1.0))
    return d * j_corr


def cliffs_delta(group_a: list[float], group_b: list[float]) -> float:
    a = np.asarray(group_a, dtype=float)
    b = np.asarray(group_b, dtype=float)
    if a.size == 0 or b.size == 0:
        raise EpistemicInvariantError("cliffs_delta requires non-empty groups.")
    diff_mat = a[:, None] - b[None, :]
    gt = int(np.sum(diff_mat > 0.0))
    lt = int(np.sum(diff_mat < 0.0))
    return (gt - lt) / float(a.size * b.size)
