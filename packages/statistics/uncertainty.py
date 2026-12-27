"""Binomial Wilson Score Intervals & Kish Effective Sample Size Diagnostics."""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import norm

from entermol.core.schemas.lifted import EpistemicInvariantError


def wilson_proportion_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    if total <= 0 or successes < 0 or successes > total or not (0.0 < confidence < 1.0):
        raise EpistemicInvariantError("Invalid arguments in wilson_proportion_interval.")
    z = float(norm.ppf(0.5 + 0.5 * confidence))
    phat = successes / float(total)
    z2_n = (z * z) / float(total)
    denom = 1.0 + z2_n
    center = (phat + 0.5 * z2_n) / denom
    half = (z * math.sqrt((phat * (1.0 - phat) + 0.25 * z2_n) / float(total))) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def kish_effective_sample_size(weights: list[float]) -> float:
    w = np.asarray(weights, dtype=float)
    if w.size == 0 or not np.isfinite(w).all() or np.any(w < 0.0):
        raise EpistemicInvariantError("Weights must be non-empty, finite, and non-negative.")
    sum_w = float(np.sum(w))
    if sum_w <= 0.0:
        return 0.0
    sum_w2 = float(np.sum(w * w))
    return (sum_w * sum_w) / sum_w2
