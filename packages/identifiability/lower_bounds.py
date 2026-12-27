"""Minimax ambiguity lower bounds (EQ-0104) and interval-certified target separation (EQ-0105)."""
from __future__ import annotations

import math
from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_minimax_ambiguity_lower_bound(fibre_diameter: float) -> float:
    """EQ-0104: For any deterministic estimator g(o), sup_{x in F_o} |g(o) - f(x)| >= D_f(o) / 2."""
    if not math.isfinite(fibre_diameter) or fibre_diameter < 0.0:
        raise EpistemicInvariantError(f"Fibre diameter must be finite and >= 0, got {fibre_diameter!r}")
    return fibre_diameter / 2.0


def compute_interval_certified_separation(intervals: list[tuple[float, float]]) -> float:
    """EQ-0105: Conservative interval-certified separation D_cert = max(0, max_i l_i - min_i u_i).

    Prevents declaring a representation collision solely due to overlapping measurement uncertainty intervals.
    """
    if len(intervals) < 2:
        return 0.0
    lowers: list[float] = []
    uppers: list[float] = []
    for lo, hi in intervals:
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise EpistemicInvariantError(f"Invalid measurement interval [{lo}, {hi}]")
        lowers.append(lo)
        uppers.append(hi)
    return max(0.0, max(lowers) - min(uppers))
