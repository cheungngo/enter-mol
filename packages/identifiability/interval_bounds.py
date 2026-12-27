"""Interval- and Censoring-Aware Identifiability Bounds (EMOL04vB, Sections 5 & 9).

Computes guaranteed worst-case and L2 lower bounds on observational fibres when outcomes are
intervals or one-sided censored measurements rather than exact scalars.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Hashable

from entermol.core.measurement import Observation, ObservationKind
from entermol.core.schemas.lifted import EpistemicInvariantError


def _obs_to_interval(obs: Observation) -> tuple[float, float] | None:
    if obs.kind in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE):
        return None
    lo = obs.lower if obs.lower is not None else -math.inf
    hi = obs.upper if obs.upper is not None else math.inf
    return (lo, hi)


def _optimal_fibre_interval_sse(intervals: list[tuple[float, float]]) -> float:
    """Exact minimum sum_{i} dist(mu, [L_i, U_i])^2 over mu in R via piecewise quadratic breakpoints."""
    finite_pts = [b for lo, hi in intervals for b in (lo, hi) if math.isfinite(b)]
    if not finite_pts:
        return 0.0
    # Objective f(mu) = sum_{L_i > mu} (L_i - mu)^2 + sum_{U_i < mu} (mu - U_i)^2 is strictly convex piecewise quadratic.
    candidates = sorted(set(finite_pts))
    # Also evaluate stationary points between consecutive sorted endpoints
    eval_points = list(candidates)
    for idx in range(len(candidates) - 1):
        mid = 0.5 * (candidates[idx] + candidates[idx + 1])
        active_vals = [lo for lo, _ in intervals if lo > mid] + [hi for _, hi in intervals if hi < mid]
        if active_vals:
            mu_star = sum(active_vals) / len(active_vals)
            eval_points.append(mu_star)

    def _sse(mu: float) -> float:
        s = 0.0
        for lo, hi in intervals:
            if mu < lo:
                s += (lo - mu) ** 2
            elif mu > hi:
                s += (mu - hi) ** 2
        return s

    return min(_sse(mu) for mu in eval_points)


def audit_interval_fibres(records: list[tuple[Hashable, Observation]]) -> dict[str, object]:
    """Compute certified collision bounds respecting interval uncertainty and one-sided censoring."""
    grouped: dict[Hashable, list[tuple[float, float]]] = defaultdict(list)
    excluded = 0
    evaluated = 0

    for key, obs in records:
        if key is None:
            raise EpistemicInvariantError("Missing representation key in audit_interval_fibres.")
        iv = _obs_to_interval(obs)
        if iv is None:
            excluded += 1
            continue
        grouped[key].append(iv)
        evaluated += 1

    if evaluated == 0:
        raise EpistemicInvariantError("No available observations in audit_interval_fibres.")

    certified_conflicting = 0
    max_cert_minimax = 0.0
    total_cert_sse = 0.0

    for ivs in grouped.values():
        if len(ivs) < 2:
            continue
        max_lo = max(lo for lo, _ in ivs)
        min_hi = min(hi for _, hi in ivs)
        sep = max(0.0, max_lo - min_hi)
        if sep > 0.0:
            certified_conflicting += 1
            max_cert_minimax = max(max_cert_minimax, 0.5 * sep)
            total_cert_sse += _optimal_fibre_interval_sse(ivs)

    return {
        "evaluated_observations": evaluated,
        "excluded_missing_or_incompatible": excluded,
        "unique_fibres": len(grouped),
        "certified_conflicting_fibres": certified_conflicting,
        "certified_minimax_absolute_bound": round(max_cert_minimax, 6),
        "certified_rmse_lower_bound": round(math.sqrt(total_cert_sse / evaluated), 6),
        "population_guarantee": False,
        "certificate_scope": "INTERVAL_AND_CENSORING_CERTIFIED_SAMPLE_BOUND",
    }
