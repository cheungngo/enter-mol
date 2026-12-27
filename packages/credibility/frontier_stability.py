"""Resampled Pareto Frontier Stability P_frontier(x) and Leave-One-Axis-Out Sensitivity (Section 14.3)."""
from __future__ import annotations

import numpy as np

from entermol.credibility.robust_pareto import ParetoCandidate


def _point_pareto_nondominated(points: dict[str, np.ndarray]) -> set[str]:
    ids = list(points.keys())
    nondom: set[str] = set()
    for cid in ids:
        vec = points[cid]
        dominated = False
        for oid in ids:
            if oid == cid:
                continue
            ovec = points[oid]
            if np.all(ovec >= (vec - 1e-12)) and np.any(ovec > (vec + 1e-12)):
                dominated = True
                break
        if not dominated:
            nondom.add(cid)
    return nondom


def estimate_frontier_stability(
    candidates: list[ParetoCandidate],
    n_resamples: int = 500,
    seed: int = 42,
) -> dict[str, object]:
    """Compute P_frontier(x) = (1/B) sum_{b=1}^B 1{x in P_b} over uniform interval realizations."""
    eligible = [c for c in candidates if c.passes_hard_gates()[0]]
    if not eligible:
        return {"eligible_count": 0, "membership_frequency": {}, "interpretable_as_biological_probability": False}

    axes = sorted(eligible[0].axis_intervals.keys())
    rng = np.random.default_rng(seed)
    counts = {c.candidate_id: 0 for c in eligible}

    for _ in range(n_resamples):
        draw_pts: dict[str, np.ndarray] = {}
        for c in eligible:
            vals = [rng.uniform(c.axis_intervals[ax][0], c.axis_intervals[ax][1]) for ax in axes]
            draw_pts[c.candidate_id] = np.asarray(vals, dtype=float)
        front = _point_pareto_nondominated(draw_pts)
        for fid in front:
            counts[fid] += 1

    freqs = {cid: round(cnt / float(n_resamples), 6) for cid, cnt in counts.items()}
    return {
        "eligible_count": len(eligible),
        "n_resamples": n_resamples,
        "seed": seed,
        "membership_frequency": freqs,
        "interpretable_as_biological_probability": False,
        "applicable_rules": ["SEP-060"],
    }
