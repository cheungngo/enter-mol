"""`NEW-09` (`ALG-DYADIC-SAR-1`) — Dyadic Multiscale Chemical-Space Smoothing Residue & Activity-Cliff
Scaling Auditor (`Em09-A`, `Em09-C`, `Dual-Ledger-Smoothing-Residue-A`, `Math05-A`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_dyadic_multiscale_sar_smoothing(
    distance_matrix: list[list[float]] | np.ndarray,
    potencies: list[float],
    base_radius_r0: float = 0.05,
    n_dyadic_scales: int = 5,
) -> dict[str, object]:
    """Evaluate multiscale local neighborhood averages across dyadic radii r_k = r_0 * 2^k and estimate scaling."""
    d_mat = np.asarray(distance_matrix, dtype=np.float64)
    y = np.asarray(potencies, dtype=np.float64)
    if d_mat.ndim != 2 or d_mat.shape[0] != d_mat.shape[1] or y.ndim != 1 or d_mat.shape[0] != y.size or y.size < 3:
        raise EpistemicInvariantError("Requires matched (N >= 3, N) distance_matrix and potencies.")
    if not (np.isfinite(d_mat).all() and np.isfinite(y).all()) or np.any(d_mat < 0.0):
        raise EpistemicInvariantError("Distances and potencies must be finite (distances >= 0).")
    if not math.isfinite(base_radius_r0) or base_radius_r0 <= 0.0:
        raise EpistemicInvariantError("base_radius_r0 must be finite and > 0.")
    if isinstance(n_dyadic_scales, bool) or n_dyadic_scales < 3:
        raise EpistemicInvariantError("n_dyadic_scales must be an integer >= 3.")

    radii = [float(base_radius_r0) * (2.0 ** k) for k in range(n_dyadic_scales)]
    smoothed_levels: list[np.ndarray] = []
    for rk in radii:
        mask = d_mat <= rk
        # Diagonal is distance 0 <= rk so row count >= 1 is guaranteed
        counts = np.maximum(1.0, np.sum(mask, axis=1).astype(np.float64))
        avg_k = (mask.astype(np.float64) @ y) / counts
        smoothed_levels.append(avg_k)

    increments: list[float] = []
    max_cliff_gradients: list[float] = []
    for k in range(n_dyadic_scales - 1):
        diff_k = smoothed_levels[k + 1] - smoothed_levels[k]
        rms_inc = float(np.sqrt(np.mean(diff_k * diff_k)))
        increments.append(rms_inc)
        max_cliff_gradients.append(float(np.max(np.abs(diff_k))) / radii[k])

    # Fit log2(delta_k) vs k across positive increments to diagnose Cauchy decay vs cliff persistence
    valid_pts = [(float(k), math.log2(inc)) for k, inc in enumerate(increments) if inc > 1e-14]
    if len(valid_pts) >= 2:
        ks = np.array([p[0] for p in valid_pts], dtype=np.float64)
        lgs = np.array([p[1] for p in valid_pts], dtype=np.float64)
        slope = float(np.cov(ks, lgs, bias=True)[0, 1] / max(float(np.var(ks)), 1e-12))
    else:
        slope = 0.0

    fine_to_coarse_monotone_decay = all(
        increments[idx] <= increments[idx + 1] + 1e-12 for idx in range(len(increments) - 1)
    )
    # Off-diagonal SALI-style singular cliff ratio max_{i != j} |y_i - y_j| / max(d_{ij}, r_0)
    n = int(y.size)
    max_local_slope = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            max_local_slope = max(max_local_slope, abs(float(y[i] - y[j])) / max(float(d_mat[i, j]), base_radius_r0))

    return {
        "algorithm_id": "ALG-DYADIC-SAR-1",
        "n_molecules": n,
        "dyadic_radii": radii,
        "multiscale_l2_increments": increments,
        "dyadic_log2_scaling_slope": slope,
        "max_scale_normalized_cliff_gradients": max_cliff_gradients,
        "max_pairwise_regularized_slope": max_local_slope,
        "fine_scale_variation_vanishes": increments[0] <= 1e-6,
        "smooth_holder_regime_indicated": fine_to_coarse_monotone_decay and (slope > 0.0),
        "source_sheets": ["Em09-A", "Em09-C", "Dual-Ledger-Smoothing-Residue-A", "Math05-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }
