"""`NEW-14` (`ALG-NPTO-1`) — Nuisance-Projected Target Observability (`Em13-A@2#thm:dark-v2`,
`SEP-107`, `SEP-121`, `SEP-123`).

Evaluates linear target observability y = A_t x_t + A_n x_n + e after projecting out unrestricted
nuisance parameters via D = (I - A_n A_n^+) A_t (with optional correlated Gaussian whitening).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_nuisance_observability(
    target_operator: list[list[float]] | np.ndarray,
    nuisance_operator: list[list[float]] | np.ndarray,
    noise_radius: float,
    noise_covariance: list[list[float]] | np.ndarray | None = None,
    relative_tolerance: float = 1e-10,
    absolute_tolerance: float = 1e-12,
) -> dict[str, object]:
    """Numerical observability of a linear target after projecting out unrestricted nuisance parameters."""
    a = np.asarray(target_operator, dtype=np.float64)
    b = np.asarray(nuisance_operator, dtype=np.float64)

    if a.ndim != 2 or b.ndim != 2:
        raise EpistemicInvariantError("target_operator and nuisance_operator must be 2D matrices.")
    if a.shape[0] != b.shape[0]:
        raise EpistemicInvariantError("Observation row dimensions disagree between target and nuisance operators.")
    if a.shape[0] == 0 or a.shape[1] == 0:
        raise EpistemicInvariantError("target_operator must have positive row and column dimensions.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise EpistemicInvariantError("Operators must be finite.")
    if isinstance(noise_radius, bool) or not math.isfinite(noise_radius) or noise_radius < 0.0:
        raise EpistemicInvariantError("noise_radius must be finite and >= 0.")
    if not (0.0 < relative_tolerance < 1.0):
        raise EpistemicInvariantError("relative_tolerance must lie in (0, 1).")
    if not math.isfinite(absolute_tolerance) or absolute_tolerance < 0.0:
        raise EpistemicInvariantError("absolute_tolerance must be finite and >= 0.")

    if noise_covariance is not None:
        cov = np.asarray(noise_covariance, dtype=np.float64)
        m = a.shape[0]
        if cov.shape != (m, m) or not np.isfinite(cov).all() or float(np.max(np.abs(cov - cov.T))) > 1e-8:
            raise EpistemicInvariantError("noise_covariance must be symmetric finite (m, m) matrix.")
        eigvals, eigvecs = np.linalg.eigh(0.5 * (cov + cov.T))
        if float(eigvals[0]) <= 1e-14:
            raise EpistemicInvariantError("noise_covariance must be strictly positive definite for whitening.")
        w_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        a = w_inv_sqrt @ a
        b = w_inv_sqrt @ b

    if b.shape[1] > 0:
        u_n, s_nuisance, _ = np.linalg.svd(b, full_matrices=False)
        tol_nuisance = max(absolute_tolerance, relative_tolerance * float(s_nuisance[0]))
        nuisance_rank = int(np.sum(s_nuisance > tol_nuisance))
        basis = u_n[:, :nuisance_rank]
        projected = a - basis @ (basis.T @ a)
    else:
        nuisance_rank = 0
        projected = a.copy()

    singular_values = np.linalg.svd(projected, compute_uv=False)
    scale = float(np.linalg.norm(a, ord=2))
    tolerance = max(absolute_tolerance, relative_tolerance * scale)

    rank = int(np.sum(singular_values > tolerance))
    target_dimension = int(a.shape[1])
    unresolved = target_dimension - rank
    full_rank = rank == target_dimension

    # Flag threshold-boundary sensitivity when any singular value lies within a decade of `tolerance`
    near_threshold = bool(np.any((singular_values > 0.1 * tolerance) & (singular_values <= 10.0 * tolerance)))

    radius: float | None = None
    if full_rank and singular_values.size >= target_dimension:
        radius = float(noise_radius) / float(singular_values[target_dimension - 1])

    return {
        "algorithm_id": "ALG-NPTO-1",
        "target_dimension": target_dimension,
        "nuisance_dimension": int(b.shape[1]),
        "nuisance_rank": nuisance_rank,
        "projected_numerical_rank": rank,
        "unresolved_dimensions": unresolved,
        "minimum_unrestricted_additional_scalar_probes": unresolved,
        "full_numerical_rank": full_rank,
        "projected_singular_values": singular_values.tolist(),
        "numerical_rank_tolerance": tolerance,
        "near_threshold_rank_warning": near_threshold,
        "conditional_recovery_radius": radius,
        "identifiability_status": "IDENTIFIABLE" if full_rank else "NOT_IDENTIFIABLE",
        "exact_structural_proof": False,
        "source_sheet": "Em13-A",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-107", "SEP-121", "SEP-123"],
        "bar_increment": 0,
    }
