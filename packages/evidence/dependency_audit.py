"""Correlated Effective Evidence Size n_eff = (sum w)^2 / (w^T R w) and Anti-Multiplication Auditor
(Sections 12.2 & 12.3, SEP-036 & SEP-061)."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_correlated_effective_evidence(
    weights: list[float],
    correlation_matrix: list[list[float]] | None = None,
    sensitivity_rho_bounds: tuple[float, float] = (0.0, 0.75),
) -> dict[str, object]:
    """Compute Section 12.2 n_eff = (sum_i w_i)^2 / (w^T R w) without fabricating correlations when R is unknown."""
    w = np.asarray(weights, dtype=float)
    n = int(w.size)
    if n < 1 or not np.isfinite(w).all() or np.any(w <= 0.0):
        raise EpistemicInvariantError("Weights must be finite and strictly positive.")

    sum_w_sq = float(np.sum(w)) ** 2

    if correlation_matrix is None:
        rho_lo, rho_hi = sensitivity_rho_bounds
        if not (0.0 <= rho_lo <= rho_hi <= 1.0):
            raise EpistemicInvariantError("Invalid sensitivity_rho_bounds.")
        r_lo = (1.0 - rho_lo) * np.eye(n) + rho_lo * np.ones((n, n))
        r_hi = (1.0 - rho_hi) * np.eye(n) + rho_hi * np.ones((n, n))
        neff_upper = sum_w_sq / float(w @ r_lo @ w)
        neff_lower = sum_w_sq / float(w @ r_hi @ w)
        return {
            "status": "DEPENDENCE_UNRESOLVED_SENSITIVITY_RANGE",
            "n_nominal": n,
            "n_eff_point": None,
            "n_eff_sensitivity_range": [round(neff_lower, 6), round(neff_upper, 6)],
            "assumed_rho_bounds": [rho_lo, rho_hi],
            "applicable_rules": ["SEP-036", "SEP-061"],
        }

    rmat = np.asarray(correlation_matrix, dtype=float)
    if rmat.shape != (n, n) or not np.isfinite(rmat).all():
        raise EpistemicInvariantError("correlation_matrix must have shape (n, n) and finite entries.")
    if not np.allclose(rmat, rmat.T, atol=1e-7) or not np.allclose(np.diag(rmat), 1.0, atol=1e-7):
        raise EpistemicInvariantError("correlation_matrix must be symmetric with unit diagonal.")
    eigvals = np.linalg.eigvalsh(rmat)
    if float(np.min(eigvals)) < -1e-7:
        raise EpistemicInvariantError("correlation_matrix must be positive semidefinite.")

    denom = float(w @ rmat @ w)
    if denom <= 0.0:
        raise EpistemicInvariantError("Degenerate w^T R w <= 0.")
    n_eff = sum_w_sq / denom
    return {
        "status": "ESTIMATED_FROM_CORRELATION_MATRIX",
        "n_nominal": n,
        "n_eff_point": round(n_eff, 6),
        "n_eff_sensitivity_range": None,
        "applicable_rules": ["SEP-036", "SEP-061"],
    }


def audit_study_evidence_multiplication(
    study_to_dataset_families: dict[str, set[str]],
    study_to_checkpoint_families: dict[str, set[str]] | None = None,
) -> dict[str, object]:
    """Section 12.3 anti-multiplication report distinguishing 3 analyses on 1 dataset from 3 independent replications."""
    if not study_to_dataset_families:
        raise EpistemicInvariantError("study_to_dataset_families cannot be empty.")

    ckpt_map = study_to_checkpoint_families or {}
    studies = sorted(study_to_dataset_families.keys())
    all_datasets = set().union(*study_to_dataset_families.values())

    # Greedy maximum independent set of studies sharing neither dataset family nor checkpoint family
    independent_kept: list[str] = []
    used_ds: set[str] = set()
    used_ck: set[str] = set()
    for s in studies:
        ds_s = study_to_dataset_families[s]
        ck_s = ckpt_map.get(s, set())
        if not (ds_s & used_ds) and not (ck_s & used_ck):
            independent_kept.append(s)
            used_ds |= ds_s
            used_ck |= ck_s

    independent_replications = max(0, len(independent_kept) - 1)
    shared = len(independent_kept) < len(studies)

    return {
        "supporting_analyses": len(studies),
        "distinct_dataset_families": len(all_datasets),
        "maximal_mutually_disjoint_studies": len(independent_kept),
        "independent_replications": independent_replications,
        "shared_lineage": shared,
        "applicable_rules": ["SEP-036", "SEP-061"],
    }
