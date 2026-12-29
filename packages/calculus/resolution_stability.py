"""`NEW-20` (`ALG-RDSS-1`) — Resolution-Dependent Scientific Stability Auditor
(`Em08-B`, `Em11-B`, `SEP-128`, `SEP-129`).

Separates:
1. Scalar value convergence vs first-derivative (force/gradient) vs second-derivative (Hessian/curvature)
   stability (`Em08-B`, `SEP-129` — catching oscillatory perturbations such as n^{-3/2} sin(n x)).
2. Finite-grid agreement vs continuum domain agreement (`Em11-B`, `SEP-128`), extending to the continuum
   only when an independently verified Lipschitz constant L and grid covering radius h are supplied.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_resolution_dependent_stability(
    value_errors: list[float] | np.ndarray,
    value_tolerance: float,
    first_derivative_errors: list[float] | np.ndarray | None = None,
    first_derivative_tolerance: float | None = None,
    second_derivative_errors: list[float] | np.ndarray | None = None,
    second_derivative_tolerance: float | None = None,
    verified_lipschitz_constant: float | None = None,
    grid_covering_radius_h: float | None = None,
) -> dict[str, object]:
    """Audit scalar, gradient, and curvature errors independently and compute continuum extension if regular."""
    v_err = np.abs(np.asarray(value_errors, dtype=np.float64))
    if v_err.ndim != 1 or v_err.size == 0 or not np.isfinite(v_err).all():
        raise EpistemicInvariantError("value_errors must be a non-empty finite 1-D sequence.")
    if not math.isfinite(value_tolerance) or value_tolerance <= 0.0:
        raise EpistemicInvariantError("value_tolerance must be finite and > 0.")

    max_val_err = float(np.max(v_err))
    val_grid_ok = max_val_err <= value_tolerance

    continuum_upper: float | None = None
    continuum_certified = False
    if verified_lipschitz_constant is not None and grid_covering_radius_h is not None:
        lip = float(verified_lipschitz_constant)
        rad_h = float(grid_covering_radius_h)
        if not (math.isfinite(lip) and math.isfinite(rad_h)) or lip < 0.0 or rad_h < 0.0:
            raise EpistemicInvariantError("verified_lipschitz_constant and grid_covering_radius_h must be finite and >= 0.")
        continuum_upper = max_val_err + lip * rad_h
        continuum_certified = continuum_upper <= value_tolerance

    if first_derivative_errors is not None:
        g_err = np.abs(np.asarray(first_derivative_errors, dtype=np.float64))
        if g_err.ndim != 1 or g_err.size == 0 or not np.isfinite(g_err).all():
            raise EpistemicInvariantError("first_derivative_errors must be a non-empty finite 1-D sequence.")
        g_tol = value_tolerance if first_derivative_tolerance is None else float(first_derivative_tolerance)
        if not math.isfinite(g_tol) or g_tol <= 0.0:
            raise EpistemicInvariantError("first_derivative_tolerance must be > 0.")
        max_grad_err: float | None = float(np.max(g_err))
        grad_status = "VERIFIED" if max_grad_err <= g_tol else "CONTRADICTED"
    else:
        max_grad_err = None
        grad_status = "UNEVALUATED"

    if second_derivative_errors is not None:
        h_err = np.abs(np.asarray(second_derivative_errors, dtype=np.float64))
        if h_err.ndim != 1 or h_err.size == 0 or not np.isfinite(h_err).all():
            raise EpistemicInvariantError("second_derivative_errors must be a non-empty finite 1-D sequence.")
        h_tol = value_tolerance if second_derivative_tolerance is None else float(second_derivative_tolerance)
        if not math.isfinite(h_tol) or h_tol <= 0.0:
            raise EpistemicInvariantError("second_derivative_tolerance must be > 0.")
        max_hess_err: float | None = float(np.max(h_err))
        hess_status = "VERIFIED" if max_hess_err <= h_tol else "CONTRADICTED"
    else:
        max_hess_err = None
        hess_status = "UNEVALUATED"

    derivative_instability_detected = val_grid_ok and (
        grad_status == "CONTRADICTED" or hess_status == "CONTRADICTED"
    )

    return {
        "algorithm_id": "ALG-RDSS-1",
        "n_grid_points": int(v_err.size),
        "max_grid_value_error": max_val_err,
        "max_grid_first_derivative_error": max_grad_err,
        "max_grid_second_derivative_error": max_hess_err,
        "continuum_uniform_error_upper_bound": continuum_upper,
        "continuum_agreement_certified": continuum_certified,
        "evaluation_scope": "REGULARITY_CERTIFIED_CONTINUUM" if continuum_upper is not None else "FINITE_EVALUATION_GRID_ONLY",
        "derivative_instability_despite_scalar_accuracy": derivative_instability_detected,
        "stability_levels": {
            "scalar_value": "VERIFIED" if val_grid_ok else "CONTRADICTED",
            "continuum_scalar_value": (
                ("VERIFIED" if continuum_certified else "PARTIAL") if continuum_upper is not None else "UNEVALUATED"
            ),
            "first_derivative": grad_status,
            "second_derivative": hess_status,
            "higher_order_response": "UNEVALUATED",
        },
        "source_sheets": ["Em08-B", "Em11-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-128", "SEP-129"],
        "bar_increment": 0,
    }
