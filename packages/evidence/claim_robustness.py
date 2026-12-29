"""`NEW-24` (`ALG-SCRF-1`) — Scientific Claim Robustness Frontier (`Math08-A`, `Em07-B`, `SEP-128`).

Quantifies the minimum input perturbation norm rho(x) = inf { ||Delta|| : g(x + Delta) < 0 } needed to
overturn a scientific claim criterion g(x) >= 0:
- Exact dual-norm formula rho(x) = (a^T x - b) / ||a||_* for linear threshold claims g(x) = a^T x - b.
- Certified lower bound rho(x) >= g(x) / L for nonlinear criteria with an independently verified Lipschitz constant L.
- Explicit `UNEVALUATED` radius when regularity is unverified.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def _dual_norm(vec: np.ndarray, primal_norm: str) -> float:
    if primal_norm == "l2":
        return float(np.linalg.norm(vec, ord=2))
    if primal_norm == "l1":
        # Dual of L1 is L_inf
        return float(np.max(np.abs(vec)))
    if primal_norm == "linf":
        # Dual of L_inf is L1
        return float(np.sum(np.abs(vec)))
    raise EpistemicInvariantError("perturbation_norm must be 'l2', 'l1', or 'linf'.")


def compute_claim_robustness_frontier(
    point_x: list[float] | np.ndarray,
    perturbation_norm: str = "l2",
    linear_weights_a: list[float] | np.ndarray | None = None,
    linear_threshold_b: float = 0.0,
    nonlinear_margin_value: float | None = None,
    verified_lipschitz_constant: float | None = None,
) -> dict[str, object]:
    """Compute exact linear dual-norm or certified Lipschitz perturbation radius before a scientific verdict flips."""
    x = np.asarray(point_x, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise EpistemicInvariantError("point_x must be a non-empty finite 1-D vector.")
    if perturbation_norm not in ("l2", "l1", "linf"):
        raise EpistemicInvariantError("perturbation_norm must be 'l2', 'l1', or 'linf'.")
    if (linear_weights_a is None and nonlinear_margin_value is None) or (
        linear_weights_a is not None and nonlinear_margin_value is not None
    ):
        raise EpistemicInvariantError("Supply exactly one of linear_weights_a or nonlinear_margin_value.")

    norm_label = perturbation_norm.upper()

    if linear_weights_a is not None:
        a = np.asarray(linear_weights_a, dtype=np.float64)
        if a.shape != x.shape or not np.isfinite(a).all() or not math.isfinite(linear_threshold_b):
            raise EpistemicInvariantError("linear_weights_a must match point_x shape and be finite.")
        d_norm = _dual_norm(a, perturbation_norm)
        if d_norm <= 1e-15:
            raise EpistemicInvariantError("Degenerate zero linear_weights_a vector.")
        margin = float(np.dot(a, x)) - float(linear_threshold_b)
        supported = margin >= 0.0
        radius: float | None = max(0.0, margin / d_norm) if supported else 0.0
        return {
            "algorithm_id": "ALG-SCRF-1",
            "criterion_type": "EXACT_LINEAR_THRESHOLD",
            "nominal_verdict": "SUPPORTED" if supported else "UNSUPPORTED",
            "certified_margin": margin,
            "perturbation_radius": radius,
            "perturbation_norm": norm_label,
            "exact_radius": True,
            "regularity_verified": True,
            "population_guarantee": False,
            "source_sheets": ["Math08-A", "Em07-B"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-128"],
            "bar_increment": 0,
        }

    margin_nl = float(nonlinear_margin_value)  # type: ignore[arg-type]
    if not math.isfinite(margin_nl):
        raise EpistemicInvariantError("nonlinear_margin_value must be finite.")
    supported_nl = margin_nl >= 0.0

    if verified_lipschitz_constant is None:
        return {
            "algorithm_id": "ALG-SCRF-1",
            "criterion_type": "NONLINEAR_UNVERIFIED_REGULARITY",
            "nominal_verdict": "SUPPORTED" if supported_nl else "UNSUPPORTED",
            "certified_margin": margin_nl,
            "perturbation_radius": None,
            "perturbation_norm": norm_label,
            "exact_radius": False,
            "regularity_verified": False,
            "population_guarantee": False,
            "scientific_status": "UNEVALUATED",
            "source_sheets": ["Math08-A", "Em07-B"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-128"],
            "bar_increment": 0,
        }

    lip = float(verified_lipschitz_constant)
    if not math.isfinite(lip) or lip <= 0.0:
        raise EpistemicInvariantError("verified_lipschitz_constant must be finite and > 0.")
    rad_nl = max(0.0, margin_nl / lip) if supported_nl else 0.0

    return {
        "algorithm_id": "ALG-SCRF-1",
        "criterion_type": "NONLINEAR_LIPSCHITZ_LOWER_BOUND",
        "nominal_verdict": "SUPPORTED" if supported_nl else "UNSUPPORTED",
        "certified_margin": margin_nl,
        "perturbation_radius": rad_nl,
        "perturbation_norm": norm_label,
        "exact_radius": False,
        "regularity_verified": True,
        "population_guarantee": False,
        "scientific_status": "CONDITIONAL",
        "source_sheets": ["Math08-A", "Em07-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-128"],
        "bar_increment": 0,
    }
