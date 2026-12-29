"""Split Conformal Regression & Classification Prediction Sets with Exact Order-Statistic Feasibility
(`ALG-CAL-3`, `UPG-05`, `UPG-15`, `SEP-050`..`SEP-052`, `SEP-105`).
"""
from __future__ import annotations

from fractions import Fraction
import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.statistics.uncertainty import wilson_proportion_interval


def conformal_quantile_certificate(
    scores: list[float] | np.ndarray,
    alpha: float,
) -> dict[str, object]:
    """`UPG-15` / `Oai265-B`: Exact Fraction-boundary finite-sample conformal order-statistic certificate.

    Order-statistic index is k = ceil((n + 1)(1 - alpha)).
    When k > n (i.e. n < ceil(1 / alpha) - 1), no finite empirical order statistic achieves 1 - alpha
    coverage without returning the trivial (-inf, +inf) uninformative set.
    """
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise EpistemicInvariantError("Calibration scores must be a non-empty 1-D array.")
    if not np.isfinite(s).all():
        raise EpistemicInvariantError("Calibration scores must be finite.")
    if isinstance(alpha, bool) or not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("alpha must lie strictly in (0, 1).")

    n = int(s.size)
    a = Fraction(str(alpha))
    k = int(math.ceil((n + 1) * (1 - a)))

    if k > n:
        return {
            "status": "INSUFFICIENT_FINITE_QUANTILE",
            "n_calibration": n,
            "required_rank": k,
            "minimum_required_calibration_size": int(math.ceil(1 / a)) - 1,
            "quantile": None,
            "prediction_set": "UNINFORMATIVE",
            "finite_quantile_available": False,
            "exchangeability_required": True,
            "exchangeability_verified": False,
            "applicable_rules": ["SEP-050", "SEP-105"],
            "bar_increment": 0,
        }

    q = float(np.partition(s, k - 1)[k - 1])
    return {
        "status": "FINITE_QUANTILE_AVAILABLE",
        "n_calibration": n,
        "required_rank": k,
        "minimum_required_calibration_size": int(math.ceil(1 / a)) - 1,
        "quantile": q,
        "prediction_set": "BOUNDED_EMPIRICAL_QUANTILE",
        "finite_quantile_available": True,
        "exchangeability_required": True,
        "exchangeability_verified": False,
        "applicable_rules": ["SEP-050"],
        "bar_increment": 0,
    }


def finite_sample_conformal_quantile(
    scores: np.ndarray | list[float],
    alpha: float,
    strict_finite: bool = False,
) -> float:
    """Compute exact order statistic s_(ceil((n+1)(1-alpha))); returns +inf (or raises if strict_finite) when k > n."""
    cert = conformal_quantile_certificate(scores, alpha)
    if not bool(cert["finite_quantile_available"]):
        if strict_finite:
            raise EpistemicInvariantError(
                f"Insufficient calibration size n={cert['n_calibration']} for alpha={alpha} "
                f"(requires rank k={cert['required_rank']} <= n; SEP-105)."
            )
        return math.inf
    return float(cert["quantile"])  # type: ignore[arg-type]


def audit_conformal_regression(
    cal_y_true: list[float],
    cal_y_pred: list[float],
    eval_y_true: list[float],
    eval_y_pred: list[float],
    alpha: float = 0.10,
    max_informative_width: float | None = None,
    tolerance: float = 0.03,
) -> dict[str, object]:
    """Evaluate split-conformal prediction intervals, order-statistic feasibility, and coverage deficit."""
    cy = np.asarray(cal_y_true, dtype=np.float64)
    cp = np.asarray(cal_y_pred, dtype=np.float64)
    ey = np.asarray(eval_y_true, dtype=np.float64)
    ep = np.asarray(eval_y_pred, dtype=np.float64)
    if cy.shape != cp.shape or ey.shape != ep.shape or cy.size < 1 or ey.size < 1:
        raise EpistemicInvariantError("Invalid calibration/evaluation arrays in audit_conformal_regression.")

    q_cert = conformal_quantile_certificate(np.abs(cy - cp), alpha=alpha)
    nominal = 1.0 - alpha
    if not bool(q_cert["finite_quantile_available"]):
        return {
            "method": "standard_split_conformal_regression",
            "n_calibration": int(cy.size),
            "n_evaluation": int(ey.size),
            "nominal_coverage": nominal,
            "observed_coverage": 1.0,
            "observed_coverage_ci95": [1.0, 1.0],
            "coverage_deficit": 0.0,
            "half_width_q_hat": None,
            "interval_width": None,
            "finite_quantile_available": False,
            "required_rank": q_cert["required_rank"],
            "empty_set_count": 0,
            "uninformative_set_count": int(ey.size),
            "status": "INSUFFICIENT_FINITE_QUANTILE",
            "formal_guarantee": "EXCHANGEABILITY_REQUIRED",
            "applicable_rules": ["SEP-050", "SEP-051", "SEP-052", "SEP-105"],
        }

    q_hat = float(q_cert["quantile"])  # type: ignore[arg-type]
    lowers = ep - q_hat
    uppers = ep + q_hat
    covered = (ey >= lowers) & (ey <= uppers)
    hits = int(np.sum(covered))
    obs_cov = hits / float(ey.size)
    deficit = max(0.0, nominal - obs_cov)
    ci_lo, ci_hi = wilson_proportion_interval(hits, int(ey.size))

    width = 2.0 * q_hat
    cal_span = max(float(np.max(cy) - np.min(cy)), 1e-9)
    eff_max_width = max_informative_width if max_informative_width is not None else (1.5 * cal_span)
    uninformative_count = int(ey.size) if width >= eff_max_width else 0

    if cy.size < 30:
        status = "UNDERPOWERED_CALIBRATION_COHORT"
    elif deficit > tolerance:
        status = "FAILED_EMPIRICAL_COVERAGE"
    elif uninformative_count > 0:
        status = "UNINFORMATIVE_WIDE_INTERVALS"
    else:
        status = "CALIBRATED_WITHIN_TOLERANCE"

    return {
        "method": "standard_split_conformal_regression",
        "n_calibration": int(cy.size),
        "n_evaluation": int(ey.size),
        "nominal_coverage": nominal,
        "observed_coverage": obs_cov,
        "observed_coverage_ci95": [ci_lo, ci_hi],
        "coverage_deficit": deficit,
        "half_width_q_hat": q_hat,
        "interval_width": width,
        "finite_quantile_available": True,
        "required_rank": q_cert["required_rank"],
        "empty_set_count": 0,
        "uninformative_set_count": uninformative_count,
        "status": status,
        "formal_guarantee": "EXCHANGEABILITY_REQUIRED",
        "applicable_rules": ["SEP-050", "SEP-051", "SEP-052"],
    }


def audit_class_conditional_conformal_sets(
    cal_y_true: list[int],
    cal_prob_pos: list[float],
    eval_y_true: list[int],
    eval_prob_pos: list[float],
    alpha: float = 0.10,
) -> dict[str, object]:
    """Mondrian class-conditional binary conformal prediction sets preventing minority-class undercoverage."""
    cy = np.asarray(cal_y_true, dtype=int)
    cp = np.asarray(cal_prob_pos, dtype=np.float64)
    ey = np.asarray(eval_y_true, dtype=int)
    ep = np.asarray(eval_prob_pos, dtype=np.float64)
    if cy.shape != cp.shape or ey.shape != ep.shape:
        raise EpistemicInvariantError("Mismatched arrays in audit_class_conditional_conformal_sets.")
    if not (np.any(cy == 0) and np.any(cy == 1)):
        raise EpistemicInvariantError("Class-conditional conformal requires calibration examples from both classes 0 and 1.")

    q0 = finite_sample_conformal_quantile(1.0 - (1.0 - cp[cy == 0]), alpha=alpha)
    q1 = finite_sample_conformal_quantile(1.0 - cp[cy == 1], alpha=alpha)

    inc0 = ep <= q0
    inc1 = (1.0 - ep) <= q1

    set_sizes = inc0.astype(int) + inc1.astype(int)
    covered = np.where(ey == 1, inc1, inc0)

    empty_count = int(np.sum(set_sizes == 0))
    both_count = int(np.sum(set_sizes == 2))
    obs_cov = float(np.mean(covered))

    class_cov: dict[str, float | None] = {}
    for cls_val in (0, 1):
        mask = ey == cls_val
        class_cov[str(cls_val)] = float(np.mean(covered[mask])) if np.any(mask) else None

    return {
        "method": "mondrian_class_conditional_conformal",
        "nominal_coverage": 1.0 - alpha,
        "observed_coverage": obs_cov,
        "class_conditional_coverage": class_cov,
        "coverage_deficit": max(0.0, (1.0 - alpha) - obs_cov),
        "mean_prediction_set_size": float(np.mean(set_sizes)),
        "empty_set_count": empty_count,
        "uninformative_both_class_count": both_count,
        "finite_quantiles_available": math.isfinite(q0) and math.isfinite(q1),
        "applicable_rules": ["SEP-050", "SEP-051", "SEP-052"],
    }
