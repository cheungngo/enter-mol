"""Split Conformal Regression & Classification Prediction Sets with Informativeness Accounting (Section 7)."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.statistics.uncertainty import wilson_proportion_interval


def finite_sample_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = int(scores.size)
    if n < 1 or not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("Requires n >= 1 and alpha in (0, 1).")
    level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / float(n))
    sorted_s = np.sort(scores)
    idx = min(max(int(math.ceil(level * n)) - 1, 0), n - 1)
    return float(sorted_s[idx])


def audit_conformal_regression(
    cal_y_true: list[float],
    cal_y_pred: list[float],
    eval_y_true: list[float],
    eval_y_pred: list[float],
    alpha: float = 0.10,
    max_informative_width: float | None = None,
    tolerance: float = 0.03,
) -> dict[str, object]:
    """Evaluate split-conformal prediction intervals, coverage deficit, and uninformative-width inflation."""
    cy = np.asarray(cal_y_true, dtype=float)
    cp = np.asarray(cal_y_pred, dtype=float)
    ey = np.asarray(eval_y_true, dtype=float)
    ep = np.asarray(eval_y_pred, dtype=float)
    if cy.shape != cp.shape or ey.shape != ep.shape or cy.size < 5 or ey.size < 1:
        raise EpistemicInvariantError("Invalid calibration/evaluation arrays in audit_conformal_regression.")

    q_hat = finite_sample_conformal_quantile(np.abs(cy - cp), alpha=alpha)
    lowers = ep - q_hat
    uppers = ep + q_hat
    covered = (ey >= lowers) & (ey <= uppers)
    hits = int(np.sum(covered))
    obs_cov = hits / float(ey.size)
    nominal = 1.0 - alpha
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
        "nominal_coverage": round(nominal, 6),
        "observed_coverage": round(obs_cov, 6),
        "observed_coverage_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "coverage_deficit": round(deficit, 6),
        "half_width_q_hat": round(q_hat, 6),
        "interval_width": round(width, 6),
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
    cp = np.asarray(cal_prob_pos, dtype=float)
    ey = np.asarray(eval_y_true, dtype=int)
    ep = np.asarray(eval_prob_pos, dtype=float)
    if cy.shape != cp.shape or ey.shape != ep.shape:
        raise EpistemicInvariantError("Mismatched arrays in audit_class_conditional_conformal_sets.")
    if not (np.any(cy == 0) and np.any(cy == 1)):
        raise EpistemicInvariantError("Class-conditional conformal requires calibration examples from both classes 0 and 1.")

    # Nonconformity score s(x, y) = 1 - p_hat(y | x)
    q0 = finite_sample_conformal_quantile(1.0 - (1.0 - cp[cy == 0]), alpha=alpha)
    q1 = finite_sample_conformal_quantile(1.0 - cp[cy == 1], alpha=alpha)

    inc0 = ep <= q0          # 1 - (1 - ep) <= q0  <=>  ep <= q0
    inc1 = (1.0 - ep) <= q1  # 1 - ep <= q1

    set_sizes = inc0.astype(int) + inc1.astype(int)
    covered = np.where(ey == 1, inc1, inc0)

    empty_count = int(np.sum(set_sizes == 0))
    both_count = int(np.sum(set_sizes == 2))
    obs_cov = float(np.mean(covered))

    class_cov: dict[str, float | None] = {}
    for cls_val in (0, 1):
        mask = ey == cls_val
        class_cov[str(cls_val)] = round(float(np.mean(covered[mask])), 6) if np.any(mask) else None

    return {
        "method": "mondrian_class_conditional_conformal",
        "nominal_coverage": round(1.0 - alpha, 6),
        "observed_coverage": round(obs_cov, 6),
        "class_conditional_coverage": class_cov,
        "coverage_deficit": round(max(0.0, (1.0 - alpha) - obs_cov), 6),
        "mean_prediction_set_size": round(float(np.mean(set_sizes)), 6),
        "empty_set_count": empty_count,
        "uninformative_both_class_count": both_count,
        "applicable_rules": ["SEP-050", "SEP-051", "SEP-052"],
    }
