"""Importance-Weighted Covariate-Shift Conformal Prediction with Effective Sample Size Audit (Sections 7.2 & 7.4)."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.statistics.uncertainty import kish_effective_sample_size


def weighted_conformal_predict(
    cal_residuals: list[float],
    cal_importance_weights: list[float],
    test_predictions: list[float],
    test_importance_weights: list[float],
    alpha: float = 0.10,
    min_effective_n: float = 25.0,
) -> dict[str, object]:
    """Compute weighted conformal intervals (Tibshirani et al. 2019) and guard against weight collapse."""
    s = np.abs(np.asarray(cal_residuals, dtype=float))
    w_cal = np.asarray(cal_importance_weights, dtype=float)
    y_hat = np.asarray(test_predictions, dtype=float)
    w_test = np.asarray(test_importance_weights, dtype=float)

    if s.shape != w_cal.shape or y_hat.shape != w_test.shape or s.size < 4 or y_hat.size < 1:
        raise EpistemicInvariantError("Mismatched arrays in weighted_conformal_predict.")
    if np.any(w_cal < 0.0) or np.any(w_test <= 0.0) or float(np.sum(w_cal)) <= 0.0:
        raise EpistemicInvariantError("Importance weights must be positive and non-degenerate.")

    n_eff = kish_effective_sample_size(list(w_cal))
    w_norm = w_cal / float(np.sum(w_cal))
    max_weight_share = float(np.max(w_norm))

    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    w_sorted = w_cal[order]

    intervals: list[dict[str, object]] = []
    sum_w_cal = float(np.sum(w_sorted))
    for pred, wt in zip(y_hat, w_test):
        denom = sum_w_cal + float(wt)
        p_i = w_sorted / denom
        p_inf = float(wt) / denom
        cum_p = np.cumsum(p_i)
        target_q = 1.0 - alpha
        if cum_p[-1] < target_q or (1.0 - p_inf) < target_q:
            # Point mass at +infinity required -> uninformative infinite interval!
            intervals.append({"prediction": round(float(pred), 6), "lower": None, "upper": None, "infinite_set": True})
        else:
            idx = int(np.searchsorted(cum_p, target_q, side="left"))
            q_w = float(s_sorted[min(idx, len(s_sorted) - 1)])
            intervals.append(
                {
                    "prediction": round(float(pred), 6),
                    "lower": round(float(pred - q_w), 6),
                    "upper": round(float(pred + q_w), 6),
                    "infinite_set": False,
                }
            )

    inadequate = (n_eff < min_effective_n) or (max_weight_share > 0.35)
    return {
        "method": "weighted_covariate_shift_conformal",
        "nominal_coverage": round(1.0 - alpha, 6),
        "n_calibration_raw": int(s.size),
        "effective_sample_size_kish": round(n_eff, 4),
        "max_calibration_weight_concentration": round(max_weight_share, 6),
        "calibration_sample_inadequate": inadequate,
        "uninformative_infinite_count": sum(1 for it in intervals if it["infinite_set"]),
        "formal_guarantee": "NOT_ESTABLISHED_UNDER_UNSUPPORTED_SHIFT"
        if inadequate
        else "CONDITIONAL_ON_KNOWN_LIKELIHOOD_RATIO_AND_OVERLAP",
        "intervals": intervals,
    }
