"""Probability calibration (ECE, Brier) and finite-sample split-conformal prediction intervals."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def expected_calibration_error(y_true: list[int], y_prob: list[float], n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if yt.size == 0 or yt.shape != yp.shape:
        raise EpistemicInvariantError("Non-empty matched arrays required for ECE.")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(yt.size)
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (yp >= lo) & (yp <= hi if b_idx == n_bins - 1 else yp < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(yt[mask].mean())
            conf = float(yp[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return round(ece, 5)


def brier_decomposition(y_true: list[int], y_prob: list[float]) -> dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    brier = float(np.mean((yp - yt) ** 2))
    base_rate = float(yt.mean())
    uncertainty = base_rate * (1.0 - base_rate)
    return {
        "brier_score": round(brier, 5),
        "base_rate_uncertainty": round(uncertainty, 5),
        "ece_10bin": expected_calibration_error(y_true, y_prob, n_bins=10),
    }


def split_conformal_intervals(
    cal_y_true: list[float],
    cal_y_pred: list[float],
    test_y_pred: list[float],
    alpha: float = 0.10,
) -> dict[str, object]:
    """Distribution-free split-conformal intervals with finite-sample coverage >= 1 - alpha."""
    if len(cal_y_true) != len(cal_y_pred) or len(cal_y_true) < 4:
        raise EpistemicInvariantError("Need >= 4 calibration points for split conformal intervals.")
    if not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("alpha must lie in (0, 1).")
    residuals = np.abs(np.asarray(cal_y_true, dtype=float) - np.asarray(cal_y_pred, dtype=float))
    n = len(residuals)
    q_level = min(math.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
    q_hat = float(np.quantile(residuals, q_level, method="higher"))
    intervals = [
        {"pred": round(float(p), 4), "lower": round(float(p - q_hat), 4), "upper": round(float(p + q_hat), 4)}
        for p in test_y_pred
    ]
    return {
        "nominal_coverage": round(1.0 - alpha, 3),
        "calibration_n": n,
        "conformal_half_width": round(q_hat, 4),
        "intervals": intervals,
    }
