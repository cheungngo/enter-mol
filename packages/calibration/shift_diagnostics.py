"""Distribution-overlap and calibration covariate-shift diagnostics."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def diagnose_support_overlap(
    cal_features: np.ndarray,
    eval_features: np.ndarray,
    quantile_cutoff: float = 0.95,
) -> dict[str, object]:
    """Compare nearest-neighbor distances in calibration support against evaluation query distances."""
    cal = np.asarray(cal_features, dtype=float)
    ev = np.asarray(eval_features, dtype=float)
    if cal.ndim == 1:
        cal = cal[:, None]
    if ev.ndim == 1:
        ev = ev[:, None]
    if cal.shape[0] < 3 or ev.shape[0] < 1 or cal.shape[1] != ev.shape[1]:
        raise EpistemicInvariantError("diagnose_support_overlap requires >=3 cal points and matched feature dimensions.")

    cal_dmat = np.linalg.norm(cal[:, None, :] - cal[None, :, :], axis=-1)
    np.fill_diagonal(cal_dmat, np.inf)
    cal_nn = np.min(cal_dmat, axis=1)
    support_radius = float(np.quantile(cal_nn, quantile_cutoff))

    ev_dmat = np.linalg.norm(ev[:, None, :] - cal[None, :, :], axis=-1)
    ev_nn = np.min(ev_dmat, axis=1)
    out_of_support_frac = float(np.mean(ev_nn > max(support_radius * 1.5, 1e-9)))

    regime = (
        "OUT_OF_SUPPORT"
        if out_of_support_frac >= 0.30
        else ("COVARIATE_SHIFT" if out_of_support_frac >= 0.10 else "IN_DISTRIBUTION")
    )
    return {
        "calibration_support_radius_q95": round(support_radius, 6),
        "eval_median_nn_distance": round(float(np.median(ev_nn)), 6),
        "out_of_support_fraction": round(out_of_support_frac, 6),
        "shift_regime": regime,
        "exchangeability_plausible": regime == "IN_DISTRIBUTION",
    }
