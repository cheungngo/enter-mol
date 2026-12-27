"""Selective Prediction & Risk–Coverage Curve Engine R(tau), A(tau), AURC (Section 7.5)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_risk_coverage_curve(
    losses: list[float],
    uncertainty_scores: list[float],
    coverage_grid: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80, 0.90, 1.00),
) -> dict[str, object]:
    """Evaluate selective risk R(tau) = E[L(Y, Y_hat) | u(X) <= tau] vs random rejection baseline."""
    ell = np.asarray(losses, dtype=float)
    unc = np.asarray(uncertainty_scores, dtype=float)
    if ell.shape != unc.shape or ell.size < 3 or not (np.isfinite(ell).all() and np.isfinite(unc).all()):
        raise EpistemicInvariantError("compute_risk_coverage_curve requires >=3 matched finite losses and uncertainties.")
    if np.any(ell < 0.0):
        raise EpistemicInvariantError("Losses must be non-negative.")

    order = np.argsort(unc, kind="mergesort")
    sorted_losses = ell[order]
    sorted_unc = unc[order]
    n = int(ell.size)
    full_risk = float(np.mean(ell))

    curve: list[dict[str, float]] = []
    for target_cov in sorted(coverage_grid):
        k = max(1, min(int(round(target_cov * n)), n))
        tau = float(sorted_unc[k - 1])
        accepted_mask = unc <= (tau + 1e-12)
        acc_frac = float(np.mean(accepted_mask))
        sel_risk = float(np.mean(ell[accepted_mask]))
        curve.append(
            {
                "threshold_tau": round(tau, 6),
                "acceptance_coverage": round(acc_frac, 6),
                "selective_risk": round(sel_risk, 6),
                "random_rejection_risk": round(full_risk, 6),
            }
        )

    # Exact prefix AURC = (1/n) sum_{k=1}^n (1/k) sum_{i=1}^k L_(i)
    prefix_risks = np.cumsum(sorted_losses) / np.arange(1, n + 1, dtype=float)
    aurc = float(np.mean(prefix_risks))
    oracle_order = np.sort(ell)
    oracle_aurc = float(np.mean(np.cumsum(oracle_order) / np.arange(1, n + 1, dtype=float)))

    sp = spearmanr(unc, ell)
    rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0

    return {
        "n_observations": n,
        "full_coverage_risk": round(full_risk, 6),
        "aurc": round(aurc, 6),
        "random_baseline_aurc": round(full_risk, 6),
        "oracle_aurc": round(oracle_aurc, 6),
        "aurc_gain_over_random": round(full_risk - aurc, 6),
        "beats_random_rejection": bool(aurc < (full_risk - 1e-9)),
        "uncertainty_error_spearman": round(rho, 6),
        "curve": curve,
    }
