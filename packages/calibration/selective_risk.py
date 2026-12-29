"""Selective Prediction, Risk–Coverage Curve Engine, & `Oai277-A` Binomial Conformal Risk Control
(`ALG-CAL-3`, `UPG-05`, Section 7.5, `SEP-105`).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import beta, spearmanr

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_risk_coverage_curve(
    losses: list[float],
    uncertainty_scores: list[float],
    coverage_grid: tuple[float, ...] = (0.20, 0.40, 0.60, 0.80, 0.90, 1.00),
) -> dict[str, object]:
    """Evaluate selective risk R(tau) = E[L(Y, Y_hat) | u(X) <= tau] vs random rejection baseline."""
    ell = np.asarray(losses, dtype=np.float64)
    unc = np.asarray(uncertainty_scores, dtype=np.float64)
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
                "threshold_tau": tau,
                "acceptance_coverage": acc_frac,
                "selective_risk": sel_risk,
                "random_rejection_risk": full_risk,
            }
        )

    prefix_risks = np.cumsum(sorted_losses) / np.arange(1, n + 1, dtype=np.float64)
    aurc = float(np.mean(prefix_risks))
    oracle_order = np.sort(ell)
    oracle_aurc = float(np.mean(np.cumsum(oracle_order) / np.arange(1, n + 1, dtype=np.float64)))

    sp = spearmanr(unc, ell)
    rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0

    return {
        "n_observations": n,
        "full_coverage_risk": full_risk,
        "aurc": aurc,
        "random_baseline_aurc": full_risk,
        "oracle_aurc": oracle_aurc,
        "aurc_gain_over_random": full_risk - aurc,
        "beats_random_rejection": bool(aurc < (full_risk - 1e-9)),
        "uncertainty_error_spearman": rho,
        "curve": curve,
    }


def binomial_upper_risk_bound(sum_bounded_loss: float, n_samples: int, delta: float = 0.05) -> float:
    """`Oai277-A` / Clopper-Pearson-stochastic-domination exact binomial tail upper bound for losses in [0, 1].

    By Hoeffding's convex-order lemma / `Oai277-A`, any bounded [0, 1] variables with mean r are stochastically
    dominated in convex tail order by Bernoulli(r); ceil(sum_loss) conservative binomial inversion gives an exact
    finite-sample upper confidence bound strictly sharper than Hoeffding for small target risks.
    """
    if isinstance(n_samples, bool) or n_samples < 1:
        raise EpistemicInvariantError("n_samples must be an integer >= 1.")
    if not math.isfinite(sum_bounded_loss) or not (0.0 <= sum_bounded_loss <= float(n_samples) + 1e-9):
        raise EpistemicInvariantError("sum_bounded_loss must lie in [0, n_samples].")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise EpistemicInvariantError("delta must lie strictly in (0, 1).")

    k_ceil = min(n_samples, int(math.ceil(max(0.0, sum_bounded_loss) - 1e-12)))
    if k_ceil >= n_samples:
        return 1.0
    return float(beta.ppf(1.0 - delta, k_ceil + 1, n_samples - k_ceil))


def conformal_risk_control_binomial(
    bounded_losses: list[float],
    uncertainty_scores: list[float],
    target_risk: float,
    delta: float = 0.05,
    candidate_taus: list[float] | None = None,
) -> dict[str, object]:
    """`Oai277-A` Learn-then-Test fixed-sequence monotonic Binomial Conformal Risk Control selector."""
    ell = np.asarray(bounded_losses, dtype=np.float64)
    unc = np.asarray(uncertainty_scores, dtype=np.float64)
    if ell.shape != unc.shape or ell.size < 3 or not (np.isfinite(ell).all() and np.isfinite(unc).all()):
        raise EpistemicInvariantError("conformal_risk_control_binomial requires >= 3 finite losses and scores.")
    if np.any(ell < 0.0) or np.any(ell > 1.0):
        raise EpistemicInvariantError("bounded_losses must lie in [0, 1] for binomial CRC.")
    if not math.isfinite(target_risk) or not (0.0 < target_risk < 1.0):
        raise EpistemicInvariantError("target_risk must lie in (0, 1).")
    if not math.isfinite(delta) or not (0.0 < delta < 1.0):
        raise EpistemicInvariantError("delta must lie in (0, 1).")

    n = int(ell.size)
    taus = sorted(set(float(v) for v in (candidate_taus if candidate_taus is not None else np.unique(unc).tolist())))
    # Walk from smallest tau (most conservative) upward using fixed-sequence testing (stops at first violation!)
    selected_tau: float | None = None
    selected_ub: float | None = None
    selected_cov = 0.0
    evaluations: list[dict[str, object]] = []

    for tau in taus:
        # Monotone loss on full cohort: abstained points contribute 0 wrong-accepted risk (L_i(tau) = ell_i * 1[u_i <= tau])
        active_losses = np.where(unc <= tau, ell, 0.0)
        sum_l = float(np.sum(active_losses))
        ub = binomial_upper_risk_bound(sum_l, n, delta=delta)
        cov = float(np.mean(unc <= tau))
        evaluations.append(
            {
                "tau": tau,
                "acceptance_coverage": cov,
                "empirical_joint_error_rate": sum_l / float(n),
                "binomial_upper_confidence_bound": ub,
                "admissible": ub <= target_risk,
            }
        )
        if ub <= target_risk:
            selected_tau = tau
            selected_ub = ub
            selected_cov = cov
        else:
            # Fixed-sequence Learn-then-Test stops at first failure to preserve level 1 - delta without Bonferroni loss
            break

    return {
        "algorithm_id": "ALG-CAL-3",
        "method": "fixed_sequence_binomial_crc",
        "n_calibration": n,
        "target_risk": target_risk,
        "confidence_level": 1.0 - delta,
        "selected_threshold_tau": selected_tau,
        "selected_acceptance_coverage": selected_cov,
        "certified_risk_upper_bound": selected_ub,
        "risk_controlled": selected_tau is not None,
        "evaluations": evaluations,
        "source_sheet": "Oai277-A",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-050", "SEP-105"],
        "bar_increment": 0,
    }
