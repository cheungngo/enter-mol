"""EMC-VI / Algorithm D — Enter Molecular Ambiguity Bounds (EMAB, `Math02-B` & `Math02-C`).

Computes total-variation and Hellinger hypothesis indistinguishability lower bounds:
    e* = (1 - TV(P_0, P_1)) / 2
for discrete, empirical-sample, and Gaussian observation distributions, plus m-replicate
distinguishability decay (`Math02-B`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def discrete_tv_ambiguity_bound(
    p0_probs: list[float],
    p1_probs: list[float],
    m_replicates: int = 1,
) -> dict[str, object]:
    """Exact discrete Total Variation & Hellinger minimax binary discrimination bound."""
    p0 = np.asarray(p0_probs, dtype=float)
    p1 = np.asarray(p1_probs, dtype=float)
    if p0.size == 0 or p0.size != p1.size or m_replicates < 1:
        raise EpistemicInvariantError("Invalid discrete distributions or m_replicates in EMAB.")
    if np.any(p0 < -1e-12) or np.any(p1 < -1e-12):
        raise EpistemicInvariantError("Probabilities cannot be negative.")
    s0, s1 = float(np.sum(p0)), float(np.sum(p1))
    if abs(s0 - 1.0) > 1e-6 or abs(s1 - 1.0) > 1e-6:
        raise EpistemicInvariantError("p0_probs and p1_probs must each sum to 1.0.")
    p0 = np.clip(p0, 0.0, 1.0) / s0
    p1 = np.clip(p1, 0.0, 1.0) / s1

    tv = 0.5 * float(np.sum(np.abs(p0 - p1)))
    e_star = 0.5 * (1.0 - tv)

    # Hellinger affinity rho = sum sqrt(p0_i * p1_i); for m i.i.d. observations rho_m = rho^m
    affinity = float(np.sum(np.sqrt(p0 * p1)))
    affinity_m = min(1.0, max(0.0, affinity)) ** m_replicates
    tv_upper_m = math.sqrt(max(0.0, 1.0 - affinity_m * affinity_m))
    min_error_m_lower_bound = 0.5 * (1.0 - tv_upper_m)

    return {
        "algorithm": "EMAB",
        "emc_branch": "EMC-VI",
        "enter_principles": ["Math02-B", "Math02-C"],
        "total_variation_distance": round(tv, 8),
        "hellinger_affinity": round(affinity, 8),
        "single_observation_min_bayes_error": round(e_star, 8),
        "m_replicates": m_replicates,
        "m_replicate_min_bayes_error_lower_bound": round(min_error_m_lower_bound, 8),
        "indistinguishable": tv < 1e-9,
    }


def empirical_sample_ambiguity_bound(
    samples_h0: list[float],
    samples_h1: list[float],
    n_bins: int = 12,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Estimate TV ambiguity bound e* = (1 - TV(P_0, P_1))/2 from finite samples with bootstrap CI."""
    x0 = np.asarray(samples_h0, dtype=float)
    x1 = np.asarray(samples_h1, dtype=float)
    if x0.size < 4 or x1.size < 4 or n_bins < 2:
        raise EpistemicInvariantError("empirical_sample_ambiguity_bound requires >= 4 observations per hypothesis.")
    if not (np.isfinite(x0).all() and np.isfinite(x1).all()):
        raise EpistemicInvariantError("Non-finite observations in empirical_sample_ambiguity_bound.")

    lo = float(min(np.min(x0), np.min(x1)))
    hi = float(max(np.max(x0), np.max(x1)))
    if hi <= lo:
        return {
            "algorithm": "EMAB",
            "estimated_tv": 0.0,
            "estimated_min_bayes_error": 0.5,
            "min_bayes_error_ci95": [0.5, 0.5],
            "distribution_estimated": True,
        }

    edges = np.linspace(lo - 1e-9, hi + 1e-9, n_bins + 1)

    def _hist_e_star(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        c0, _ = np.histogram(a, bins=edges)
        c1, _ = np.histogram(b, bins=edges)
        p0 = c0.astype(float) / float(a.size)
        p1 = c1.astype(float) / float(b.size)
        tv_hat = 0.5 * float(np.sum(np.abs(p0 - p1)))
        return tv_hat, 0.5 * (1.0 - tv_hat)

    tv_pt, err_pt = _hist_e_star(x0, x1)
    rng = np.random.default_rng(seed)
    boot_errs: list[float] = []
    for _ in range(n_bootstrap):
        b0 = rng.choice(x0, size=x0.size, replace=True)
        b1 = rng.choice(x1, size=x1.size, replace=True)
        _, eb = _hist_e_star(b0, b1)
        boot_errs.append(eb)

    ci_lo, ci_hi = float(np.quantile(boot_errs, 0.025)), float(np.quantile(boot_errs, 0.975))
    return {
        "algorithm": "EMAB",
        "emc_branch": "EMC-VI",
        "n_h0": int(x0.size),
        "n_h1": int(x1.size),
        "n_bins": n_bins,
        "estimated_tv": round(tv_pt, 6),
        "estimated_min_bayes_error": round(err_pt, 6),
        "min_bayes_error_ci95": [round(ci_lo, 6), round(ci_hi, 6)],
        "distribution_estimated": True,
    }
