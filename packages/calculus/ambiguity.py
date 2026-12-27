"""EMC-VI / Algorithm D — Enter Molecular Ambiguity Bounds (EMAB, `ALG-011`, `ALG-012`, `ALG-013`).

Computes the equal-prior optimal Bayes binary discrimination error and minimax lower bound:
    e_Bayes = (1 - TV(P_0, P_1)) / 2,
explicitly distinguishing equal-prior Bayes error from exact randomized minimax error (`SEP-089`),
strictly rejecting invalid/non-finite probability arrays and replicate counts (`ALG-012`),
and separating binned histogram plug-in estimates from population distributions (`SEP-090`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def validate_distribution(values: list[float] | np.ndarray) -> np.ndarray:
    """Strictly validate a 1-D finite non-negative probability vector summing to 1 (`ALG-012`)."""
    try:
        p = np.asarray(values, dtype=float)
    except Exception as exc:
        raise EpistemicInvariantError(f"Could not convert distribution to float array: {exc}") from exc

    if p.ndim != 1 or p.size == 0:
        raise EpistemicInvariantError("Expected a non-empty 1-D probability vector.")
    if not np.isfinite(p).all():
        raise EpistemicInvariantError("Probabilities must be finite (no NaN or Inf).")
    if np.any(p < 0.0):
        raise EpistemicInvariantError("Negative probabilities are invalid.")

    total = float(np.sum(p))
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise EpistemicInvariantError(f"Probabilities must sum to 1.0 within 1e-10 (got {total}).")

    return p / total


def discrete_tv_ambiguity_bound(
    p0_probs: list[float],
    p1_probs: list[float],
    m_replicates: int = 1,
) -> dict[str, object]:
    """Equal-prior Bayes discrimination error & IID Hellinger m-replicate minimax lower bound."""
    if isinstance(m_replicates, bool) or not isinstance(m_replicates, int) or m_replicates < 1:
        raise EpistemicInvariantError("Replicate count m_replicates must be a positive integer.")

    p0 = validate_distribution(p0_probs)
    p1 = validate_distribution(p1_probs)
    if p0.size != p1.size:
        raise EpistemicInvariantError(f"Distribution support size mismatch: {p0.size} != {p1.size}.")

    tv = 0.5 * float(np.sum(np.abs(p0 - p1)))
    e_star = 0.5 * (1.0 - tv)

    # Hellinger affinity rho = sum sqrt(p0_i * p1_i); under m IID replicates rho_m = rho^m
    affinity = float(np.sum(np.sqrt(p0 * p1)))
    affinity_m = min(1.0, max(0.0, affinity)) ** m_replicates
    tv_upper_m = math.sqrt(max(0.0, 1.0 - affinity_m * affinity_m))
    min_error_m_lower_bound = 0.5 * (1.0 - tv_upper_m)

    return {
        "algorithm": "EMAB",
        "emc_branch": "EMC-VI",
        "enter_principles": ["Math02-B", "Math02-C"],
        "total_variation_distance": tv,
        "hellinger_affinity": affinity,
        "equal_prior_bayes_error": e_star,
        "minimax_error_lower_bound": e_star,
        "exact_minimax_error": None,
        "prior_assumption": "EQUAL_PRIORS",
        "single_observation_min_bayes_error": e_star,
        "m_replicates": m_replicates,
        "replicate_independence_assumption": "IID_OBSERVATIONS",
        "m_replicate_min_bayes_error_lower_bound": min_error_m_lower_bound,
        "indistinguishable": tv < 1e-12,
        "applicable_rules": ["SEP-088", "SEP-089"],
    }


def empirical_sample_ambiguity_bound(
    samples_h0: list[float],
    samples_h1: list[float],
    n_bins: int = 12,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Exploratory histogram plug-in TV ambiguity estimator with explicit binning caveats (`ALG-013`, `SEP-090`)."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise EpistemicInvariantError("n_bins must be an integer >= 2.")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise EpistemicInvariantError("n_bootstrap must be a positive integer >= 1.")

    x0 = np.asarray(samples_h0, dtype=float)
    x1 = np.asarray(samples_h1, dtype=float)
    if x0.ndim != 1 or x1.ndim != 1 or x0.size < 4 or x1.size < 4:
        raise EpistemicInvariantError("empirical_sample_ambiguity_bound requires 1-D samples of length >= 4.")
    if not (np.isfinite(x0).all() and np.isfinite(x1).all()):
        raise EpistemicInvariantError("Non-finite observations in empirical_sample_ambiguity_bound.")

    lo = float(min(np.min(x0), np.min(x1)))
    hi = float(max(np.max(x0), np.max(x1)))
    if hi <= lo:
        return {
            "algorithm": "EMAB",
            "emc_branch": "EMC-VI",
            "n_h0": int(x0.size),
            "n_h1": int(x1.size),
            "n_bins": n_bins,
            "bin_edges": [lo, hi],
            "estimated_tv": 0.0,
            "estimated_min_bayes_error": 0.5,
            "min_bayes_error_ci95": [0.5, 0.5],
            "distribution_estimated": True,
            "estimation_method": "HISTOGRAM_PLUGIN",
            "observation_contract": "BINNED_SAMPLE",
            "population_guarantee": False,
            "binning_sensitive": True,
            "interval_method": "PERCENTILE_BOOTSTRAP",
            "interval_coverage_verified": False,
            "prior_assumption": "EQUAL_PRIORS",
            "applicable_rules": ["SEP-089", "SEP-090"],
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
        "bin_edges": [float(e) for e in edges.tolist()],
        "estimated_tv": tv_pt,
        "estimated_min_bayes_error": err_pt,
        "min_bayes_error_ci95": [ci_lo, ci_hi],
        "distribution_estimated": True,
        "estimation_method": "HISTOGRAM_PLUGIN",
        "observation_contract": "BINNED_SAMPLE",
        "population_guarantee": False,
        "binning_sensitive": True,
        "interval_method": "PERCENTILE_BOOTSTRAP",
        "interval_coverage_verified": False,
        "prior_assumption": "EQUAL_PRIORS",
        "applicable_rules": ["SEP-089", "SEP-090"],
    }
