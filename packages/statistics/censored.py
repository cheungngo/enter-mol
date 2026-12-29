"""Censoring-Aware Statistical Likelihood, Nonparametric Turnbull NPMLE & Strategy Comparator
(`ALG-CENS-2`, `UPG-01`, `SEP-084`, `SEP-101`).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
from scipy.stats import norm

from entermol.core.measurement import Observation, ObservationKind
from entermol.core.schemas.lifted import EpistemicInvariantError


def _log_normal_interval_prob(z_lo: float, z_hi: float) -> float:
    """Numerically stable log(Phi(z_hi) - Phi(z_lo)) across extreme tails."""
    if z_lo >= z_hi:
        return -1e12
    if z_lo > 0.0:
        log_surv_lo = float(log_ndtr(-z_lo))
        log_surv_hi = float(log_ndtr(-z_hi))
        diff = min(log_surv_hi - log_surv_lo, -1e-15)
        return log_surv_lo + math.log1p(-math.exp(diff))
    log_cdf_hi = float(log_ndtr(z_hi))
    log_cdf_lo = float(log_ndtr(z_lo))
    diff = min(log_cdf_lo - log_cdf_hi, -1e-15)
    return log_cdf_hi + math.log1p(-math.exp(diff))


def censored_gaussian_nll(
    observations: list[Observation],
    mu: float,
    sigma: float,
) -> float:
    """Compute Section 9.2 hybrid exact-density + interval/censored Gaussian negative log-likelihood."""
    if sigma <= 0.0 or not (math.isfinite(mu) and math.isfinite(sigma)):
        raise EpistemicInvariantError("sigma must be > 0 and finite in censored_gaussian_nll.")

    nll = 0.0
    used = 0
    for obs in observations:
        if obs.kind in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE):
            continue
        used += 1
        if obs.kind == ObservationKind.EXACT:
            z = (float(obs.lower) - mu) / sigma  # type: ignore[arg-type]
            nll += 0.5 * math.log(2.0 * math.pi) + math.log(sigma) + 0.5 * z * z
        elif obs.kind == ObservationKind.LEFT_CENSORED:
            z_u = (float(obs.upper) - mu) / sigma  # type: ignore[arg-type]
            nll -= float(log_ndtr(z_u))
        elif obs.kind == ObservationKind.RIGHT_CENSORED:
            z_l = (float(obs.lower) - mu) / sigma  # type: ignore[arg-type]
            nll -= float(log_ndtr(-z_l))
        elif obs.kind == ObservationKind.INTERVAL:
            z_l = (float(obs.lower) - mu) / sigma  # type: ignore[arg-type]
            z_u = (float(obs.upper) - mu) / sigma  # type: ignore[arg-type]
            if math.isclose(z_l, z_u, abs_tol=1e-12):
                nll += 0.5 * math.log(2.0 * math.pi) + math.log(sigma) + 0.5 * z_l * z_l
            else:
                nll -= _log_normal_interval_prob(z_l, z_u)

    if used == 0:
        raise EpistemicInvariantError("No available observations for censored_gaussian_nll.")
    return float(nll)


def fit_censored_gaussian_mle(observations: list[Observation]) -> dict[str, object]:
    """Fit parametric Gaussian (mu, sigma) by MLE over exact + left/right/interval censored observations."""
    avail = [o for o in observations if o.kind not in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE)]
    if len(avail) < 2:
        raise EpistemicInvariantError("Need >= 2 available observations for fit_censored_gaussian_mle.")

    anchor_vals: list[float] = []
    for o in avail:
        if o.kind == ObservationKind.EXACT and o.lower is not None:
            anchor_vals.append(float(o.lower))
        elif o.kind == ObservationKind.INTERVAL and o.lower is not None and o.upper is not None:
            anchor_vals.append(0.5 * (float(o.lower) + float(o.upper)))
        elif o.lower is not None:
            anchor_vals.append(float(o.lower))
        elif o.upper is not None:
            anchor_vals.append(float(o.upper))

    init_mu = float(np.mean(anchor_vals))
    init_log_sigma = math.log(max(float(np.std(anchor_vals)), 0.25))

    def _obj(theta: np.ndarray) -> float:
        m = float(theta[0])
        s = math.exp(float(theta[1]))
        return censored_gaussian_nll(avail, m, s)

    opt = minimize(_obj, x0=np.array([init_mu, init_log_sigma]), method="L-BFGS-B")
    mu_hat = float(opt.x[0])
    sigma_hat = math.exp(float(opt.x[1]))

    n_cens = sum(1 for o in avail if o.kind != ObservationKind.EXACT)
    return {
        "mu_mle": mu_hat,
        "sigma_mle": sigma_hat,
        "nll": float(opt.fun),
        "converged": bool(opt.success),
        "n_total": len(observations),
        "n_exact": sum(1 for o in avail if o.kind == ObservationKind.EXACT),
        "n_censored_or_interval": n_cens,
        "parametric_assumption": "GAUSSIAN_LATENT_POTENCY",
        "distribution_free_certified": n_cens == 0,
        "applicable_rules": ["SEP-084", "SEP-101"] if n_cens > 0 else [],
    }


def fit_turnbull_interval_npmle(
    observations: list[Observation],
    max_iter: int = 500,
    tol: float = 1e-9,
) -> dict[str, object]:
    """Nonparametric Turnbull self-consistency EM estimator for interval- and one-sided-censored potency cohorts."""
    avail = [o for o in observations if o.kind not in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE)]
    if not avail:
        raise EpistemicInvariantError("No available observations for fit_turnbull_interval_npmle.")
    if max_iter < 1 or tol <= 0.0:
        raise EpistemicInvariantError("Invalid max_iter or tol in fit_turnbull_interval_npmle.")

    raw_ivs: list[tuple[float, float]] = []
    l_set: set[float] = {-math.inf}
    r_set: set[float] = {math.inf}
    for o in avail:
        lo = float(o.lower) if o.lower is not None else -math.inf
        hi = float(o.upper) if o.upper is not None else math.inf
        if lo > hi:
            raise EpistemicInvariantError(f"Inverted observation interval [{lo}, {hi}].")
        raw_ivs.append((lo, hi))
        l_set.add(lo)
        r_set.add(hi)

    # Construct Turnbull canonical equivalence intervals [q_j, p_j] where q_j in L, p_j in R,
    # and no other endpoint lies strictly inside (q_j, p_j).
    events = sorted(l_set | r_set)
    turnbull_cells: list[tuple[float, float]] = []
    for lo_e in sorted(l_set):
        if lo_e == math.inf:
            continue
        valid_r = [r for r in sorted(r_set) if r >= lo_e]
        if not valid_r:
            continue
        hi_e = valid_r[0]
        # Verify no L > lo_e lies strictly <= hi_e (keep minimal innermost intervals)
        inner_l = [l_cand for l_cand in l_set if lo_e < l_cand <= hi_e and not math.isclose(l_cand, lo_e)]
        if not inner_l:
            turnbull_cells.append((lo_e, hi_e))

    if not turnbull_cells:
        # Fallback elementary intervals between consecutive sorted endpoints
        for a, b in zip(events[:-1], events[1:]):
            turnbull_cells.append((a, b))

    n_obs = len(raw_ivs)
    m_cells = len(turnbull_cells)
    alpha_mat = np.zeros((n_obs, m_cells), dtype=np.float64)
    for i, (lo_i, hi_i) in enumerate(raw_ivs):
        for j, (q_j, p_j) in enumerate(turnbull_cells):
            if q_j >= lo_i - 1e-12 and p_j <= hi_i + 1e-12:
                alpha_mat[i, j] = 1.0
        if float(np.sum(alpha_mat[i])) == 0.0:
            # Point or boundary match
            for j, (q_j, p_j) in enumerate(turnbull_cells):
                if not (hi_i < q_j - 1e-12 or lo_i > p_j + 1e-12):
                    alpha_mat[i, j] = 1.0

    probs = np.full(m_cells, 1.0 / float(m_cells), dtype=np.float64)
    converged = False
    iters = 0
    for it in range(1, max_iter + 1):
        iters = it
        denom = alpha_mat @ probs
        if np.any(denom <= 0.0):
            raise EpistemicInvariantError("Inconsistent Turnbull indicator matrix with zero observation likelihood.")
        weights = (alpha_mat / denom[:, None]) * probs[None, :]
        new_probs = np.mean(weights, axis=0)
        new_probs = new_probs / float(np.sum(new_probs))
        if float(np.max(np.abs(new_probs - probs))) <= tol:
            probs = new_probs
            converged = True
            break
        probs = new_probs

    # Distribution-free median potency interval [median_lower, median_upper]
    cum = np.cumsum(probs)
    idx_lo = int(np.searchsorted(cum, 0.5 - 1e-12, side="left"))
    idx_hi = int(np.searchsorted(cum, 0.5 + 1e-12, side="left"))
    idx_lo = min(max(idx_lo, 0), m_cells - 1)
    idx_hi = min(max(idx_hi, 0), m_cells - 1)
    med_lo = turnbull_cells[idx_lo][0]
    med_hi = turnbull_cells[idx_hi][1]

    return {
        "algorithm_id": "ALG-CENS-2",
        "method": "turnbull_self_consistency_npmle",
        "n_observations": n_obs,
        "n_turnbull_intervals": m_cells,
        "turnbull_intervals": [[ (q if math.isfinite(q) else None), (p if math.isfinite(p) else None) ] for q, p in turnbull_cells],
        "interval_probabilities": probs.tolist(),
        "median_lower_bound": med_lo if math.isfinite(med_lo) else None,
        "median_upper_bound": med_hi if math.isfinite(med_hi) else None,
        "iterations": iters,
        "converged": converged,
        "distribution_free": True,
        "applicable_rules": ["SEP-084", "SEP-101"],
        "bar_increment": 0,
    }


def compare_censoring_treatments(
    train_observations: list[Observation],
    heldout_exact_values: list[float],
) -> dict[str, object]:
    """Compare complete-case, naive boundary point coercion, Turnbull NPMLE, and Gaussian MLE against exact holdout."""
    if not heldout_exact_values:
        raise EpistemicInvariantError("heldout_exact_values must be non-empty.")
    y_test = np.asarray(heldout_exact_values, dtype=np.float64)

    exact_only = [o.exact_value() for o in train_observations if o.kind == ObservationKind.EXACT]
    if not exact_only:
        raise EpistemicInvariantError("Requires >= 1 exact observation for complete-case baseline.")
    mu_cc = float(np.mean(exact_only))

    naive_vals: list[float] = []
    for o in train_observations:
        if o.kind == ObservationKind.EXACT and o.lower is not None:
            naive_vals.append(float(o.lower))
        elif o.kind == ObservationKind.LEFT_CENSORED and o.upper is not None:
            naive_vals.append(float(o.upper))
        elif o.kind == ObservationKind.RIGHT_CENSORED and o.lower is not None:
            naive_vals.append(float(o.lower))
        elif o.kind == ObservationKind.INTERVAL and o.lower is not None and o.upper is not None:
            naive_vals.append(0.5 * (float(o.lower) + float(o.upper)))
    mu_naive = float(np.mean(naive_vals))

    mle = fit_censored_gaussian_mle(train_observations)
    mu_mle = float(mle["mu_mle"])  # type: ignore[arg-type]
    sigma_mle = float(mle["sigma_mle"])  # type: ignore[arg-type]
    turnbull = fit_turnbull_interval_npmle(train_observations)

    rmse_cc = float(np.sqrt(np.mean((y_test - mu_cc) ** 2)))
    rmse_naive = float(np.sqrt(np.mean((y_test - mu_naive) ** 2)))
    rmse_mle = float(np.sqrt(np.mean((y_test - mu_mle) ** 2)))
    nll_holdout = float(-np.mean(norm.logpdf(y_test, loc=mu_mle, scale=max(sigma_mle, 1e-6))))

    return {
        "complete_case_mean": mu_cc,
        "naive_coercion_mean": mu_naive,
        "censored_mle_mean": mu_mle,
        "censored_mle_sigma": sigma_mle,
        "turnbull_median_interval": [turnbull["median_lower_bound"], turnbull["median_upper_bound"]],
        "heldout_exact_rmse": {
            "complete_case": rmse_cc,
            "naive_point_coercion": rmse_naive,
            "interval_censored_mle": rmse_mle,
        },
        "heldout_gaussian_nll": nll_holdout,
        "naive_coercion_bias_vs_mle": mu_naive - mu_mle,
        "applicable_rules": ["SEP-084", "SEP-088", "SEP-101"],
    }
