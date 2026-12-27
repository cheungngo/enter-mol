"""Censoring-Aware Statistical Likelihood & Strategy Comparator (Algorithm 5, Section 9)."""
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
    # Use symmetry when both are positive in deep upper tail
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
    """Fit (mu, sigma) by maximum likelihood over exact + left/right/interval censored observations."""
    avail = [o for o in observations if o.kind not in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE)]
    if len(avail) < 2:
        raise EpistemicInvariantError("Need >= 2 available observations for fit_censored_gaussian_mle.")

    anchor_vals: list[float] = []
    for o in avail:
        if o.kind == ObservationKind.EXACT and o.lower is not None:
            anchor_vals.append(o.lower)
        elif o.kind == ObservationKind.INTERVAL and o.lower is not None and o.upper is not None:
            anchor_vals.append(0.5 * (o.lower + o.upper))
        elif o.lower is not None:
            anchor_vals.append(o.lower)
        elif o.upper is not None:
            anchor_vals.append(o.upper)

    init_mu = float(np.mean(anchor_vals))
    init_log_sigma = math.log(max(float(np.std(anchor_vals)), 0.25))

    def _obj(theta: np.ndarray) -> float:
        m = float(theta[0])
        s = math.exp(float(theta[1]))
        return censored_gaussian_nll(avail, m, s)

    opt = minimize(_obj, x0=np.array([init_mu, init_log_sigma]), method="L-BFGS-B")
    mu_hat = float(opt.x[0])
    sigma_hat = math.exp(float(opt.x[1]))

    return {
        "mu_mle": round(mu_hat, 6),
        "sigma_mle": round(sigma_hat, 6),
        "nll": round(float(opt.fun), 6),
        "converged": bool(opt.success),
        "n_total": len(observations),
        "n_exact": sum(1 for o in avail if o.kind == ObservationKind.EXACT),
        "n_censored_or_interval": sum(1 for o in avail if o.kind != ObservationKind.EXACT),
    }


def compare_censoring_treatments(
    train_observations: list[Observation],
    heldout_exact_values: list[float],
) -> dict[str, object]:
    """Compare complete-case, naive boundary point coercion, and interval/censored MLE against exact holdout."""
    if not heldout_exact_values:
        raise EpistemicInvariantError("heldout_exact_values must be non-empty.")
    y_test = np.asarray(heldout_exact_values, dtype=float)

    exact_only = [o.exact_value() for o in train_observations if o.kind == ObservationKind.EXACT]
    if not exact_only:
        raise EpistemicInvariantError("Requires >= 1 exact observation for complete-case baseline.")
    mu_cc = float(np.mean(exact_only))

    naive_vals: list[float] = []
    for o in train_observations:
        if o.kind == ObservationKind.EXACT and o.lower is not None:
            naive_vals.append(o.lower)
        elif o.kind == ObservationKind.LEFT_CENSORED and o.upper is not None:
            naive_vals.append(o.upper)
        elif o.kind == ObservationKind.RIGHT_CENSORED and o.lower is not None:
            naive_vals.append(o.lower)
        elif o.kind == ObservationKind.INTERVAL and o.lower is not None and o.upper is not None:
            naive_vals.append(0.5 * (o.lower + o.upper))
    mu_naive = float(np.mean(naive_vals))

    mle = fit_censored_gaussian_mle(train_observations)
    mu_mle = float(mle["mu_mle"])  # type: ignore[arg-type]
    sigma_mle = float(mle["sigma_mle"])  # type: ignore[arg-type]

    rmse_cc = float(np.sqrt(np.mean((y_test - mu_cc) ** 2)))
    rmse_naive = float(np.sqrt(np.mean((y_test - mu_naive) ** 2)))
    rmse_mle = float(np.sqrt(np.mean((y_test - mu_mle) ** 2)))
    # Distributional log-score on exact holdout
    nll_holdout = float(-np.mean(norm.logpdf(y_test, loc=mu_mle, scale=max(sigma_mle, 1e-6))))

    return {
        "complete_case_mean": round(mu_cc, 6),
        "naive_coercion_mean": round(mu_naive, 6),
        "censored_mle_mean": round(mu_mle, 6),
        "censored_mle_sigma": round(sigma_mle, 6),
        "heldout_exact_rmse": {
            "complete_case": round(rmse_cc, 6),
            "naive_point_coercion": round(rmse_naive, 6),
            "interval_censored_mle": round(rmse_mle, 6),
        },
        "heldout_gaussian_nll": round(nll_holdout, 6),
        "naive_coercion_bias_vs_mle": round(mu_naive - mu_mle, 6),
    }
