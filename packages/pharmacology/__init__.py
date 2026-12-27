"""M08 (`enter_pharmacology`) — Hill / 4PL Concentration-Response Fitting &
Pharmacological Response Fibre (PRF, Section 9, `SEP-070`).

Proves executable distinction: Successful curve fitting != successful parameter identification.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import least_squares

from entermol.core.schemas.lifted import EpistemicInvariantError


def hill_4pl_curve(concentrations: np.ndarray, e0: float, emax_delta: float, log10_ec50: float, hill_h: float) -> np.ndarray:
    """f(c) = E_0 + E_max * c^h / (EC50^h + c^h) parameterized via log10(EC50) for numerical stability."""
    log_c = np.log10(np.maximum(concentrations, 1e-15))
    z = np.clip(hill_h * (log_c - log10_ec50), -60.0, 60.0)
    frac = 1.0 / (1.0 + np.power(10.0, -z))
    return e0 + emax_delta * frac


def fit_hill_response_fibre(
    concentrations_m: list[float],
    responses: list[float],
    loss_tolerance_rel: float = 0.05,
    abs_loss_floor: float = 2.0,
) -> dict[str, object]:
    """Algorithm PRF (Section 9): Fit 4PL Hill model AND evaluate near-optimal parameter fibre
    Theta_eps = {theta : SSE(theta) <= SSE_min + eps} via constrained profile optimization.
    """
    c = np.asarray(concentrations_m, dtype=float)
    y = np.asarray(responses, dtype=float)
    if c.size < 4 or c.size != y.size or np.any(c <= 0.0) or not np.isfinite(y).all():
        raise EpistemicInvariantError("fit_hill_response_fibre requires >= 4 positive concentrations and finite responses.")

    y_span = max(1.0, float(np.max(y) - np.min(y)))
    log_c_min, log_c_max = float(np.min(np.log10(c))), float(np.max(np.log10(c)))
    p0 = np.asarray([float(np.min(y)), y_span, 0.5 * (log_c_min + log_c_max), 1.0], dtype=float)
    lb = np.asarray([float(np.min(y)) - 2.0 * y_span, 0.0, log_c_min - 3.0, 0.2], dtype=float)
    ub = np.asarray([float(np.max(y)) + 2.0 * y_span, 5.0 * y_span, log_c_max + 3.0, 5.0], dtype=float)
    p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)

    res = least_squares(lambda th: hill_4pl_curve(c, th[0], th[1], th[2], th[3]) - y, p0, bounds=(lb, ub))
    theta_hat = res.x
    sse_min = float(np.sum((hill_4pl_curve(c, *theta_hat) - y) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (sse_min / max(tss, 1e-12))

    eps_budget = max(abs_loss_floor, loss_tolerance_rel * max(sse_min, 0.01 * tss))

    # Profile each coordinate j across a dense grid on [lb_j, ub_j], re-optimizing the other 3 parameters!
    param_names = ("baseline", "maximum_response", "midpoint_log10_ec50", "slope")
    thresholds = {
        "baseline": (0.15 * y_span, 0.40 * y_span),
        "maximum_response": (0.25 * y_span, 0.75 * y_span),
        "midpoint_log10_ec50": (0.40, 1.25),
        "slope": (0.60, 1.80),
    }

    diameters: dict[str, float] = {}
    statuses: dict[str, str] = {}

    for j, pname in enumerate(param_names):
        grid = np.linspace(lb[j], ub[j], 13)
        admissible_vals: list[float] = [float(theta_hat[j])]
        other_idx = [k for k in range(4) if k != j]
        lb_o = lb[other_idx]
        ub_o = ub[other_idx]
        p_init_o = np.clip(theta_hat[other_idx], lb_o + 1e-6, ub_o - 1e-6)

        for gval in grid:
            def _resid_fixed(th_o: np.ndarray, fixed_v: float = float(gval), col_j: int = j) -> np.ndarray:
                full = np.zeros(4, dtype=float)
                full[col_j] = fixed_v
                for pos, oi in enumerate(other_idx):
                    full[oi] = th_o[pos]
                return hill_4pl_curve(c, full[0], full[1], full[2], full[3]) - y

            sub = least_squares(_resid_fixed, p_init_o, bounds=(lb_o, ub_o), max_nfev=80)
            sse_g = float(np.sum(sub.fun ** 2))
            if sse_g <= sse_min + eps_budget:
                admissible_vals.append(float(gval))

        diam = max(admissible_vals) - min(admissible_vals)
        diameters[pname] = round(diam, 6)
        t_ident, t_part = thresholds[pname]
        if diam <= t_ident:
            statuses[pname] = "IDENTIFIABLE"
        elif diam <= t_part:
            statuses[pname] = "PARTIALLY_IDENTIFIABLE"
        elif diam <= 2.0 * t_part:
            statuses[pname] = "WEAKLY_IDENTIFIABLE"
        else:
            statuses[pname] = "NOT_IDENTIFIABLE"

    all_ident = all(s == "IDENTIFIABLE" for s in statuses.values())
    return {
        "algorithm": "PRF",
        "fit": {
            "status": "CONVERGED" if res.success else "SUBOPTIMAL",
            "r_squared": round(r2, 6),
            "goodness_of_fit": "HIGH" if r2 >= 0.92 else ("MODERATE" if r2 >= 0.75 else "LOW"),
            "point_estimates": {
                "baseline": round(float(theta_hat[0]), 6),
                "maximum_response": round(float(theta_hat[1]), 6),
                "midpoint_log10_ec50": round(float(theta_hat[2]), 6),
                "slope": round(float(theta_hat[3]), 6),
            },
        },
        "fibre_diameters": diameters,
        "parameters": statuses,
        "scientific_status": {
            "reliable_parameter_interpretation": all_ident,
        },
        "applicable_rules": [] if all_ident else ["SEP-070"],
    }


def calculate_curve_auc(concentrations_m: list[float], responses: list[float]) -> float:
    c = np.asarray(concentrations_m, dtype=float)
    y = np.asarray(responses, dtype=float)
    if c.size < 2 or c.size != y.size or np.any(c <= 0.0):
        raise EpistemicInvariantError("calculate_curve_auc requires >= 2 positive concentrations.")
    order = np.argsort(c)
    log_c = np.log10(c[order])
    return round(float(np.trapezoid(y[order], log_c)), 6)
