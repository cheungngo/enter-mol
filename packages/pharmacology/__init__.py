"""M08 (`enter_pharmacology`) — Hill / 4PL Concentration-Response Fitting, Local Jacobian Rank Diagnostics,
and Pharmacological Response Fibre (`ALG-PRF-2`, `UPG-09`, Section 6.4 correction, `SEP-070`, `SEP-109`, `SEP-122`).

Enforces two executable distinctions:
1. Successful curve fitting != successful parameter identification (`SEP-070`).
2. Numerical Jacobian rank deficiency at a single point != proved structural non-identifiability without
   constant-rank neighborhood verification or constructive witnesses (`Em08-A`, `Oai381-C`, `SEP-122`).
"""
from __future__ import annotations

from typing import Callable
import numpy as np
from scipy.optimize import least_squares

from entermol.core.schemas.lifted import EpistemicInvariantError


def hill_4pl_curve(concentrations: np.ndarray, e0: float, emax_delta: float, log10_ec50: float, hill_h: float) -> np.ndarray:
    """f(c) = E_0 + E_max * c^h / (EC50^h + c^h) parameterized via log10(EC50) for numerical stability."""
    log_c = np.log10(np.maximum(concentrations, 1e-15))
    z = np.clip(hill_h * (log_c - log10_ec50), -60.0, 60.0)
    frac = 1.0 / (1.0 + np.power(10.0, -z))
    return e0 + emax_delta * frac


def hill_4pl_jacobian(
    concentrations: np.ndarray,
    e0: float,
    emax_delta: float,
    log10_ec50: float,
    hill_h: float,
) -> np.ndarray:
    """Exact analytical m x 4 Jacobian of hill_4pl_curve wrt (e0, emax_delta, log10_ec50, hill_h)."""
    _ = e0
    log_c = np.log10(np.maximum(concentrations, 1e-15))
    delta_log = log_c - log10_ec50
    z = np.clip(hill_h * delta_log, -60.0, 60.0)
    p = 1.0 / (1.0 + np.power(10.0, -z))
    ln10 = float(np.log(10.0))
    dp_dz = ln10 * p * (1.0 - p)

    j_mat = np.empty((concentrations.size, 4), dtype=np.float64)
    j_mat[:, 0] = 1.0
    j_mat[:, 1] = p
    j_mat[:, 2] = -emax_delta * hill_h * dp_dz
    j_mat[:, 3] = emax_delta * delta_log * dp_dz
    return j_mat


def audit_nonlinear_jacobian_rank(
    jacobian_fn: Callable[[np.ndarray], np.ndarray],
    theta: list[float] | np.ndarray,
    neighborhood_radius: float = 0.0,
    n_neighborhood_probes: int = 8,
    rel_tol: float = 1e-8,
    abs_tol: float = 1e-10,
    seed: int = 42,
) -> dict[str, object]:
    """`Oai381-C` & `Em08-A` (`Section 6.4` correction, `L7-006`): Separate pointwise Jacobian rank deficiency
    from constant-rank neighborhood structural non-identifiability!
    """
    th = np.asarray(theta, dtype=np.float64)
    if th.ndim != 1 or th.size == 0 or not np.isfinite(th).all():
        raise EpistemicInvariantError("theta must be a non-empty finite 1D parameter vector.")
    j0 = np.asarray(jacobian_fn(th), dtype=np.float64)
    if j0.ndim != 2 or j0.shape[1] != th.size or not np.isfinite(j0).all():
        raise EpistemicInvariantError("jacobian_fn must return a finite (m, p) matrix matching len(theta).")

    p_dim = int(th.size)
    s0 = np.linalg.svd(j0, compute_uv=False)
    tol0 = max(abs_tol, rel_tol * float(s0[0])) if s0.size > 0 else abs_tol
    r0 = int(np.sum(s0 > tol0))
    rank_deficient = r0 < p_dim

    neighborhood_verified = False
    neighborhood_constant_rank = False
    if neighborhood_radius > 0.0 and n_neighborhood_probes >= 2:
        rng = np.random.default_rng(seed)
        probe_ranks: list[int] = []
        for _ in range(n_neighborhood_probes):
            step = rng.normal(0.0, 1.0, size=p_dim)
            nrm = float(np.linalg.norm(step))
            if nrm > 0.0:
                step = (neighborhood_radius * step) / nrm
            jp = np.asarray(jacobian_fn(th + step), dtype=np.float64)
            sp = np.linalg.svd(jp, compute_uv=False)
            tol_p = max(abs_tol, rel_tol * float(sp[0])) if sp.size > 0 else abs_tol
            probe_ranks.append(int(np.sum(sp > tol_p)))
        neighborhood_verified = True
        neighborhood_constant_rank = all(rk == r0 for rk in probe_ranks)

    # Critical Section 6.4 rule: e.g. F(x) = x^3 has F'(0) = 0 (r0 = 0 < 1), yet F'(x != 0) > 0 (r = 1),
    # so rank deficiency at x = 0 NEVER automatically proves structural non-identifiability!
    local_excess_lower_bound = (p_dim - r0) if (rank_deficient and neighborhood_verified and neighborhood_constant_rank) else None

    return {
        "parameter_dimension": p_dim,
        "pointwise_numerical_rank": r0,
        "singular_values": s0.tolist(),
        "jacobian_rank_deficient": rank_deficient,
        "constant_rank_neighborhood_verified": neighborhood_verified and neighborhood_constant_rank,
        "structural_nonidentifiability_proved": False,
        "conditional_local_fibre_dimension_lower_bound": local_excess_lower_bound,
        "local_linearization_ill_conditioned": rank_deficient or (float(s0[-1]) <= 1e-4 * max(float(s0[0]), 1.0)),
        "source_sheets": ["Oai381-C", "Em08-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-109", "SEP-122"],
        "bar_increment": 0,
    }


def fit_hill_response_fibre(
    concentrations_m: list[float],
    responses: list[float],
    loss_tolerance_rel: float = 0.05,
    abs_loss_floor: float = 2.0,
) -> dict[str, object]:
    """Algorithm PRF 2.0 (`ALG-PRF-2`, `UPG-09`): Fit 4PL Hill model, evaluate analytical Jacobian rank
    diagnostics, and trace constrained profile-likelihood parameter fibres.
    """
    c = np.asarray(concentrations_m, dtype=np.float64)
    y = np.asarray(responses, dtype=np.float64)
    if c.size < 4 or c.size != y.size or np.any(c <= 0.0) or not np.isfinite(y).all():
        raise EpistemicInvariantError("fit_hill_response_fibre requires >= 4 positive concentrations and finite responses.")

    y_span = max(1.0, float(np.max(y) - np.min(y)))
    log_c_min, log_c_max = float(np.min(np.log10(c))), float(np.max(np.log10(c)))
    p0 = np.asarray([float(np.min(y)), y_span, 0.5 * (log_c_min + log_c_max), 1.0], dtype=np.float64)
    lb = np.asarray([float(np.min(y)) - 2.0 * y_span, 0.0, log_c_min - 3.0, 0.2], dtype=np.float64)
    ub = np.asarray([float(np.max(y)) + 2.0 * y_span, 5.0 * y_span, log_c_max + 3.0, 5.0], dtype=np.float64)
    p0 = np.clip(p0, lb + 1e-6, ub - 1e-6)

    res = least_squares(lambda th: hill_4pl_curve(c, th[0], th[1], th[2], th[3]) - y, p0, bounds=(lb, ub))
    theta_hat = res.x
    sse_min = float(np.sum((hill_4pl_curve(c, *theta_hat) - y) ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (sse_min / max(tss, 1e-12))

    eps_budget = max(abs_loss_floor, loss_tolerance_rel * max(sse_min, 0.01 * tss))
    jac_diag = audit_nonlinear_jacobian_rank(
        lambda th: hill_4pl_jacobian(c, float(th[0]), float(th[1]), float(th[2]), float(th[3])),
        theta_hat,
        neighborhood_radius=1e-3,
    )
    plateau_unobserved = log_c_max < float(theta_hat[2])

    param_names = ("baseline", "maximum_response", "midpoint_log10_ec50", "slope")
    thresholds = {
        "baseline": (0.15 * y_span, 0.40 * y_span),
        "maximum_response": (0.25 * y_span, 0.75 * y_span),
        "midpoint_log10_ec50": (0.40, 1.25),
        "slope": (0.60, 1.80),
    }

    diameters: dict[str, float] = {}
    profile_intervals: dict[str, list[float]] = {}
    statuses: dict[str, str] = {}

    # Warm-started bidirectional continuation from theta_hat outward along each coordinate j
    for j, pname in enumerate(param_names):
        other_idx = [k for k in range(4) if k != j]
        lb_o = lb[other_idx]
        ub_o = ub[other_idx]
        admissible_vals: list[float] = [float(theta_hat[j])]

        for direction_grid in (
            np.linspace(float(theta_hat[j]), float(lb[j]), 11)[1:],
            np.linspace(float(theta_hat[j]), float(ub[j]), 11)[1:],
        ):
            warm_o = np.clip(theta_hat[other_idx].copy(), lb_o + 1e-6, ub_o - 1e-6)
            for gval in direction_grid:
                def _resid_fixed(th_o: np.ndarray, fixed_v: float = float(gval), col_j: int = j) -> np.ndarray:
                    full = np.zeros(4, dtype=np.float64)
                    full[col_j] = fixed_v
                    for pos, oi in enumerate(other_idx):
                        full[oi] = th_o[pos]
                    return hill_4pl_curve(c, full[0], full[1], full[2], full[3]) - y

                sub = least_squares(_resid_fixed, warm_o, bounds=(lb_o, ub_o), max_nfev=80)
                sse_g = float(np.sum(sub.fun ** 2))
                if sse_g <= sse_min + eps_budget:
                    admissible_vals.append(float(gval))
                    warm_o = np.clip(sub.x, lb_o + 1e-6, ub_o - 1e-6)

        lo_adm, hi_adm = min(admissible_vals), max(admissible_vals)
        diam = hi_adm - lo_adm
        diameters[pname] = diam
        profile_intervals[pname] = [lo_adm, hi_adm]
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
    rules: list[str] = []
    if not all_ident:
        rules.append("SEP-070")
    if bool(jac_diag["jacobian_rank_deficient"]) or plateau_unobserved:
        rules.extend(["SEP-109", "SEP-122"])

    return {
        "algorithm": "PRF",
        "algorithm_id": "ALG-PRF-2",
        "fit": {
            "status": "CONVERGED" if res.success else "SUBOPTIMAL",
            "r_squared": r2,
            "goodness_of_fit": "HIGH" if r2 >= 0.92 else ("MODERATE" if r2 >= 0.75 else "LOW"),
            "point_estimates": {
                "baseline": float(theta_hat[0]),
                "maximum_response": float(theta_hat[1]),
                "midpoint_log10_ec50": float(theta_hat[2]),
                "slope": float(theta_hat[3]),
            },
        },
        "plateau_unobserved_above_ec50": plateau_unobserved,
        "jacobian_diagnostics": jac_diag,
        "profile_intervals": profile_intervals,
        "fibre_diameters": diameters,
        "parameters": statuses,
        "scientific_status": {
            "reliable_parameter_interpretation": all_ident,
        },
        "applicable_rules": rules,
    }


def calculate_curve_auc(concentrations_m: list[float], responses: list[float]) -> float:
    c = np.asarray(concentrations_m, dtype=np.float64)
    y = np.asarray(responses, dtype=np.float64)
    if c.size < 2 or c.size != y.size or np.any(c <= 0.0):
        raise EpistemicInvariantError("calculate_curve_auc requires >= 2 positive concentrations.")
    order = np.argsort(c)
    log_c = np.log10(c[order])
    return float(np.trapezoid(y[order], log_c))
