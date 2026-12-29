"""`NEW-02` (`ALG-FHJF-1`) — Fréchet–Hoeffding & Exact Coupling Marginal-to-Joint Fibre Envelope
(`Big-Obs-Fibre-A` `thm:OF-ancillary`, `Fibre-Res-A`, Section 6.2 atomic correction, `SEP-113`).

Solves the exact discrete Kantorovich coupling LP for empirical distributions with atoms (`L7-013`)
and computes exact quantile-grid Fréchet–Hoeffding covariance and Makarov–Rüschendorf exceedance bounds
on large cohorts without silently assuming independence of unpaired target and off-target assays.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from entermol.core.schemas.lifted import EpistemicInvariantError


def _compress_empirical_atoms(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    uniq, counts = np.unique(values, return_counts=True)
    probs = counts.astype(np.float64) / float(values.size)
    return uniq.astype(np.float64), probs


def _exact_coupling_exceedance_lp(
    atoms_a: np.ndarray,
    probs_a: np.ndarray,
    atoms_b: np.ndarray,
    probs_b: np.ndarray,
    delta: float,
    strict: bool = False,
) -> tuple[float, float]:
    """Exact discrete transport LP solving min/max_{pi in Pi(p, q)} sum_{i,j} 1[a_i - b_j >= delta] pi_{ij}."""
    ma = int(atoms_a.size)
    mb = int(atoms_b.size)
    diff = atoms_a[:, None] - atoms_b[None, :]
    if strict:
        ind = (diff > delta + 1e-15).astype(np.float64).ravel()
    else:
        ind = (diff >= delta - 1e-15).astype(np.float64).ravel()

    n_vars = ma * mb
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i in range(ma):
        for j in range(mb):
            rows.append(i)
            cols.append(i * mb + j)
            data.append(1.0)
    for j in range(mb):
        for i in range(ma):
            rows.append(ma + j)
            cols.append(i * mb + j)
            data.append(1.0)

    a_eq = csr_matrix((data, (rows, cols)), shape=(ma + mb, n_vars))
    b_eq = np.concatenate([probs_a, probs_b])

    res_min = linprog(ind, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    res_max = linprog(-ind, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    if not (res_min.success and res_max.success):
        raise EpistemicInvariantError("Coupling LP failed to converge in audit_frechet_joint_selectivity.")
    p_min = min(1.0, max(0.0, float(res_min.fun)))
    p_max = min(1.0, max(0.0, float(-res_max.fun)))
    return p_min, p_max


def _exact_atomic_dual_exceedance(
    atoms_a: np.ndarray,
    probs_a: np.ndarray,
    atoms_b: np.ndarray,
    probs_b: np.ndarray,
    delta: float,
    strict: bool = False,
) -> tuple[float, float]:
    """Exact Strassen / Makarov-Rüschendorf dual formula respecting discrete atoms for large cohorts.

    For non-strict event E = {A - B >= delta}:
      min_{pi} P(A - B >= delta) = max(0, sup_t [ P(A >= t) - P(B > t - delta) ])
      max_{pi} P(A - B >= delta) = min(1, 1 + inf_t [ P(A >= t) - P(B >= t - delta) ])  -- evaluated over all jump points!
      More symmetrically via E^c = {B - A > -delta}: min P(E) = 1 - max P(E^c).
    """
    # Candidate thresholds around all atoms a_i and b_j + delta
    eps = 1e-11 * max(1.0, float(np.max(np.abs(atoms_a))), float(np.max(np.abs(atoms_b))), abs(delta))
    base_pts = np.unique(np.concatenate([atoms_a, atoms_b + delta]))
    grid = np.unique(np.concatenate([base_pts - eps, base_pts, base_pts + eps]))

    # Precompute CDF / survival via searchsorted
    cum_a = np.cumsum(probs_a)
    cum_b = np.cumsum(probs_b)

    def _prob_a_ge(t: float) -> float:
        idx = int(np.searchsorted(atoms_a, t - 1e-15, side="left"))
        return 1.0 if idx == 0 else max(0.0, 1.0 - float(cum_a[idx - 1]))

    def _prob_a_gt(t: float) -> float:
        idx = int(np.searchsorted(atoms_a, t + 1e-15, side="right"))
        return 1.0 if idx == 0 else max(0.0, 1.0 - float(cum_a[idx - 1]))

    def _prob_b_gt(s: float) -> float:
        idx = int(np.searchsorted(atoms_b, s + 1e-15, side="right"))
        return 1.0 if idx == 0 else max(0.0, 1.0 - float(cum_b[idx - 1]))

    def _prob_b_ge(s: float) -> float:
        idx = int(np.searchsorted(atoms_b, s - 1e-15, side="left"))
        return 1.0 if idx == 0 else max(0.0, 1.0 - float(cum_b[idx - 1]))

    if not strict:
        # P_min(A - B >= delta) = max(0, sup_t [ P(A >= t) - P(B > t - delta) ])
        p_min = max(0.0, max(_prob_a_ge(float(t)) - _prob_b_gt(float(t) - delta) for t in grid))
        # Complement is {A - B < delta} <=> {B - A > -delta}:
        # P_min(B - A > -delta) = max(0, sup_s [ P(B > s) - P(A >= s + delta) ])
        p_comp_min = max(0.0, max(_prob_b_gt(float(t) - delta) - _prob_a_ge(float(t)) for t in grid))
        p_max = min(1.0, 1.0 - p_comp_min)
    else:
        # Strict {A - B > delta}:
        p_min = max(0.0, max(_prob_a_gt(float(t)) - _prob_b_ge(float(t) - delta) for t in grid))
        p_comp_min = max(0.0, max(_prob_b_ge(float(t) - delta) - _prob_a_gt(float(t)) for t in grid))
        p_max = min(1.0, 1.0 - p_comp_min)
    return min(1.0, p_min), max(p_min, p_max)


def _exact_frechet_covariance(
    atoms_a: np.ndarray,
    probs_a: np.ndarray,
    atoms_b: np.ndarray,
    probs_b: np.ndarray,
) -> tuple[float, float]:
    """Exact Fréchet–Hoeffding comonotone & countermonotone covariance over merged empirical CDF jump breakpoints."""
    mean_a = float(np.sum(atoms_a * probs_a))
    mean_b = float(np.sum(atoms_b * probs_b))

    # Comonotone coupling integrates Q_A(u) * Q_B(u) du across merged breakpoints of cum_a and cum_b
    cum_a = np.cumsum(probs_a)
    cum_b = np.cumsum(probs_b)
    cum_b_rev = np.cumsum(probs_b[::-1])
    atoms_b_rev = atoms_b[::-1]

    breaks_co = np.unique(np.concatenate([[0.0, 1.0], cum_a, cum_b]))
    e_ab_max = 0.0
    for u0, u1 in zip(breaks_co[:-1], breaks_co[1:]):
        du = float(u1 - u0)
        if du <= 0.0:
            continue
        mid = 0.5 * float(u0 + u1)
        ia = min(int(np.searchsorted(cum_a, mid, side="left")), int(atoms_a.size) - 1)
        ib = min(int(np.searchsorted(cum_b, mid, side="left")), int(atoms_b.size) - 1)
        e_ab_max += du * float(atoms_a[ia]) * float(atoms_b[ib])

    breaks_anti = np.unique(np.concatenate([[0.0, 1.0], cum_a, cum_b_rev]))
    e_ab_min = 0.0
    for u0, u1 in zip(breaks_anti[:-1], breaks_anti[1:]):
        du = float(u1 - u0)
        if du <= 0.0:
            continue
        mid = 0.5 * float(u0 + u1)
        ia = min(int(np.searchsorted(cum_a, mid, side="left")), int(atoms_a.size) - 1)
        ib_r = min(int(np.searchsorted(cum_b_rev, mid, side="left")), int(atoms_b_rev.size) - 1)
        e_ab_min += du * float(atoms_a[ia]) * float(atoms_b_rev[ib_r])

    cov_min = e_ab_min - mean_a * mean_b
    cov_max = e_ab_max - mean_a * mean_b
    return cov_min, cov_max


def audit_frechet_joint_selectivity(
    marginal_target_a: list[float],
    marginal_offtarget_b: list[float],
    selectivity_threshold_delta: float = 1.0,
    strict_inequality: bool = False,
    lp_oracle_max_cells: int = 1600,
) -> dict[str, object]:
    """Compute sharp partial-identification bounds on Cov(Y_A, Y_B) and P(Y_A - Y_B >= delta) from unpaired marginals."""
    ya = np.asarray(marginal_target_a, dtype=np.float64)
    yb = np.asarray(marginal_offtarget_b, dtype=np.float64)
    if ya.ndim != 1 or yb.ndim != 1 or ya.size == 0 or yb.size == 0:
        raise EpistemicInvariantError("marginal_target_a and marginal_offtarget_b must be non-empty 1D sequences.")
    if not (np.isfinite(ya).all() and np.isfinite(yb).all()) or not math.isfinite(selectivity_threshold_delta):
        raise EpistemicInvariantError("All marginal values and selectivity_threshold_delta must be finite.")

    atoms_a, probs_a = _compress_empirical_atoms(ya)
    atoms_b, probs_b = _compress_empirical_atoms(yb)
    cov_min, cov_max = _exact_frechet_covariance(atoms_a, probs_a, atoms_b, probs_b)

    if int(atoms_a.size) * int(atoms_b.size) <= lp_oracle_max_cells:
        p_min, p_max = _exact_coupling_exceedance_lp(
            atoms_a, probs_a, atoms_b, probs_b, float(selectivity_threshold_delta), strict=strict_inequality
        )
        solver = "EXACT_KANTOROVICH_COUPLING_LP"
    else:
        p_min, p_max = _exact_atomic_dual_exceedance(
            atoms_a, probs_a, atoms_b, probs_b, float(selectivity_threshold_delta), strict=strict_inequality
        )
        solver = "EXACT_ATOMIC_STRASSEN_DUAL"

    # Naive independence plug-in for comparison (demonstrating why assuming independence is invalid!)
    diff_grid = atoms_a[:, None] - atoms_b[None, :]
    ind_mask = (diff_grid > selectivity_threshold_delta) if strict_inequality else (diff_grid >= selectivity_threshold_delta - 1e-15)
    p_indep = float(np.sum((probs_a[:, None] * probs_b[None, :]) * ind_mask))

    cov_sign_unidentified = (cov_min <= 1e-12) and (cov_max >= -1e-12) and (cov_max - cov_min > 1e-12)
    point_identified = math.isclose(p_min, p_max, abs_tol=1e-12)

    return {
        "algorithm_id": "ALG-FHJF-1",
        "solver_method": solver,
        "n_marginal_a": int(ya.size),
        "n_marginal_b": int(yb.size),
        "selectivity_threshold_delta": float(selectivity_threshold_delta),
        "strict_inequality": bool(strict_inequality),
        "covariance_lower_bound": cov_min,
        "covariance_upper_bound": cov_max,
        "covariance_sign_unidentified": cov_sign_unidentified,
        "exceedance_prob_lower_bound": p_min,
        "exceedance_prob_upper_bound": p_max,
        "unverified_independence_plugin_prob": p_indep,
        "joint_law_identified": False,
        "exceedance_point_identified": point_identified,
        "scientific_status": "VERIFIED" if point_identified else "PARTIAL",
        "source_sheets": ["Big-Obs-Fibre-A", "Fibre-Res-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-113"],
        "bar_increment": 0,
    }
