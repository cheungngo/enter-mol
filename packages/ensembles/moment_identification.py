"""`NEW-18` (`ALG-EMI-1`) — Ensemble Moment Identification Engine (`Em09-B`, `Math05-B`, `SEP-072`, `SEP-127`).

Determines exact partial-identification bounds [L, U] on an ensemble property q = c^T p over all
state probability vectors p in R^N satisfying:
    p >= 0,  1^T p = 1,  l <= A p <= u,
and retains both extremizing probability distributions as explicit ambiguity witnesses.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import linprog

from entermol.core.schemas.lifted import EpistemicInvariantError


def identify_ensemble_moment_bounds(
    target_state_values: list[float] | np.ndarray | None,
    moment_operator: list[list[float]] | np.ndarray | None = None,
    moment_lower_bounds: list[float] | np.ndarray | None = None,
    moment_upper_bounds: list[float] | np.ndarray | None = None,
    approx_identification_tol: float = 1e-3,
) -> dict[str, object]:
    """Solve exact LPs min/max_{p in F} c^T p over declared finite conformational state support."""
    if target_state_values is None:
        return {
            "algorithm_id": "ALG-EMI-1",
            "scientific_status": "UNEVALUATED",
            "obstruction": "MISSING_DECLARED_STATE_SUPPORT",
            "lower_bound": None,
            "upper_bound": None,
            "applicable_rules": ["SEP-072", "SEP-127"],
            "bar_increment": 0,
        }

    c = np.asarray(target_state_values, dtype=np.float64)
    if c.ndim != 1 or c.size < 1 or not np.isfinite(c).all():
        raise EpistemicInvariantError("target_state_values must be a non-empty finite 1-D vector.")
    if not math.isfinite(approx_identification_tol) or approx_identification_tol < 0.0:
        raise EpistemicInvariantError("approx_identification_tol must be finite and >= 0.")

    n_states = int(c.size)
    a_eq = np.ones((1, n_states), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)

    a_ub_rows: list[np.ndarray] = []
    b_ub_vals: list[float] = []

    if moment_operator is not None:
        a_mat = np.asarray(moment_operator, dtype=np.float64)
        if a_mat.ndim == 1:
            a_mat = a_mat.reshape(1, -1)
        if a_mat.ndim != 2 or a_mat.shape[1] != n_states or not np.isfinite(a_mat).all():
            raise EpistemicInvariantError(f"moment_operator must have finite shape (m, {n_states}).")
        m_con = a_mat.shape[0]
        if moment_lower_bounds is None and moment_upper_bounds is None:
            raise EpistemicInvariantError("Supply moment_lower_bounds and/or moment_upper_bounds with moment_operator.")

        if moment_upper_bounds is not None:
            u_vec = np.asarray(moment_upper_bounds, dtype=np.float64)
            if u_vec.shape != (m_con,):
                raise EpistemicInvariantError("moment_upper_bounds length must match moment_operator rows.")
            for row_i in range(m_con):
                if math.isfinite(float(u_vec[row_i])):
                    a_ub_rows.append(a_mat[row_i, :])
                    b_ub_vals.append(float(u_vec[row_i]))

        if moment_lower_bounds is not None:
            l_vec = np.asarray(moment_lower_bounds, dtype=np.float64)
            if l_vec.shape != (m_con,):
                raise EpistemicInvariantError("moment_lower_bounds length must match moment_operator rows.")
            for row_i in range(m_con):
                if math.isfinite(float(l_vec[row_i])):
                    a_ub_rows.append(-a_mat[row_i, :])
                    b_ub_vals.append(-float(l_vec[row_i]))

    a_ub = np.vstack(a_ub_rows) if a_ub_rows else None
    b_ub = np.asarray(b_ub_vals, dtype=np.float64) if b_ub_vals else None

    res_min = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
    res_max = linprog(-c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")

    if not res_min.success or not res_max.success:
        return {
            "algorithm_id": "ALG-EMI-1",
            "n_states": n_states,
            "feasible": False,
            "lower_bound": None,
            "upper_bound": None,
            "identification_width": None,
            "minimizing_distribution_witness": None,
            "maximizing_distribution_witness": None,
            "scientific_status": "CONTRADICTED",
            "obstruction": "INCONSISTENT_ENSEMBLE_MOMENT_CONSTRAINTS",
            "source_sheets": ["Em09-B", "Math05-B"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-072", "SEP-127"],
            "bar_increment": 0,
        }

    lo_val = float(res_min.fun)
    hi_val = float(-res_max.fun)
    if hi_val < lo_val:
        lo_val, hi_val = 0.5 * (lo_val + hi_val), 0.5 * (lo_val + hi_val)
    width = max(0.0, hi_val - lo_val)

    if width <= 1e-11:
        status = "VERIFIED"
        ident_label = "IDENTIFIED_ON_DECLARED_SUPPORT"
    elif width <= approx_identification_tol:
        status = "CONDITIONAL"
        ident_label = "APPROXIMATELY_IDENTIFIED"
    else:
        status = "PARTIAL"
        ident_label = "PARTIALLY_IDENTIFIED"

    return {
        "algorithm_id": "ALG-EMI-1",
        "n_states": n_states,
        "feasible": True,
        "lower_bound": lo_val,
        "upper_bound": hi_val,
        "identification_width": width,
        "identification_regime": ident_label,
        "minimizing_distribution_witness": res_min.x.tolist(),
        "maximizing_distribution_witness": res_max.x.tolist(),
        "support_scope": "DECLARED_FINITE_STATES",
        "scientific_status": status,
        "source_sheets": ["Em09-B", "Math05-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-072", "SEP-127"],
        "bar_increment": 0,
    }
