"""`NEW-15` (`ALG-NIW-1`) — Constructive Non-Identifiability Witness Generator
(`Em07-A`, `Math05-C`, `SEP-121`, `SEP-122`).

Given observation operator O and target operator Q, constructs an explicit admissible witness pair
(x_+, x_-) such that O x_+ == O x_- while Q x_+ != Q x_- whenever ker(O) is not contained in ker(Q).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def generate_nonidentifiability_witness_pair(
    observation_operator: list[list[float]] | np.ndarray,
    target_operator: list[list[float]] | list[float] | np.ndarray,
    reference_state: list[float] | np.ndarray | None = None,
    box_bounds: tuple[list[float] | np.ndarray, list[float] | np.ndarray] | None = None,
    step_scale: float = 1.0,
    rcond: float = 1e-10,
) -> dict[str, object]:
    """Construct maximal target-separating observation-preserving witnesses x_+ = x_0 + t v, x_- = x_0 - t v."""
    o_mat = np.asarray(observation_operator, dtype=np.float64)
    q_raw = np.asarray(target_operator, dtype=np.float64)
    q_mat = q_raw.reshape(1, -1) if q_raw.ndim == 1 else q_raw

    if o_mat.ndim != 2 or q_mat.ndim != 2 or o_mat.shape[1] == 0 or o_mat.shape[1] != q_mat.shape[1]:
        raise EpistemicInvariantError("observation_operator and target_operator must share positive column dimension.")
    if not (np.isfinite(o_mat).all() and np.isfinite(q_mat).all()):
        raise EpistemicInvariantError("Operators must be finite.")
    if not math.isfinite(step_scale) or step_scale <= 0.0 or not (0.0 < rcond < 1.0):
        raise EpistemicInvariantError("step_scale > 0 and rcond in (0, 1) required.")

    n_dim = int(o_mat.shape[1])
    if reference_state is None:
        x0 = np.zeros(n_dim, dtype=np.float64)
    else:
        x0 = np.asarray(reference_state, dtype=np.float64)
        if x0.shape != (n_dim,) or not np.isfinite(x0).all():
            raise EpistemicInvariantError("reference_state must be finite 1D vector of length n_dim.")

    lb_arr: np.ndarray | None = None
    ub_arr: np.ndarray | None = None
    if box_bounds is not None:
        lb_arr = np.asarray(box_bounds[0], dtype=np.float64)
        ub_arr = np.asarray(box_bounds[1], dtype=np.float64)
        if lb_arr.shape != (n_dim,) or ub_arr.shape != (n_dim,) or np.any(lb_arr > ub_arr):
            raise EpistemicInvariantError("Invalid box_bounds shapes or lb > ub.")
        if np.any(x0 < lb_arr - 1e-12) or np.any(x0 > ub_arr + 1e-12):
            raise EpistemicInvariantError("reference_state violates declared box_bounds.")

    _, svals, vt = np.linalg.svd(o_mat, full_matrices=True)
    tol = rcond * float(svals[0]) if (svals.size > 0 and float(svals[0]) > 0.0) else rcond
    rank_o = int(np.sum(svals > tol))
    null_basis = vt[rank_o:, :].T  # shape (n_dim, null_dim)

    if null_basis.shape[1] == 0:
        return {
            "algorithm_id": "ALG-NIW-1",
            "witness_found": False,
            "unit_norm_target_defect": 0.0,
            "witness_plus": None,
            "witness_minus": None,
            "observation_discrepancy": 0.0,
            "target_discrepancy": 0.0,
            "constraints_verified": True,
            "scientific_status": "VERIFIED",
            "source_sheets": ["Em07-A", "Math05-C"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-121", "SEP-122"],
            "bar_increment": 0,
        }

    qn = q_mat @ null_basis
    _, s_qn, vt_qn = np.linalg.svd(qn, full_matrices=False)
    unit_defect = float(s_qn[0]) if s_qn.size > 0 else 0.0
    q_scale = max(float(np.linalg.norm(q_mat, ord=2)), 1.0)

    if unit_defect <= 10.0 * rcond * q_scale:
        return {
            "algorithm_id": "ALG-NIW-1",
            "witness_found": False,
            "unit_norm_target_defect": unit_defect,
            "witness_plus": None,
            "witness_minus": None,
            "observation_discrepancy": 0.0,
            "target_discrepancy": 0.0,
            "constraints_verified": True,
            "scientific_status": "VERIFIED",
            "source_sheets": ["Em07-A", "Math05-C"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-121", "SEP-122"],
            "bar_increment": 0,
        }

    v_dir = null_basis @ vt_qn[0, :]
    v_dir = v_dir / max(float(np.linalg.norm(v_dir)), 1e-15)

    t_eff = float(step_scale)
    if lb_arr is not None and ub_arr is not None:
        for coord in range(n_dim):
            vc = abs(float(v_dir[coord]))
            if vc > 1e-15:
                slack = min(float(x0[coord] - lb_arr[coord]), float(ub_arr[coord] - x0[coord]))
                t_eff = min(t_eff, max(0.0, slack / vc))

    if t_eff <= 1e-14:
        return {
            "algorithm_id": "ALG-NIW-1",
            "witness_found": False,
            "unit_norm_target_defect": unit_defect,
            "witness_plus": None,
            "witness_minus": None,
            "observation_discrepancy": 0.0,
            "target_discrepancy": 0.0,
            "constraints_verified": True,
            "obstruction": "BOUNDARY_ACTIVE_BLOCKS_SYMMETRIC_NULL_PERTURBATION",
            "scientific_status": "CONDITIONAL",
            "source_sheets": ["Em07-A", "Math05-C"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-122"],
            "bar_increment": 0,
        }

    x_plus = x0 + t_eff * v_dir
    x_minus = x0 - t_eff * v_dir
    obs_disc = float(np.linalg.norm((o_mat @ x_plus) - (o_mat @ x_minus), ord=2))
    tgt_disc = float(np.linalg.norm((q_mat @ x_plus) - (q_mat @ x_minus), ord=2))
    constraints_ok = True
    if lb_arr is not None and ub_arr is not None:
        constraints_ok = bool(
            np.all(x_plus >= lb_arr - 1e-10)
            and np.all(x_plus <= ub_arr + 1e-10)
            and np.all(x_minus >= lb_arr - 1e-10)
            and np.all(x_minus <= ub_arr + 1e-10)
        )

    return {
        "algorithm_id": "ALG-NIW-1",
        "witness_type": "OBSERVATION_PRESERVING_PAIR",
        "witness_found": True,
        "unit_norm_target_defect": unit_defect,
        "nullspace_direction": v_dir.tolist(),
        "step_amplitude": t_eff,
        "witness_plus": x_plus.tolist(),
        "witness_minus": x_minus.tolist(),
        "observation_discrepancy": obs_disc,
        "target_discrepancy": tgt_disc,
        "constraints_verified": constraints_ok,
        "scientific_status": "NOT_IDENTIFIABLE",
        "source_sheets": ["Em07-A", "Math05-C"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-121", "SEP-122"],
        "bar_increment": 0,
    }
