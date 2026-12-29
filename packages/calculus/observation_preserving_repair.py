"""`NEW-21` (`ALG-OPSR-1`) — Observation-Preserving Scientific Repair (`XXIII-E`, `Em09-A`, `SEP-126`).

Given a model state x violating a linear consistency requirement C x = b while its observation O x = y
must remain invariant, computes the minimum-Euclidean-norm correction v* in ker(O) solving C v = b - C x
when b - C x in ran(C N) (where N is an orthonormal basis of ker(O)), permanently recording
`original_model_identified = False` (`L7-017`, `L7-018`, `SEP-126`).
"""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_observation_preserving_repair(
    observation_operator: list[list[float]] | np.ndarray,
    constraint_matrix: list[list[float]] | np.ndarray,
    constraint_rhs: list[float] | np.ndarray,
    current_model_state: list[float] | np.ndarray,
    rcond: float = 1e-10,
) -> dict[str, object]:
    """Find minimum-norm nullspace correction v* in ker(O) enforcing C(x + v*) == b without altering O x."""
    o_mat = np.asarray(observation_operator, dtype=np.float64)
    c_mat = np.asarray(constraint_matrix, dtype=np.float64)
    if c_mat.ndim == 1:
        c_mat = c_mat.reshape(1, -1)
    b_vec = np.asarray(constraint_rhs, dtype=np.float64)
    x_vec = np.asarray(current_model_state, dtype=np.float64)

    if o_mat.ndim != 2 or c_mat.ndim != 2 or b_vec.ndim != 1 or x_vec.ndim != 1:
        raise EpistemicInvariantError("Invalid tensor dimensions in compute_observation_preserving_repair.")
    n_dim = int(x_vec.size)
    if n_dim == 0 or o_mat.shape[1] != n_dim or c_mat.shape[1] != n_dim or c_mat.shape[0] != b_vec.size:
        raise EpistemicInvariantError("Incompatible state/constraint/observation dimensions.")
    if not (np.isfinite(o_mat).all() and np.isfinite(c_mat).all() and np.isfinite(b_vec).all() and np.isfinite(x_vec).all()):
        raise EpistemicInvariantError("All matrices and vectors must be finite.")
    if not (0.0 < rcond < 1.0):
        raise EpistemicInvariantError("rcond must lie in (0, 1).")

    defect = b_vec - (c_mat @ x_vec)
    initial_defect_norm = float(np.linalg.norm(defect, ord=2))
    scale_ref = max(1.0, float(np.linalg.norm(b_vec, ord=2)), float(np.linalg.norm(c_mat @ x_vec, ord=2)))

    if initial_defect_norm <= 10.0 * rcond * scale_ref:
        # Check whether ker(O) cap ker(C) is non-trivial for uniqueness of compatible repaired state
        joint_oc = np.vstack([o_mat, c_mat])
        s_oc = np.linalg.svd(joint_oc, compute_uv=False)
        tol_oc = rcond * float(s_oc[0]) if float(s_oc[0]) > 0.0 else rcond
        unique_rep = int(np.sum(s_oc > tol_oc)) == n_dim
        return {
            "algorithm_id": "ALG-OPSR-1",
            "feasible": True,
            "observations_preserved": True,
            "correction_vector": [0.0] * n_dim,
            "repaired_state": x_vec.tolist(),
            "correction_norm": 0.0,
            "observation_shift_norm": 0.0,
            "post_repair_constraint_residual_norm": initial_defect_norm,
            "repaired_model_unique": unique_rep,
            "original_model_identified": False,
            "scientific_status": "CONDITIONAL",
            "source_sheets": ["XXIII-E", "Em09-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-126"],
            "bar_increment": 0,
        }

    _, svals, vt = np.linalg.svd(o_mat, full_matrices=True)
    tol_o = rcond * float(svals[0]) if (svals.size > 0 and float(svals[0]) > 0.0) else rcond
    rank_o = int(np.sum(svals > tol_o))
    n_basis = vt[rank_o:, :].T  # shape (n_dim, null_dim), orthonormal columns

    if n_basis.shape[1] == 0:
        return {
            "algorithm_id": "ALG-OPSR-1",
            "feasible": False,
            "observations_preserved": True,
            "correction_vector": None,
            "repaired_state": None,
            "correction_norm": None,
            "observation_shift_norm": None,
            "post_repair_constraint_residual_norm": initial_defect_norm,
            "repaired_model_unique": False,
            "original_model_identified": False,
            "obstruction": "EMPTY_OBSERVATION_NULLSPACE_BLOCKS_REPAIR",
            "scientific_status": "INCOMPATIBLE",
            "source_sheets": ["XXIII-E", "Em09-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-126"],
            "bar_increment": 0,
        }

    cn = c_mat @ n_basis
    cn_pinv = np.linalg.pinv(cn, rcond=rcond)
    z_star = cn_pinv @ defect
    v_star = n_basis @ z_star
    x_rep = x_vec + v_star

    post_defect = float(np.linalg.norm(b_vec - (c_mat @ x_rep), ord=2))
    obs_shift = float(np.linalg.norm(o_mat @ v_star, ord=2))
    feasible = post_defect <= (100.0 * rcond * scale_ref)

    if not feasible:
        return {
            "algorithm_id": "ALG-OPSR-1",
            "feasible": False,
            "observations_preserved": False,
            "correction_vector": None,
            "repaired_state": None,
            "correction_norm": None,
            "observation_shift_norm": None,
            "post_repair_constraint_residual_norm": post_defect,
            "repaired_model_unique": False,
            "original_model_identified": False,
            "obstruction": "CONSTRAINT_DEFECT_OUTSIDE_OBSERVATION_NULLSPACE_IMAGE",
            "scientific_status": "INCOMPATIBLE",
            "source_sheets": ["XXIII-E", "Em09-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-126"],
            "bar_increment": 0,
        }

    s_cn = np.linalg.svd(cn, compute_uv=False)
    tol_cn = rcond * float(s_cn[0]) if (s_cn.size > 0 and float(s_cn[0]) > 0.0) else rcond
    rank_cn = int(np.sum(s_cn > tol_cn))
    unique_rep = rank_cn == int(n_basis.shape[1])

    return {
        "algorithm_id": "ALG-OPSR-1",
        "feasible": True,
        "observations_preserved": obs_shift <= (100.0 * rcond * max(1.0, float(np.linalg.norm(o_mat, ord=2)))),
        "correction_vector": v_star.tolist(),
        "repaired_state": x_rep.tolist(),
        "correction_norm": float(np.linalg.norm(v_star, ord=2)),
        "observation_shift_norm": obs_shift,
        "post_repair_constraint_residual_norm": post_defect,
        "repaired_model_unique": unique_rep,
        "original_model_identified": False,
        "scientific_status": "CONDITIONAL",
        "source_sheets": ["XXIII-E", "Em09-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-126"],
        "bar_increment": 0,
    }
