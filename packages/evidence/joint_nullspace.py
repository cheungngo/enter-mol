"""`NEW-19` (`ALG-JEND-1`) — Joint Evidence Nullspace and Duplication Auditor
(`Fibre-Res-A`, `Math05-B`, `ST4b-Supply-A`, `SEP-061`, `SEP-125`).

Separates four non-interchangeable quantities across multi-source evidence portfolios:
1. Structural novelty: rank(O_existing oplus O_i) - rank(O_existing).
2. Statistical precision gain: trace(O_i^T O_i) (positive even for exact replicate operators!).
3. Provenance independence: explicit witness/audit flag (never inferred from operator matrices!).
4. Target-specific information gain: reduction in target nullspace defect D_Q.
"""
from __future__ import annotations

import numpy as np

from entermol.calculus.recovery import audit_linear_operator_recoverability
from entermol.core.schemas.lifted import EpistemicInvariantError


def _matrix_rank_scaled(mat: np.ndarray, rcond: float) -> int:
    if mat.size == 0 or mat.shape[0] == 0:
        return 0
    svals = np.linalg.svd(mat, compute_uv=False)
    tol = rcond * float(svals[0]) if float(svals[0]) > 0.0 else rcond
    return int(np.sum(svals > tol))


def audit_joint_evidence_nullspace(
    existing_operators: list[list[list[float]] | np.ndarray],
    candidate_operators: dict[str, list[list[float]] | np.ndarray],
    provenance_independent_flags: dict[str, bool | None] | None = None,
    target_operator: list[list[float]] | list[float] | np.ndarray | None = None,
    rcond: float = 1e-10,
) -> dict[str, object]:
    """Audit joint nullspace intersection ker(O_joint) = cap_i ker(O_i) and per-source structural novelty."""
    if not candidate_operators:
        raise EpistemicInvariantError("candidate_operators must be non-empty.")
    if not (0.0 < rcond < 1.0):
        raise EpistemicInvariantError("rcond must lie in (0, 1).")

    cand_mats = {k: np.asarray(v, dtype=np.float64) for k, v in candidate_operators.items()}
    first_mat = next(iter(cand_mats.values()))
    if first_mat.ndim != 2 or first_mat.shape[1] == 0:
        raise EpistemicInvariantError("Operators must be 2D matrices with positive column dimension.")
    n_dim = int(first_mat.shape[1])

    for k, m in cand_mats.items():
        if m.ndim != 2 or m.shape[0] == 0 or m.shape[1] != n_dim or not np.isfinite(m).all():
            raise EpistemicInvariantError(f"Candidate operator {k!r} has invalid shape or non-finite entries.")

    exist_list = [np.asarray(m, dtype=np.float64) for m in existing_operators]
    for m in exist_list:
        if m.ndim != 2 or m.shape[1] != n_dim or not np.isfinite(m).all():
            raise EpistemicInvariantError("Existing operator has mismatched column dimension or non-finite entries.")

    o_existing = np.vstack(exist_list) if exist_list else np.zeros((0, n_dim), dtype=np.float64)
    base_rank = _matrix_rank_scaled(o_existing, rcond=rcond)

    base_target_defect: float | None = None
    if target_operator is not None and o_existing.shape[0] > 0:
        base_rec = audit_linear_operator_recoverability(o_existing, target_operator, rcond=rcond)
        base_target_defect = float(base_rec["target_nullspace_defect"])  # type: ignore[arg-type]
    elif target_operator is not None:
        q_arr = np.asarray(target_operator, dtype=np.float64)
        q_mat = q_arr.reshape(1, -1) if q_arr.ndim == 1 else q_arr
        base_target_defect = float(np.linalg.norm(q_mat, ord=2))

    per_candidate: dict[str, dict[str, object]] = {}
    for name in sorted(cand_mats.keys()):
        oi = cand_mats[name]
        stacked = np.vstack([o_existing, oi]) if o_existing.shape[0] > 0 else oi
        new_rank = _matrix_rank_scaled(stacked, rcond=rcond)
        novelty = max(0, new_rank - base_rank)
        precision_trace_gain = float(np.sum(oi * oi))
        prov_flag = None if provenance_independent_flags is None else provenance_independent_flags.get(name)

        tgt_gain: float | None = None
        if target_operator is not None and base_target_defect is not None:
            rec_i = audit_linear_operator_recoverability(stacked, target_operator, rcond=rcond)
            tgt_gain = max(0.0, base_target_defect - float(rec_i["target_nullspace_defect"]))  # type: ignore[arg-type]

        per_candidate[name] = {
            "structural_rank_novelty": novelty,
            "adds_structural_dimensions": novelty > 0,
            "statistical_fisher_trace_gain": precision_trace_gain,
            "reduces_stochastic_uncertainty_under_iid": precision_trace_gain > 0.0,
            "provenance_independent": prov_flag,
            "target_nullspace_defect_reduction": tgt_gain,
        }

    all_blocks = exist_list + [cand_mats[k] for k in sorted(cand_mats.keys())]
    o_joint = np.vstack(all_blocks)
    joint_rank = _matrix_rank_scaled(o_joint, rcond=rcond)
    joint_null_dim = n_dim - joint_rank

    return {
        "algorithm_id": "ALG-JEND-1",
        "state_dimension": n_dim,
        "existing_rank": base_rank,
        "existing_nullspace_dimension": n_dim - base_rank,
        "joint_all_sources_rank": joint_rank,
        "joint_nullspace_dimension": joint_null_dim,
        "candidates": per_candidate,
        "source_sheets": ["Fibre-Res-A", "Math05-B", "ST4b-Supply-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-061", "SEP-125"],
        "bar_increment": 0,
    }
