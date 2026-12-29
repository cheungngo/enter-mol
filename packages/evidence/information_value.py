"""Obstruction-Aware Evidence Ranking & Whitened Schur-Complement Fisher Experimental Design
(`ALG-VOI-2`, `UPG-07`, `UPG-22`, Section 6.3 correction, `SEP-061`, `SEP-068`, `SEP-107`, `SEP-132`).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import numpy as np

from entermol.calculus.recovery import audit_linear_operator_recoverability
from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class CandidateEvidenceSource:
    source_id: str
    description: str
    target_bottleneck: str
    expected_loss_before: float
    expected_loss_after: float
    acquisition_cost: float
    shared_lineage_redundancy: float = 0.0  # in [0, 1]; 1.0 = exact duplicate of existing dataset
    supplies_missing_premise: bool = False
    observation_operator: tuple[tuple[float, ...], ...] | None = None


def rank_evidence_acquisition_candidates(
    candidates: list[CandidateEvidenceSource],
    cost_epsilon: float = 1e-6,
    baseline_observation_operator: list[list[float]] | np.ndarray | None = None,
    target_operator: list[list[float]] | list[float] | np.ndarray | None = None,
) -> list[dict[str, object]]:
    """Rank proposed evidence additions at full float64 precision with structural-obstruction & stability diagnostics (`UPG-22`)."""
    if not candidates or cost_epsilon <= 0.0:
        raise EpistemicInvariantError("Requires non-empty candidates and positive cost_epsilon.")

    base_diag = None
    base_op_arr = None
    if baseline_observation_operator is not None and target_operator is not None:
        base_op_arr = np.asarray(baseline_observation_operator, dtype=np.float64)
        base_diag = audit_linear_operator_recoverability(base_op_arr, target_operator)

    scored: list[dict[str, object]] = []
    for c in candidates:
        if c.acquisition_cost < 0.0 or not (0.0 <= c.shared_lineage_redundancy <= 1.0):
            raise EpistemicInvariantError(f"Invalid cost or redundancy on candidate {c.source_id!r}.")
        raw_voi = max(0.0, float(c.expected_loss_before) - float(c.expected_loss_after))
        independent_voi = raw_voi * (1.0 - float(c.shared_lineage_redundancy))
        voi_c = independent_voi / (float(c.acquisition_cost) + float(cost_epsilon))

        delta_dq: float | None = None
        delta_kq: float | None = None
        removes_obstruction = False
        reduces_amplification = False

        if base_diag is not None and base_op_arr is not None and target_operator is not None and c.observation_operator is not None:
            cand_op = np.asarray(c.observation_operator, dtype=np.float64)
            joint_op = np.vstack([base_op_arr, cand_op])
            joint_diag = audit_linear_operator_recoverability(joint_op, target_operator)
            d_before = float(base_diag["target_nullspace_defect"])  # type: ignore[arg-type]
            d_after = float(joint_diag["target_nullspace_defect"])  # type: ignore[arg-type]
            delta_dq = max(0.0, d_before - d_after)
            removes_obstruction = (not bool(base_diag["algebraic_identifiability"])) and bool(joint_diag["algebraic_identifiability"])
            if bool(base_diag["algebraic_identifiability"]) and bool(joint_diag["algebraic_identifiability"]):
                k_before = float(base_diag["stability_constant"])  # type: ignore[arg-type]
                k_after = float(joint_diag["stability_constant"])  # type: ignore[arg-type]
                delta_kq = max(0.0, k_before - k_after)
                reduces_amplification = delta_kq > 1e-12

        is_dup = math.isclose(c.shared_lineage_redundancy, 1.0, abs_tol=1e-12)
        scored.append(
            {
                "source_id": c.source_id,
                "description": c.description,
                "target_bottleneck": c.target_bottleneck,
                "raw_expected_voi": raw_voi,
                "shared_lineage_redundancy": float(c.shared_lineage_redundancy),
                "lineage_adjusted_voi": independent_voi,
                "acquisition_cost": float(c.acquisition_cost),
                "cost_adjusted_voi": voi_c,
                "delta_target_nullspace_defect": delta_dq,
                "delta_stability_constant": delta_kq,
                "evidence_value": {
                    "removes_structural_obstruction": removes_obstruction,
                    "reduces_noise_amplification": reduces_amplification,
                    "reduces_expected_loss": independent_voi > 0.0,
                    "supplies_missing_premise": bool(c.supplies_missing_premise),
                    "duplicates_existing_evidence": is_dup,
                },
                "is_observed_gain": False,
                "applicable_rules": ["SEP-061", "SEP-068", "SEP-088"],
            }
        )

    # Obstruction-aware lexicographic priority: structural obstruction removal first, then full-precision cost_adjusted_voi
    scored.sort(
        key=lambda r: (
            bool(r["evidence_value"]["removes_structural_obstruction"]),  # type: ignore[index]
            float(r["cost_adjusted_voi"]),  # type: ignore[arg-type]
        ),
        reverse=True,
    )
    return scored


def projected_schur_fisher_matrix(
    target_jacobian: np.ndarray,
    nuisance_jacobian: np.ndarray,
    noise_variances: np.ndarray | None = None,
    rcond: float = 1e-10,
) -> np.ndarray:
    """`Em13-A` Whitened Schur-complement Fisher matrix I_{theta | eta} = J_t^T W (I - P_W(J_n)) J_t."""
    jt = np.asarray(target_jacobian, dtype=np.float64)
    jn = np.asarray(nuisance_jacobian, dtype=np.float64)
    if jt.ndim != 2 or jn.ndim != 2 or jt.shape[0] != jn.shape[0]:
        raise EpistemicInvariantError("Target and nuisance Jacobians must be 2D with equal row counts.")
    m = jt.shape[0]
    if m == 0:
        return np.zeros((jt.shape[1], jt.shape[1]), dtype=np.float64)
    if noise_variances is None:
        w_sqrt = np.ones(m, dtype=np.float64)
    else:
        nv = np.asarray(noise_variances, dtype=np.float64)
        if nv.shape != (m,) or np.any(nv <= 0.0) or not np.isfinite(nv).all():
            raise EpistemicInvariantError("noise_variances must be positive finite 1D vector matching row count.")
        w_sqrt = 1.0 / np.sqrt(nv)

    jt_w = jt * w_sqrt[:, None]
    jn_w = jn * w_sqrt[:, None]
    if jn_w.shape[1] == 0:
        return jt_w.T @ jt_w

    itt = jt_w.T @ jt_w
    itn = jt_w.T @ jn_w
    inn = jn_w.T @ jn_w
    inn_pinv = np.linalg.pinv(inn, rcond=rcond)
    schur = itt - itn @ inn_pinv @ itn.T
    # Symmetrize numerical roundoff
    return 0.5 * (schur + schur.T)


def design_nuisance_projected_fisher_experiments(
    candidate_target_jacobians: list[list[list[float]] | np.ndarray],
    candidate_nuisance_jacobians: list[list[list[float]] | np.ndarray],
    batch_size: int,
    prior_precision_gamma: float = 1.0,
    exact_max_candidates: int = 12,
    bernoulli_theta_for_qfi_ceiling: float | None = None,
) -> dict[str, object]:
    """`Em13-A` & `En10-QFI-A` Batch Experimental Design with `Section 6.3` non-submodularity correction.

    Because Schur-complement nuisance projection can exhibit supermodular complementarity
    (e.g. y_1 = theta + eta, y_2 = theta - eta -> f({1}) = f({2}) = 0 < f({1,2})), this engine:
    - Uses exact subset enumeration whenever len(candidates) <= exact_max_candidates.
    - Explicitly labels greedy selection on larger candidate pools as `HEURISTIC_NON_SUBMODULAR`
      with `submodularity_guaranteed = False` (`SEP-132`).
    """
    n_cand = len(candidate_target_jacobians)
    if n_cand == 0 or n_cand != len(candidate_nuisance_jacobians):
        raise EpistemicInvariantError("Non-empty matched target and nuisance Jacobian lists required.")
    if isinstance(batch_size, bool) or not (1 <= batch_size <= n_cand):
        raise EpistemicInvariantError("batch_size must lie in [1, len(candidates)].")
    if not math.isfinite(prior_precision_gamma) or prior_precision_gamma <= 0.0:
        raise EpistemicInvariantError("prior_precision_gamma must be finite and > 0.")

    t_blocks = [np.asarray(b, dtype=np.float64) for b in candidate_target_jacobians]
    n_blocks = [np.asarray(b, dtype=np.float64) for b in candidate_nuisance_jacobians]
    p_dim = t_blocks[0].shape[1]
    q_dim = n_blocks[0].shape[1]
    for tb, nb in zip(t_blocks, n_blocks):
        if tb.ndim != 2 or nb.ndim != 2 or tb.shape[0] != nb.shape[0] or tb.shape[1] != p_dim or nb.shape[1] != q_dim:
            raise EpistemicInvariantError("Inconsistent Jacobian block dimensions across candidate experiments.")

    eye_p = np.eye(p_dim, dtype=np.float64)

    def _objective(indices: tuple[int, ...]) -> tuple[float, np.ndarray]:
        if not indices:
            return 0.0, np.zeros((p_dim, p_dim), dtype=np.float64)
        jt_s = np.vstack([t_blocks[i] for i in indices])
        jn_s = np.vstack([n_blocks[i] for i in indices])
        fim = projected_schur_fisher_matrix(jt_s, jn_s)
        eigvals = np.maximum(0.0, np.linalg.eigvalsh(fim))
        val = 0.5 * float(np.sum(np.log1p(prior_precision_gamma * eigvals)))
        return val, fim

    # Detect pairwise supermodular complementarity witness: f({i}) + f({j}) < f({i, j})
    single_vals = [_objective((i,))[0] for i in range(n_cand)]
    complementarity_detected = False
    for i in range(min(n_cand, 10)):
        for j in range(i + 1, min(n_cand, 10)):
            f_ij, _ = _objective((i, j))
            if single_vals[i] + single_vals[j] < f_ij - 1e-9:
                complementarity_detected = True
                break
        if complementarity_detected:
            break

    if n_cand <= exact_max_candidates:
        best_indices: tuple[int, ...] = ()
        best_obj = -1.0
        best_fim = np.zeros((p_dim, p_dim), dtype=np.float64)
        for comb in itertools.combinations(range(n_cand), batch_size):
            v, fim = _objective(comb)
            if v > best_obj + 1e-12:
                best_obj = v
                best_indices = comb
                best_fim = fim
        solver = "EXACT_SUBSET_ENUMERATION"
        approx_guaranteed: bool | None = True
    else:
        chosen: list[int] = []
        rem = list(range(n_cand))
        curr = 0.0
        best_fim = np.zeros((p_dim, p_dim), dtype=np.float64)
        for _ in range(batch_size):
            best_i = rem[0]
            best_v = -1.0
            best_f = best_fim
            for cand_i in rem:
                v, fim = _objective(tuple(chosen + [cand_i]))
                if v > best_v:
                    best_v = v
                    best_i = cand_i
                    best_f = fim
            chosen.append(best_i)
            rem.remove(best_i)
            curr = best_v
            best_fim = best_f
        best_indices = tuple(chosen)
        best_obj = curr
        solver = "HEURISTIC_NON_SUBMODULAR_GREEDY"
        approx_guaranteed = False

    min_eig = float(np.min(np.linalg.eigvalsh(best_fim)))
    blind = min_eig <= 1e-10

    qfi_ceiling = None
    if bernoulli_theta_for_qfi_ceiling is not None:
        th = float(bernoulli_theta_for_qfi_ceiling)
        if not (0.0 < th < 1.0):
            raise EpistemicInvariantError("bernoulli_theta_for_qfi_ceiling must lie in (0, 1).")
        qfi_ceiling = float(batch_size) / (th * (1.0 - th))

    return {
        "algorithm_id": "ALG-VOI-2",
        "solver_method": solver,
        "submodularity_guaranteed": False,
        "exact_optimality_guaranteed": approx_guaranteed,
        "complementarity_synergy_detected": complementarity_detected,
        "selected_experiment_indices": list(best_indices),
        "projected_d_optimality_value": best_obj,
        "projected_fisher_min_eigenvalue": max(0.0, min_eig),
        "fisher_blind_to_target": blind,
        "adaptive_qfi_ceiling": qfi_ceiling,
        "scientific_status": "NOT_IDENTIFIABLE" if blind else ("VERIFIED" if approx_guaranteed else "CONDITIONAL"),
        "source_sheets": ["Em13-A", "En10-QFI-A", "Math07-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-107", "SEP-132"],
        "bar_increment": 0,
    }
