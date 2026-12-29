"""EMC-III / Algorithms B & C — Molecular Recoverability Deficit (MRD 2.1), Join-Lattice Bidirectional
Decomposition, Fannes–Audenaert–Petz Continuity, Target-Specific Linear Recoverability, & Resolution Ladder (EMRL 2.1).

Enforces `ALG-007`, `ALG-008`, `ALG-010`, `ALG-020`, `UPG-02`, `UPG-17`, and `UPG-23`:
- Full IEEE-754 precision without intermediate rounding (`SEP-088`).
- `empirical_recoverability_deficit` is defined ONLY when `sigma(O) subseteq sigma(X)` holds (`SEP-086`);
  non-nested representations report `empirical_risk_contrast`, `empirical_recoverability_deficit = None`,
  AND the exact Join-Lattice Bidirectional Pythagorean pair `(deficit_join_to_o, deficit_join_to_x)` on `X vee O` (`SEP-102`).
- Sharp `Em12-B` Fannes–Audenaert conditional-entropy continuity and Bhattacharyya–Petz recovery bounds.
- `Em07-B` exact target nullspace defect `D_Q = ||Q(I - O^+ O)||_2` and noise amplification `K_Q = ||Q O^+||_2`
  separating algebraic identifiability from target-specific finite-noise recoverability (`SEP-121`, `SEP-123`).
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Hashable
import numpy as np

from entermol.calculus.observations import optimal_empirical_recovery_risk
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.multiscale import (
    REPRESENTATION_SCHEMA_V2,
    resolve_versioned_representation,
    verify_partition_refinement,
)

EMRL_CANONICAL_RUNGS: tuple[tuple[str, str], ...] = (
    ("R0", "Composition"),
    ("R1", "Connectivity"),
    ("R2", "Fingerprint"),
    ("R3", "Stereochemical representation"),
    ("R4", "Existing structural observation"),
    ("R5", "Existing ensemble distribution"),
    ("R6", "Assay context"),
    ("R7", "Cellular context"),
    ("R8", "Organism-level evidence"),
)


def fannes_audenaert_petz_continuity_bounds(
    p_probs: list[float] | np.ndarray,
    q_probs: list[float] | np.ndarray,
) -> dict[str, object]:
    """Sharp `Em12-B` Fannes–Audenaert Shannon entropy continuity envelope & Bhattacharyya–Petz fidelity floor."""
    p = np.asarray(p_probs, dtype=np.float64)
    q = np.asarray(q_probs, dtype=np.float64)
    if p.ndim != 1 or q.ndim != 1 or p.size == 0 or p.size != q.size:
        raise EpistemicInvariantError("fannes_audenaert_petz_continuity_bounds requires equal-length 1D probability vectors.")
    if not (np.isfinite(p).all() and np.isfinite(q).all()) or np.any(p < 0.0) or np.any(q < 0.0):
        raise EpistemicInvariantError("Probabilities must be finite and nonnegative.")
    if not (math.isclose(float(np.sum(p)), 1.0, abs_tol=1e-10) and math.isclose(float(np.sum(q)), 1.0, abs_tol=1e-10)):
        raise EpistemicInvariantError("Probabilities must sum to 1.0 within 1e-10.")

    p = p / float(np.sum(p))
    q = q / float(np.sum(q))
    d = int(p.size)
    tv = 0.5 * float(np.sum(np.abs(p - q)))
    tv = min(1.0, max(0.0, tv))

    def _shannon_bits(v: np.ndarray) -> float:
        pos = v[v > 0.0]
        return float(-np.sum(pos * np.log2(pos)))

    hp = _shannon_bits(p)
    hq = _shannon_bits(q)
    actual_gap = abs(hp - hq)

    if d == 1 or tv == 0.0:
        fa_bound = 0.0
    elif tv <= 1.0 - (1.0 / float(d)):
        h2 = 0.0 if tv in (0.0, 1.0) else (-tv * math.log2(tv) - (1.0 - tv) * math.log2(1.0 - tv))
        fa_bound = tv * math.log2(float(d - 1)) + h2
    else:
        fa_bound = math.log2(float(d))

    bhattacharyya = float(np.sum(np.sqrt(p * q)))
    petz_fidelity = bhattacharyya * bhattacharyya
    petz_floor = (1.0 - tv) ** 2

    return {
        "support_dimension": d,
        "total_variation_distance": tv,
        "entropy_p_bits": hp,
        "entropy_q_bits": hq,
        "entropy_abs_difference_bits": actual_gap,
        "fannes_audenaert_upper_bound_bits": fa_bound,
        "fannes_audenaert_satisfied": actual_gap <= fa_bound + 1e-12,
        "petz_classical_fidelity": petz_fidelity,
        "petz_fidelity_lower_bound": petz_floor,
        "source_sheet": "Em12-B",
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }


def audit_linear_operator_recoverability(
    observation_operator: list[list[float]] | np.ndarray,
    target_operator: list[list[float]] | list[float] | np.ndarray,
    noise_radius: float = 0.0,
    target_tolerance: float | None = None,
    rcond: float = 1e-12,
) -> dict[str, object]:
    """`Em07-B` (`thm:linear-minimax`) + `UPG-17` / `UPG-23`: Separate algebraic identifiability
    D_Q = ||Q(I - O^+ O)||_2 from noise amplification K_Q = ||Q O^+||_2 and target-specific recoverability.
    """
    o_mat = np.asarray(observation_operator, dtype=np.float64)
    q_arr = np.asarray(target_operator, dtype=np.float64)
    if q_arr.ndim == 1:
        q_mat = q_arr.reshape(1, -1)
    elif q_arr.ndim == 2:
        q_mat = q_arr
    else:
        raise EpistemicInvariantError("target_operator must be 1D or 2D.")
    if o_mat.ndim != 2 or o_mat.size == 0 or q_mat.size == 0 or o_mat.shape[1] != q_mat.shape[1]:
        raise EpistemicInvariantError("observation_operator and target_operator must have matching positive column dimension.")
    if not (np.isfinite(o_mat).all() and np.isfinite(q_mat).all()):
        raise EpistemicInvariantError("Operators must be finite.")
    if not math.isfinite(noise_radius) or noise_radius < 0.0:
        raise EpistemicInvariantError("noise_radius must be finite and >= 0.")
    if not math.isfinite(rcond) or not (0.0 < rcond < 1.0):
        raise EpistemicInvariantError("rcond must lie in (0, 1).")
    if target_tolerance is not None and (not math.isfinite(target_tolerance) or target_tolerance <= 0.0):
        raise EpistemicInvariantError("target_tolerance must be finite and > 0 when provided.")

    svals = np.linalg.svd(o_mat, compute_uv=False)
    num_tol = float(rcond * float(svals[0])) if float(svals[0]) > 0.0 else float(rcond)
    num_rank = int(np.sum(svals > num_tol))
    o_pinv = np.linalg.pinv(o_mat, rcond=rcond)

    null_proj = np.eye(o_mat.shape[1], dtype=np.float64) - (o_pinv @ o_mat)
    d_q = float(np.linalg.norm(q_mat @ null_proj, ord=2))
    k_q = float(np.linalg.norm(q_mat @ o_pinv, ord=2))
    q_scale = max(float(np.linalg.norm(q_mat, ord=2)), 1.0)
    identifiable = d_q <= (10.0 * rcond * q_scale)

    minimax_radius: float | None = (noise_radius * k_q) if identifiable else None
    if not identifiable:
        status = "NOT_IDENTIFIABLE"
        stably_recoverable: bool | None = False
    elif target_tolerance is not None:
        stably_recoverable = bool(minimax_radius is not None and minimax_radius <= target_tolerance)
        status = "STABLY_RECOVERABLE" if stably_recoverable else "IDENTIFIABLE_BUT_NOISE_UNSTABLE"
    else:
        stably_recoverable = None
        status = "IDENTIFIABLE"

    return {
        "algebraic_identifiability": identifiable,
        "numerical_rank": num_rank,
        "target_nullspace_defect": d_q,
        "stability_constant": k_q,
        "noise_radius": noise_radius,
        "minimax_recovery_radius": minimax_radius,
        "target_tolerance": target_tolerance,
        "stably_recoverable_within_tolerance": stably_recoverable,
        "numerical_tolerance": num_tol,
        "status": status,
        "source_sheet": "Em07-B",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-121", "SEP-123"],
        "bar_increment": 0,
    }


def compute_recoverability_deficit(
    fine_keys_x: list[Hashable],
    reduced_keys_o: list[Hashable],
    targets_y: list[float],
    fitted_mse_x: float | None = None,
    fitted_mse_o: float | None = None,
    observation_operator: list[list[float]] | np.ndarray | None = None,
    target_operator: list[list[float]] | list[float] | np.ndarray | None = None,
    noise_radius: float = 0.0,
    target_tolerance: float | None = None,
) -> dict[str, object]:
    """Compute exact full-precision Delta_rec iff X refines O, plus Join-Lattice X vee O decomposition (`UPG-02`)
    and optional linear operator recoverability diagnostics (`UPG-17`, `UPG-23`).
    """
    n = len(targets_y)
    if n < 2 or len(fine_keys_x) != n or len(reduced_keys_o) != n:
        raise EpistemicInvariantError("compute_recoverability_deficit requires matched lists of length >= 2.")

    num_y = [float(y) for y in targets_y]
    if not all(math.isfinite(v) for v in num_y):
        raise EpistemicInvariantError("Non-finite target values in compute_recoverability_deficit.")

    ref = verify_partition_refinement(reduced_keys_o, fine_keys_x)
    is_nested = bool(ref["is_exact_refinement"])

    r_x = optimal_empirical_recovery_risk(fine_keys_x, num_y, loss="squared_error")
    r_o = optimal_empirical_recovery_risk(reduced_keys_o, num_y, loss="squared_error")
    risk_contrast = r_o - r_x

    # Join refinement X vee O via tuple keys (kx, ko) — always refines BOTH X and O (UPG-02)
    join_keys = list(zip(fine_keys_x, reduced_keys_o))
    r_join = optimal_empirical_recovery_risk(join_keys, num_y, loss="squared_error")

    sum_x: dict[Hashable, list[float]] = defaultdict(list)
    sum_o: dict[Hashable, list[float]] = defaultdict(list)
    sum_j: dict[tuple[Hashable, Hashable], list[float]] = defaultdict(list)
    for kx, ko, y in zip(fine_keys_x, reduced_keys_o, num_y):
        sum_x[kx].append(y)
        sum_o[ko].append(y)
        sum_j[(kx, ko)].append(y)
    mean_x = {k: float(np.mean(v)) for k, v in sum_x.items()}
    mean_o = {k: float(np.mean(v)) for k, v in sum_o.items()}
    mean_j = {k: float(np.mean(v)) for k, v in sum_j.items()}

    cond_exp_sq_diff = float(
        np.mean([(mean_x[kx] - mean_o[ko]) ** 2 for kx, ko in zip(fine_keys_x, reduced_keys_o)])
    )
    deficit_join_to_o = float(
        np.mean([(mean_j[(kx, ko)] - mean_o[ko]) ** 2 for kx, ko in zip(fine_keys_x, reduced_keys_o)])
    )
    deficit_join_to_x = float(
        np.mean([(mean_j[(kx, ko)] - mean_x[kx]) ** 2 for kx, ko in zip(fine_keys_x, reduced_keys_o)])
    )
    join_pythagorean_holds = math.isclose(
        risk_contrast,
        deficit_join_to_o - deficit_join_to_x,
        rel_tol=1e-9,
        abs_tol=1e-12,
    )
    if not join_pythagorean_holds:
        raise EpistemicInvariantError("Join-lattice bidirectional Pythagorean identity failed.")

    join_singletons = sum(1 for vals in sum_j.values() if len(vals) == 1)
    join_singleton_frac = join_singletons / float(len(sum_j))

    join_decomposition = {
        "optimal_risk_join_xo": r_join,
        "deficit_join_to_o": deficit_join_to_o,
        "deficit_join_to_x": deficit_join_to_x,
        "bidirectional_pythagorean_verified": True,
        "join_unique_fibres": len(sum_j),
        "join_singleton_fraction": join_singleton_frac,
        "singleton_saturation_warning": math.isclose(join_singleton_frac, 1.0, abs_tol=1e-12),
    }

    recoverability_diag = None
    if observation_operator is not None and target_operator is not None:
        recoverability_diag = audit_linear_operator_recoverability(
            observation_operator=observation_operator,
            target_operator=target_operator,
            noise_radius=noise_radius,
            target_tolerance=target_tolerance,
        )

    fitted_diff = None
    if fitted_mse_x is not None and fitted_mse_o is not None:
        fx, fo = float(fitted_mse_x), float(fitted_mse_o)
        if not (math.isfinite(fx) and math.isfinite(fo)):
            raise EpistemicInvariantError("fitted_mse_x and fitted_mse_o must be finite when provided.")
        fitted_diff = fo - fx

    if not is_nested:
        return {
            "algorithm": "MRD",
            "emc_branch": "EMC-III",
            "nested_information_verified": False,
            "optimal_risk_full_x": r_x,
            "optimal_risk_reduced_o": r_o,
            "empirical_risk_contrast": risk_contrast,
            "empirical_recoverability_deficit": None,
            "conditional_expectation_l2_gap": cond_exp_sq_diff,
            "pythagorean_identity_holds": None,
            "join_lattice_decomposition": join_decomposition,
            "recoverability": recoverability_diag,
            "fitted_model_mse_difference": fitted_diff,
            "fitted_vs_bayes_gap": None,
            "fitted_difference_equals_bayes_deficit": False,
            "status": "NON_NESTED_INFORMATION",
            "population_guarantee": False,
            "applicable_rules": ["SEP-086", "SEP-087", "SEP-088", "SEP-096", "SEP-102"],
        }

    identity_holds = math.isclose(risk_contrast, cond_exp_sq_diff, rel_tol=1e-9, abs_tol=1e-12)
    if not identity_holds:
        raise EpistemicInvariantError(
            f"Nested recovery Pythagorean decomposition failed: risk_contrast={risk_contrast} vs cond_exp_gap={cond_exp_sq_diff}."
        )

    delta_rec = cond_exp_sq_diff
    estimation_plus_misspecification_gap = (fitted_diff - delta_rec) if fitted_diff is not None else None

    return {
        "algorithm": "MRD",
        "emc_branch": "EMC-III",
        "nested_information_verified": True,
        "optimal_risk_full_x": r_x,
        "optimal_risk_reduced_o": r_o,
        "empirical_risk_contrast": risk_contrast,
        "empirical_recoverability_deficit": delta_rec,
        "conditional_expectation_l2_gap": cond_exp_sq_diff,
        "pythagorean_identity_holds": True,
        "join_lattice_decomposition": join_decomposition,
        "recoverability": recoverability_diag,
        "fitted_model_mse_difference": fitted_diff,
        "fitted_vs_bayes_gap": estimation_plus_misspecification_gap,
        "fitted_difference_equals_bayes_deficit": False,
        "status": "VERIFIED_NESTED_RECOVERY",
        "population_guarantee": False,
        "applicable_rules": ["SEP-086", "SEP-088"],
    }


def evaluate_resolution_ladder(
    rung_keys: dict[str, list[Hashable]],
    targets_y: list[float],
    cumulative_costs: dict[str, float],
    loss: str = "squared_error",
    representation_schema: str = REPRESENTATION_SCHEMA_V2,
    allow_nonincreasing_costs: bool = False,
) -> dict[str, object]:
    """Evaluate Algorithm C (EMRL 2.1) under versioned contract `EMRL/2.0` with DAG cost-risk Pareto frontier."""
    ordered_rungs = [r_id for r_id, _ in EMRL_CANONICAL_RUNGS if r_id in rung_keys]
    for extra_k in rung_keys:
        if extra_k not in ordered_rungs:
            ordered_rungs.append(extra_k)
    if len(ordered_rungs) < 2:
        raise EpistemicInvariantError("evaluate_resolution_ladder requires >= 2 resolution rungs.")

    risks: dict[str, float] = {}
    rung_contracts: dict[str, dict[str, object]] = {}
    for r_id in ordered_rungs:
        if r_id not in cumulative_costs:
            raise EpistemicInvariantError(f"Missing cumulative cost C_k for rung {r_id!r}.")
        c_val = float(cumulative_costs[r_id])
        if not math.isfinite(c_val):
            raise EpistemicInvariantError(f"Non-finite cumulative cost for rung {r_id!r}.")
        risks[r_id] = optimal_empirical_recovery_risk(rung_keys[r_id], targets_y, loss=loss)
        if r_id in dict(EMRL_CANONICAL_RUNGS):
            rung_contracts[r_id] = resolve_versioned_representation(r_id, schema=representation_schema)
        else:
            rung_contracts[r_id] = {
                "representation_id": r_id,
                "representation_schema": representation_schema,
                "definition": "Custom user-supplied representation",
                "refinement_verified": False,
            }

    steps: list[dict[str, object]] = []
    for i in range(1, len(ordered_rungs)):
        prev_r, curr_r = ordered_rungs[i - 1], ordered_rungs[i]
        nested = bool(verify_partition_refinement(rung_keys[prev_r], rung_keys[curr_r])["is_exact_refinement"])
        risk_contrast = risks[prev_r] - risks[curr_r]
        dc = float(cumulative_costs[curr_r]) - float(cumulative_costs[prev_r])
        if not math.isfinite(dc):
            raise EpistemicInvariantError(f"Non-finite incremental cost C({curr_r}) - C({prev_r}).")
        if dc <= 0.0 and not allow_nonincreasing_costs:
            raise EpistemicInvariantError(f"Incremental cost C({curr_r}) - C({prev_r}) must be finite and > 0.")
        eta_k = (risk_contrast / dc) if (nested and dc > 0.0) else None
        steps.append(
            {
                "from_rung": prev_r,
                "to_rung": curr_r,
                "representation_schema": representation_schema,
                "genuinely_nested": nested,
                "risk_before": risks[prev_r],
                "risk_after": risks[curr_r],
                "empirical_risk_contrast": risk_contrast,
                "information_gain_g_k": risk_contrast if nested else None,
                "incremental_cost": dc,
                "information_efficiency_eta_k": eta_k,
                "negligible_gain": (abs(risk_contrast) < 1e-9) if nested else None,
                "status": "NESTED_REFINEMENT" if nested else "NON_NESTED_COMPARISON",
            }
        )

    verified_refinement_edges: list[dict[str, object]] = []
    for i, r_coarse in enumerate(ordered_rungs):
        for j, r_fine in enumerate(ordered_rungs):
            if i == j:
                continue
            if bool(verify_partition_refinement(rung_keys[r_coarse], rung_keys[r_fine])["is_exact_refinement"]):
                verified_refinement_edges.append(
                    {
                        "coarse": r_coarse,
                        "fine": r_fine,
                        "information_gain": risks[r_coarse] - risks[r_fine],
                    }
                )

    # Cost-risk Pareto-nondominated rungs (minimize both cost and risk)
    pareto_rungs: list[str] = []
    for r_id in ordered_rungs:
        c_i, rk_i = float(cumulative_costs[r_id]), risks[r_id]
        dominated = any(
            other != r_id
            and float(cumulative_costs[other]) <= c_i + 1e-12
            and risks[other] <= rk_i + 1e-12
            and (float(cumulative_costs[other]) < c_i - 1e-12 or risks[other] < rk_i - 1e-12)
            for other in ordered_rungs
        )
        if not dominated:
            pareto_rungs.append(r_id)

    return {
        "algorithm": "EMRL",
        "emc_branch": "EMC-III",
        "representation_schema": representation_schema,
        "loss": loss,
        "evaluated_rungs": ordered_rungs,
        "rung_contracts": rung_contracts,
        "rung_risks": risks,
        "cost_risk_pareto_rungs": pareto_rungs,
        "steps": steps,
        "verified_refinement_edges": verified_refinement_edges,
        "all_steps_nested": all(bool(s["genuinely_nested"]) for s in steps),
        "applicable_rules": ["SEP-086", "SEP-087", "SEP-088", "SEP-097", "SEP-102"],
    }
