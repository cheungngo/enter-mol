"""EMC-III / Algorithms B & C — Molecular Recoverability Deficit (MRD) & Resolution Ladder (EMRL).

Enforces `ALG-007`, `ALG-008`, `ALG-010`, and `ALG-020`:
- Full IEEE-754 precision without intermediate rounding (`SEP-088`).
- `empirical_recoverability_deficit` is defined ONLY when `sigma(O) subseteq sigma(X)` holds (`SEP-086`);
  non-nested representations report `empirical_risk_contrast` and `empirical_recoverability_deficit = None`.
- Resolution rungs carry explicit schema version `EMRL/2.0` (`SEP-097`) and report `information_gain_g_k = None`
  on non-nested transitions while constructing the verified partial-order refinement DAG (`SEP-087`).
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


def compute_recoverability_deficit(
    fine_keys_x: list[Hashable],
    reduced_keys_o: list[Hashable],
    targets_y: list[float],
    fitted_mse_x: float | None = None,
    fitted_mse_o: float | None = None,
) -> dict[str, object]:
    """Compute exact full-precision Delta_rec = E_hat[(E_hat[Y|X] - E_hat[Y|O])^2] iff X refines O."""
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

    sum_x: dict[Hashable, list[float]] = defaultdict(list)
    sum_o: dict[Hashable, list[float]] = defaultdict(list)
    for kx, ko, y in zip(fine_keys_x, reduced_keys_o, num_y):
        sum_x[kx].append(y)
        sum_o[ko].append(y)
    mean_x = {k: float(np.mean(v)) for k, v in sum_x.items()}
    mean_o = {k: float(np.mean(v)) for k, v in sum_o.items()}
    cond_exp_sq_diff = float(
        np.mean([(mean_x[kx] - mean_o[ko]) ** 2 for kx, ko in zip(fine_keys_x, reduced_keys_o)])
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
            "fitted_model_mse_difference": fitted_diff,
            "fitted_vs_bayes_gap": None,
            "fitted_difference_equals_bayes_deficit": False,
            "status": "NON_NESTED_INFORMATION",
            "population_guarantee": False,
            "applicable_rules": ["SEP-086", "SEP-087", "SEP-088"],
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
) -> dict[str, object]:
    """Evaluate Algorithm C (EMRL) under versioned contract `EMRL/2.0` without assuming rung nesting (`ALG-010`)."""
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
        if not math.isfinite(dc) or dc <= 0.0:
            raise EpistemicInvariantError(f"Incremental cost C({curr_r}) - C({prev_r}) must be finite and > 0.")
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
                "information_efficiency_eta_k": (risk_contrast / dc) if nested else None,
                "negligible_gain": (abs(risk_contrast) < 1e-9) if nested else None,
                "status": "NESTED_REFINEMENT" if nested else "NON_NESTED_COMPARISON",
            }
        )

    # Partial-order refinement DAG across all evaluated pairs (coarse=r_i, fine=r_j)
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

    return {
        "algorithm": "EMRL",
        "emc_branch": "EMC-III",
        "representation_schema": representation_schema,
        "loss": loss,
        "evaluated_rungs": ordered_rungs,
        "rung_contracts": rung_contracts,
        "rung_risks": risks,
        "steps": steps,
        "verified_refinement_edges": verified_refinement_edges,
        "all_steps_nested": all(bool(s["genuinely_nested"]) for s in steps),
        "applicable_rules": ["SEP-086", "SEP-087", "SEP-088", "SEP-097"],
    }
