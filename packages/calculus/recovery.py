"""EMC-III / Algorithms B & C — Molecular Recoverability Deficit (MRD) & Resolution Ladder (EMRL).

Separates exact nested squared-loss Bayes recoverability deficit:
    Delta_rec = E_hat[(E_hat[Y | X] - E_hat[Y | O])^2] = R*(Y | O) - R*(Y | X)
from fitted-model excess risk, and evaluates cost-adjusted information efficiency
across the 9-rung Enter Molecular Resolution Ladder (`R0`..`R8`).
"""
from __future__ import annotations

from collections import defaultdict
from typing import Hashable
import numpy as np

from entermol.calculus.observations import optimal_empirical_recovery_risk
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.multiscale import verify_partition_refinement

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
    """Compute exact sample Delta_rec = E_hat[(E_hat[Y|X] - E_hat[Y|O])^2] when X refines O."""
    n = len(targets_y)
    if n < 2 or len(fine_keys_x) != n or len(reduced_keys_o) != n:
        raise EpistemicInvariantError("compute_recoverability_deficit requires matched lists of length >= 2.")

    ref = verify_partition_refinement(reduced_keys_o, fine_keys_x)
    is_nested = bool(ref["is_exact_refinement"])

    r_x = optimal_empirical_recovery_risk(fine_keys_x, targets_y, loss="squared_error")
    r_o = optimal_empirical_recovery_risk(reduced_keys_o, targets_y, loss="squared_error")
    delta_rec = r_o - r_x

    # Direct conditional-expectation variance identity check E[(E[Y|X] - E[Y|O])^2]
    sum_x: dict[Hashable, list[float]] = defaultdict(list)
    sum_o: dict[Hashable, list[float]] = defaultdict(list)
    for kx, ko, y in zip(fine_keys_x, reduced_keys_o, targets_y):
        sum_x[kx].append(float(y))
        sum_o[ko].append(float(y))
    mean_x = {k: float(np.mean(v)) for k, v in sum_x.items()}
    mean_o = {k: float(np.mean(v)) for k, v in sum_o.items()}
    cond_exp_sq_diff = float(
        np.mean([(mean_x[kx] - mean_o[ko]) ** 2 for kx, ko in zip(fine_keys_x, reduced_keys_o)])
    )

    fitted_diff = None
    estimation_plus_misspecification_gap = None
    if fitted_mse_x is not None and fitted_mse_o is not None:
        fitted_diff = fitted_mse_o - fitted_mse_x
        estimation_plus_misspecification_gap = fitted_diff - delta_rec

    return {
        "algorithm": "MRD",
        "emc_branch": "EMC-III",
        "nested_information_verified": is_nested,
        "optimal_risk_full_x": round(r_x, 8),
        "optimal_risk_reduced_o": round(r_o, 8),
        "empirical_recoverability_deficit": round(delta_rec, 8),
        "conditional_expectation_l2_gap": round(cond_exp_sq_diff, 8),
        "pythagorean_identity_holds": is_nested and abs(delta_rec - cond_exp_sq_diff) < 1e-8,
        "fitted_model_mse_difference": round(fitted_diff, 8) if fitted_diff is not None else None,
        "fitted_vs_bayes_gap": (
            round(estimation_plus_misspecification_gap, 8)
            if estimation_plus_misspecification_gap is not None
            else None
        ),
        "fitted_difference_equals_bayes_deficit": False,
        "population_guarantee": False,
    }


def evaluate_resolution_ladder(
    rung_keys: dict[str, list[Hashable]],
    targets_y: list[float],
    cumulative_costs: dict[str, float],
    loss: str = "squared_error",
) -> dict[str, object]:
    """Evaluate Algorithm C (EMRL) step gains G_k = R*_{k-1} - R*_k and efficiency eta_k = G_k / (C_k - C_{k-1})."""
    ordered_rungs = [r_id for r_id, _ in EMRL_CANONICAL_RUNGS if r_id in rung_keys]
    if len(ordered_rungs) < 2:
        ordered_rungs = list(rung_keys.keys())
    if len(ordered_rungs) < 2:
        raise EpistemicInvariantError("evaluate_resolution_ladder requires >= 2 resolution rungs.")

    risks: dict[str, float] = {}
    for r_id in ordered_rungs:
        if r_id not in cumulative_costs:
            raise EpistemicInvariantError(f"Missing cumulative cost C_k for rung {r_id!r}.")
        risks[r_id] = optimal_empirical_recovery_risk(rung_keys[r_id], targets_y, loss=loss)

    steps: list[dict[str, object]] = []
    for i in range(1, len(ordered_rungs)):
        prev_r, curr_r = ordered_rungs[i - 1], ordered_rungs[i]
        nested = bool(verify_partition_refinement(rung_keys[prev_r], rung_keys[curr_r])["is_exact_refinement"])
        g_k = risks[prev_r] - risks[curr_r]
        dc = cumulative_costs[curr_r] - cumulative_costs[prev_r]
        if dc <= 0.0:
            raise EpistemicInvariantError(f"Incremental cost C({curr_r}) - C({prev_r}) must be > 0.")
        eta_k = g_k / dc
        steps.append(
            {
                "from_rung": prev_r,
                "to_rung": curr_r,
                "genuinely_nested": nested,
                "risk_before": round(risks[prev_r], 8),
                "risk_after": round(risks[curr_r], 8),
                "information_gain_g_k": round(g_k, 8),
                "incremental_cost": round(dc, 6),
                "information_efficiency_eta_k": round(eta_k, 8),
                "negligible_gain": abs(g_k) < 1e-6,
            }
        )

    return {
        "algorithm": "EMRL",
        "emc_branch": "EMC-III",
        "loss": loss,
        "evaluated_rungs": ordered_rungs,
        "rung_risks": {k: round(v, 8) for k, v in risks.items()},
        "steps": steps,
    }
