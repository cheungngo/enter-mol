"""Section 20.1 Executable Fibre Loss-Bound Implementations (`entermol.calculus.fibres`).

Provides direct callable implementations linked from `registry/equations/emc_executable_formulas.yaml`,
including `EMC-SIE-002` (`empirical_squared_bound`), `EMC-SIE-003` (`empirical_l1_bound`),
and `EMC-SIE-004` (`empirical_binary_01_bound`).
"""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.loss_bounds import audit_categorical_fibres, audit_fibres


def empirical_squared_bound(observations_and_targets: list[tuple[str, float]]) -> dict[str, object]:
    """Empirical squared-loss fibre bound B_2^2 = n^{-1} sum_z sum_{i in F(z)} (y_i - y_bar_z)^2 (`EMC-SIE-002`)."""
    if not observations_and_targets:
        raise EpistemicInvariantError("empirical_squared_bound requires >= 1 (observation, target) pair.")
    cert = audit_fibres(observations_and_targets)
    b2_sq = float(cert["empirical_b2_squared_bound"])
    rmse_lb = float(cert["empirical_rmse_lower_bound"])
    return {
        "equation_id": "EMC-SIE-002",
        "b2_squared": b2_sq,
        "b2_rmse": rmse_lb,
        "n_samples": cert["observations"],
        "n_fibres": cert["unique_fibres"],
        "n_ambiguous_fibres": cert["conflicting_fibres"],
        "population_guarantee": False,
        "does_not_establish": [
            "population_error_lower_bound",
            "mechanistic_explanation",
            "external_validation",
        ],
        "bar_increment": 0,
    }


def empirical_l1_bound(observations_and_targets: list[tuple[str, float]]) -> dict[str, object]:
    """Empirical absolute-loss (MAE) fibre bound around fibre medians (`EMC-SIE-003`)."""
    if not observations_and_targets:
        raise EpistemicInvariantError("empirical_l1_bound requires >= 1 (observation, target) pair.")
    cert = audit_fibres(observations_and_targets)
    return {
        "equation_id": "EMC-SIE-003",
        "b1_mae": float(cert["empirical_mae_lower_bound"]),
        "minimax_l_inf": float(cert["empirical_minimax_absolute_bound"]),
        "n_samples": cert["observations"],
        "population_guarantee": False,
        "bar_increment": 0,
    }


def empirical_binary_01_bound(observations_and_labels: list[tuple[str, int]]) -> dict[str, object]:
    """Empirical 0-1 categorical classification fibre bound (`EMC-SIE-004`)."""
    if not observations_and_labels:
        raise EpistemicInvariantError("empirical_binary_01_bound requires >= 1 (observation, label) pair.")
    cert = audit_categorical_fibres(observations_and_labels)
    return {
        "equation_id": "EMC-SIE-004",
        "b01_error": float(cert["empirical_01_error_lower_bound"]),
        "max_accuracy_ceiling": float(cert["empirical_max_accuracy_ceiling"]),
        "n_samples": cert["observations"],
        "population_guarantee": False,
        "bar_increment": 0,
    }
