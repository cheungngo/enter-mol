"""EMC-I / Algorithm A — Enter Molecular Observation Channels (EMOC, `ALG-008`, `ALG-009`).

Models sequential observation operators X -> O_1 -> O_2 -> ... -> O_m at full IEEE-754 precision
and verifies deterministic compression risk monotonicity (`Math02-A`, `Math01-B`):
    O' = g(O)  ==>  R*(Y | O') >= R*(Y | O),
never reporting vacuous verification when no deterministic compression was established.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Hashable

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.loss_bounds import (
    audit_categorical_fibres,
    audit_fibres,
    audit_fibres_streaming_l2_minimax,
)
from entermol.identifiability.multiscale import verify_partition_refinement


@dataclass(frozen=True)
class ObservationStage:
    stage_id: str
    description: str
    keys: tuple[Hashable, ...]


def optimal_empirical_recovery_risk(
    keys: list[Hashable] | tuple[Hashable, ...],
    targets: list[float] | list[str] | list[int],
    loss: str = "squared_error",
) -> float:
    """Compute exact full-precision empirical inf_f E_hat[L(Y, f(O))] on finite sample (O_i, Y_i)."""
    if len(keys) == 0 or len(keys) != len(targets):
        raise EpistemicInvariantError("keys and targets must be non-empty and equal length.")
    if loss in ("zero_one_error", "classification_error"):
        cert = audit_categorical_fibres(list(zip(keys, targets)))
        return float(cert["empirical_01_error_lower_bound"])  # type: ignore[arg-type]

    num_targets = [float(y) for y in targets]
    if not all(math.isfinite(v) for v in num_targets):
        raise EpistemicInvariantError("Non-finite numerical target in optimal_empirical_recovery_risk.")

    if loss in ("squared_error", "rmse", "minimax_error"):
        cert = audit_fibres_streaming_l2_minimax(list(zip(keys, num_targets)))
        if loss == "squared_error":
            return float(cert["empirical_b2_squared_bound"])  # type: ignore[arg-type]
        if loss == "rmse":
            return float(cert["empirical_rmse_lower_bound"])  # type: ignore[arg-type]
        return float(cert["empirical_minimax_absolute_bound"])  # type: ignore[arg-type]

    if loss == "absolute_error":
        cert_l1 = audit_fibres(list(zip(keys, num_targets)))
        return float(cert_l1["empirical_mae_lower_bound"])  # type: ignore[arg-type]

    raise EpistemicInvariantError(f"Unsupported loss functional in EMOC: {loss!r}")


def audit_observation_channel(
    stages: list[ObservationStage],
    targets: list[float] | list[str] | list[int],
    loss: str = "squared_error",
) -> dict[str, object]:
    """Audit information discarded across X -> O_1 -> ... -> O_m with non-vacuous compression checks."""
    if len(stages) < 2:
        raise EpistemicInvariantError("audit_observation_channel requires >= 2 observation stages.")
    n = len(targets)
    if n == 0:
        raise EpistemicInvariantError("audit_observation_channel requires non-empty targets.")
    for st in stages:
        if len(st.keys) != n:
            raise EpistemicInvariantError(f"Stage {st.stage_id!r} length {len(st.keys)} != {n}.")

    stage_summaries: list[dict[str, object]] = []
    transitions: list[dict[str, object]] = []
    risks: list[float] = []

    for st in stages:
        r_val = optimal_empirical_recovery_risk(st.keys, targets, loss=loss)
        risks.append(r_val)
        stage_summaries.append(
            {
                "stage_id": st.stage_id,
                "description": st.description,
                "unique_states": len(set(st.keys)),
                "optimal_empirical_risk": r_val,
            }
        )

    for idx in range(len(stages) - 1):
        prev_st, next_st = stages[idx], stages[idx + 1]
        # O_{k+1} = g(O_k) iff O_k refines O_{k+1} (coarse=next, fine=prev)
        ref = verify_partition_refinement(list(next_st.keys), list(prev_st.keys))
        is_det_compression = bool(ref["is_exact_refinement"])
        delta_risk = risks[idx + 1] - risks[idx]
        transitions.append(
            {
                "from_stage": prev_st.stage_id,
                "to_stage": next_st.stage_id,
                "deterministic_compression": is_det_compression,
                "empirical_risk_contrast": delta_risk,
                "risk_increase_discarded_info": delta_risk if is_det_compression else None,
                "monotonicity_satisfied": (delta_risk >= -1e-12) if is_det_compression else None,
            }
        )

    compression_checks = [
        bool(item["monotonicity_satisfied"])
        for item in transitions
        if item["deterministic_compression"]
    ]
    all_transitions_are_compressions = all(bool(item["deterministic_compression"]) for item in transitions)

    if not compression_checks:
        compression_verified: bool | None = None
        status = "NO_COMPRESSION_ESTABLISHED"
    elif all(compression_checks):
        compression_verified = True
        status = "VERIFIED_ON_COMPRESSIONS"
    else:
        compression_verified = False
        status = "MONOTONICITY_VIOLATION"

    return {
        "algorithm": "EMOC",
        "emc_branch": "EMC-I",
        "enter_principle": "Math02-A",
        "loss": loss,
        "n_observations": n,
        "stages": stage_summaries,
        "transitions": transitions,
        "all_transitions_are_compressions": all_transitions_are_compressions,
        "total_channel_risk_contrast": risks[-1] - risks[0],
        "total_channel_information_loss": (risks[-1] - risks[0]) if all_transitions_are_compressions else None,
        "compression_monotonicity_verified": compression_verified,
        "status": status,
        "population_guarantee": False,
        "applicable_rules": ["SEP-086", "SEP-087", "SEP-088"],
    }
