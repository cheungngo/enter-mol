"""EMC-I / Algorithm A — Enter Molecular Observation Channels (EMOC, Section 18).

Models sequential observation operators X -> O_1 -> O_2 -> ... -> O_m and verifies
the data-processing / deterministic compression risk monotonicity invariant (`Math02-A`, `Math01-B`):
    O' = g(O)  ==>  R*(Y | O') >= R*(Y | O).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Hashable
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.loss_bounds import audit_categorical_fibres, audit_fibres
from entermol.identifiability.multiscale import verify_partition_refinement


@dataclass(frozen=True)
class ObservationStage:
    stage_id: str
    description: str
    keys: tuple[Hashable, ...]


def optimal_empirical_recovery_risk(
    keys: list[Hashable] | tuple[Hashable, ...],
    targets: list[float] | list[str],
    loss: str = "squared_error",
) -> float:
    """Compute exact empirical inf_f E_hat[L(Y, f(O))] on finite sample (O_i, Y_i)."""
    if len(keys) == 0 or len(keys) != len(targets):
        raise EpistemicInvariantError("keys and targets must be non-empty and equal length.")
    if loss == "zero_one_error":
        cert = audit_categorical_fibres(list(zip(keys, targets)))
        return float(cert["empirical_01_error_lower_bound"])  # type: ignore[arg-type]

    num_targets = [float(y) for y in targets]
    cert = audit_fibres(list(zip(keys, num_targets)))
    rmse = float(cert["empirical_rmse_lower_bound"])  # type: ignore[arg-type]
    if loss == "squared_error":
        return rmse * rmse
    if loss == "rmse":
        return rmse
    if loss == "absolute_error":
        return float(cert["empirical_mae_lower_bound"])  # type: ignore[arg-type]
    if loss == "minimax_error":
        return float(cert["empirical_minimax_absolute_bound"])  # type: ignore[arg-type]
    raise EpistemicInvariantError(f"Unsupported loss functional in EMOC: {loss!r}")


def audit_observation_channel(
    stages: list[ObservationStage],
    targets: list[float] | list[str],
    loss: str = "squared_error",
) -> dict[str, object]:
    """Audit information discarded across X -> O_1 -> ... -> O_m and check compression monotonicity."""
    if len(stages) < 2:
        raise EpistemicInvariantError("audit_observation_channel requires >= 2 observation stages.")
    n = len(targets)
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
                "optimal_empirical_risk": round(r_val, 8),
            }
        )

    all_monotonic_on_compressions = True
    for idx in range(len(stages) - 1):
        prev_st, next_st = stages[idx], stages[idx + 1]
        # O_{k+1} = g(O_k) iff O_k refines O_{k+1} (coarse=next, fine=prev)
        ref = verify_partition_refinement(list(next_st.keys), list(prev_st.keys))
        is_det_compression = bool(ref["is_exact_refinement"])
        delta_risk = risks[idx + 1] - risks[idx]
        if is_det_compression and delta_risk < -1e-11:
            all_monotonic_on_compressions = False
        transitions.append(
            {
                "from_stage": prev_st.stage_id,
                "to_stage": next_st.stage_id,
                "deterministic_compression": is_det_compression,
                "risk_increase_discarded_info": round(delta_risk, 8),
                "monotonicity_satisfied": (delta_risk >= -1e-11) if is_det_compression else None,
            }
        )

    return {
        "algorithm": "EMOC",
        "emc_branch": "EMC-I",
        "enter_principle": "Math02-A",
        "loss": loss,
        "n_observations": n,
        "stages": stage_summaries,
        "transitions": transitions,
        "total_channel_information_loss": round(risks[-1] - risks[0], 8),
        "compression_monotonicity_verified": all_monotonic_on_compressions,
        "population_guarantee": False,
    }
