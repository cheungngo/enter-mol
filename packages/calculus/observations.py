"""EMC-I / Algorithm A — Enter Molecular Observation Channels (EMOC 2.1, `ALG-008`, `ALG-009`, `UPG-03`).

Models sequential deterministic or explicitly declared stochastic observation operators
X -> O_1 -> O_2 -> ... -> O_m at full IEEE-754 precision:
- Deterministic compression risk monotonicity (`Math02-A`, `Math01-B`): O' = g(O) ==> R*(Y | O') >= R*(Y | O).
- Stochastic cascade Hellinger contraction (`Oai119-B`): eta_H(BSC_p) = (1 - 2p)^2 multiplying across stages.
- Binomial deletion-trace moment conditioning (`Math02-A` & `Oai122-A`) separating law identifiability from
  finite-sample sequence recovery (`SEP-103`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Hashable
import numpy as np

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


def audit_stochastic_hellinger_cascade(
    bit_flip_rates: list[float] | None = None,
    transition_matrices: list[list[list[float]] | np.ndarray] | None = None,
    initial_hellinger_sq: float = 1.0,
) -> dict[str, object]:
    """`Oai119-B` Stochastic cascade contraction audit requiring explicit channel assumptions."""
    if not math.isfinite(initial_hellinger_sq) or not (0.0 <= initial_hellinger_sq <= 1.0):
        raise EpistemicInvariantError("initial_hellinger_sq must lie in [0, 1].")
    if (bit_flip_rates is None and transition_matrices is None) or (
        bit_flip_rates is not None and transition_matrices is not None
    ):
        raise EpistemicInvariantError("Supply exactly one of bit_flip_rates or transition_matrices.")

    stage_contractions: list[float] = []
    if bit_flip_rates is not None:
        if not bit_flip_rates:
            raise EpistemicInvariantError("bit_flip_rates must be non-empty.")
        for p in bit_flip_rates:
            pf = float(p)
            if not math.isfinite(pf) or not (0.0 <= pf <= 0.5):
                raise EpistemicInvariantError("Each bit_flip_rate must lie in [0, 0.5].")
            stage_contractions.append((1.0 - 2.0 * pf) ** 2)
        channel_model = "BINARY_SYMMETRIC_CASCADE"
    else:
        mats = transition_matrices or []
        if not mats:
            raise EpistemicInvariantError("transition_matrices must be non-empty.")
        for raw_k in mats:
            k_mat = np.asarray(raw_k, dtype=np.float64)
            if k_mat.ndim != 2 or k_mat.shape[0] < 2 or k_mat.shape[1] < 1:
                raise EpistemicInvariantError("Transition matrix must be 2D with >= 2 input rows.")
            if not np.isfinite(k_mat).all() or np.any(k_mat < 0.0):
                raise EpistemicInvariantError("Transition matrix entries must be finite and >= 0.")
            row_sums = np.sum(k_mat, axis=1)
            if not np.allclose(row_sums, 1.0, atol=1e-9):
                raise EpistemicInvariantError("Transition matrix rows must sum to 1.0.")
            # Dobrushin / pairwise Hellinger upper contraction coefficient max_{u != v} (1 - Aff(K_u, K_v))
            m_rows = k_mat.shape[0]
            max_h2 = 0.0
            for u in range(m_rows):
                for v in range(u + 1, m_rows):
                    aff = float(np.sum(np.sqrt(k_mat[u] * k_mat[v])))
                    max_h2 = max(max_h2, max(0.0, 1.0 - aff))
            stage_contractions.append(min(1.0, max_h2))
        channel_model = "ROW_STOCHASTIC_MARKOV_KERNELS"

    cumulative = 1.0
    for c in stage_contractions:
        cumulative *= c
    retained_upper = cumulative * initial_hellinger_sq

    return {
        "algorithm": "EMOC_STOCHASTIC_CASCADE",
        "channel_model": channel_model,
        "stage_contraction_factors": stage_contractions,
        "cumulative_contraction_factor": cumulative,
        "retained_hellinger_sq_upper_bound": retained_upper,
        "scientific_status": "CONDITIONAL",
        "source_sheets": ["Oai119-B", "Math00-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-103"],
        "bar_increment": 0,
    }


def audit_deletion_trace_conditioning(
    sequence_length_n: int,
    dropout_rate_q: float,
    target_accuracy_eps: float = 0.10,
) -> dict[str, object]:
    """`Math02-A` & `Oai122-A`: Exact binomial deletion-channel moment matrix conditioning audit."""
    if isinstance(sequence_length_n, bool) or not isinstance(sequence_length_n, int) or not (1 <= sequence_length_n <= 64):
        raise EpistemicInvariantError("sequence_length_n must be an integer in [1, 64].")
    if not math.isfinite(dropout_rate_q) or not (0.0 <= dropout_rate_q < 1.0):
        raise EpistemicInvariantError("dropout_rate_q must lie in [0, 1).")
    if not math.isfinite(target_accuracy_eps) or target_accuracy_eps <= 0.0:
        raise EpistemicInvariantError("target_accuracy_eps must be > 0.")

    n = sequence_length_n
    q = float(dropout_rate_q)
    p = 1.0 - q
    m_mat = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        for j in range(k + 1):
            m_mat[j, k] = p * float(math.comb(k, j)) * (q ** (k - j)) * (p ** j)

    svals = np.linalg.svd(m_mat, compute_uv=False)
    sigma_min = float(svals[-1])
    inv_norm = (1.0 / sigma_min) if sigma_min > 0.0 else math.inf
    sample_floor = (inv_norm / target_accuracy_eps) ** 2 if math.isfinite(inv_norm) else math.inf

    return {
        "algorithm": "EMOC_DELETION_CONDITIONING",
        "sequence_length_n": n,
        "dropout_rate_q": q,
        "moment_matrix_smallest_singular_value": sigma_min,
        "inverse_conditioning_amplification": inv_norm,
        "linear_moment_sample_complexity_floor": sample_floor,
        "law_identifiable_in_exact_arithmetic": True,
        "practical_finite_sample_tractable": sample_floor <= 1e7,
        "source_sheets": ["Math02-A", "Oai122-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-103"],
        "bar_increment": 0,
    }


def audit_observation_channel(
    stages: list[ObservationStage],
    targets: list[float] | list[str] | list[int],
    loss: str = "squared_error",
    bit_flip_rates: list[float] | None = None,
) -> dict[str, object]:
    """Audit information discarded across X -> O_1 -> ... -> O_m with deterministic and optional stochastic checks."""
    if len(stages) < 2:
        raise EpistemicInvariantError("audit_observation_channel requires >= 2 observation stages.")
    n = len(targets)
    if n == 0:
        raise EpistemicInvariantError("audit_observation_channel requires non-empty targets.")
    for st in stages:
        if len(st.keys) != n:
            raise EpistemicInvariantError(f"Stage {st.stage_id!r} length {len(st.keys)} != {n}.")
    if bit_flip_rates is not None and len(bit_flip_rates) != (len(stages) - 1):
        raise EpistemicInvariantError("bit_flip_rates length must equal len(stages) - 1 when provided.")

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

    stochastic_report = (
        audit_stochastic_hellinger_cascade(bit_flip_rates=bit_flip_rates)
        if bit_flip_rates is not None
        else None
    )

    if not compression_checks:
        compression_verified: bool | None = None
        status = "STOCHASTIC_GARBLING_CERTIFIED" if stochastic_report is not None else "NO_COMPRESSION_ESTABLISHED"
    elif all(compression_checks):
        compression_verified = True
        status = "VERIFIED_ON_COMPRESSIONS"
    else:
        compression_verified = False
        status = "MONOTONICITY_VIOLATION"

    rules = ["SEP-086", "SEP-087", "SEP-088"]
    if stochastic_report is not None:
        rules.append("SEP-103")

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
        "stochastic_cascade": stochastic_report,
        "status": status,
        "population_guarantee": False,
        "applicable_rules": rules,
    }
