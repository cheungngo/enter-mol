"""`NEW-13` (`ALG-NRR-1`) — Exact Deterministic Minimax Noisy Scalar Recovery Radius
(`Em07-B@2#thm:nonlinear`, `SEP-046`, `SEP-121`).

Computes the exact deterministic minimax recovery radius over a declared finite hypothesis family X:
    omega_Q(s) = max_{x, x' in X : ||O(x) - O(x')|| <= s} |Q(x) - Q(x')|
    R*(delta)  = (1 / 2) * omega_Q(2 * delta).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_noisy_scalar_recovery(
    observations: list[list[float]] | np.ndarray,
    targets: list[float] | np.ndarray,
    noise_radius: float,
    hypothesis_ids: list[str] | None = None,
    observation_norm: str = "l2",
) -> dict[str, object]:
    """Exact deterministic minimax scalar recovery radius over a declared finite hypothesis family (`ALG-NRR-1`)."""
    x = np.asarray(observations, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)

    if x.ndim != 2 or y.ndim != 1:
        raise EpistemicInvariantError("Invalid observation (2D) or target (1D) dimensions.")
    if x.shape[0] != y.size or y.size == 0 or x.shape[1] == 0:
        raise EpistemicInvariantError("Incompatible or empty hypothesis family.")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise EpistemicInvariantError("Inputs must be finite.")
    if isinstance(noise_radius, bool) or not math.isfinite(noise_radius) or noise_radius < 0.0:
        raise EpistemicInvariantError("noise_radius must be finite and non-negative.")
    if hypothesis_ids is not None and len(hypothesis_ids) != int(y.size):
        raise EpistemicInvariantError("hypothesis_ids length must match number of hypotheses.")
    if observation_norm not in ("l2", "l1", "linf"):
        raise EpistemicInvariantError("observation_norm must be 'l2', 'l1', or 'linf'.")

    ord_val: float | int = 2 if observation_norm == "l2" else (1 if observation_norm == "l1" else np.inf)
    best_gap = 0.0
    witness = (0, 0)
    threshold = 2.0 * float(noise_radius)

    for i in range(int(y.size)):
        diffs = x[i:] - x[i]
        distances = np.linalg.norm(diffs, ord=ord_val, axis=1)
        gaps = np.abs(y[i:] - y[i])
        if not np.isfinite(distances).all() or not np.isfinite(gaps).all():
            raise EpistemicInvariantError("Numerical overflow in pairwise distance or target gap evaluation.")

        eligible = distances <= (threshold + 1e-15)
        local_gaps = np.where(eligible, gaps, -np.inf)
        j = int(np.argmax(local_gaps))
        if float(local_gaps[j]) > best_gap:
            best_gap = float(local_gaps[j])
            witness = (i, i + j)

    witness_labels = (
        [hypothesis_ids[witness[0]], hypothesis_ids[witness[1]]]
        if hypothesis_ids is not None
        else None
    )

    return {
        "algorithm_id": "ALG-NRR-1",
        "hypothesis_count": int(y.size),
        "observation_dimension": int(x.shape[1]),
        "observation_norm": observation_norm,
        "noise_radius": float(noise_radius),
        "worst_case_target_diameter": best_gap,
        "minimax_recovery_radius": 0.5 * best_gap,
        "witness_pair": [witness[0], witness[1]],
        "witness_hypothesis_ids": witness_labels,
        "exact_identifiable_at_zero_noise": None if noise_radius > 0.0 else (best_gap == 0.0),
        "scope": "DECLARED_FINITE_FAMILY",
        "population_guarantee": False,
        "source_sheet": "Em07-B",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-046", "SEP-048", "SEP-121"],
        "bar_increment": 0,
    }
