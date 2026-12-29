"""`NEW-16` (`ALG-MSEC-1`) — Minimum Missing-Evidence Supply Certificate
(`Res-Supply-A`, `Coeff-Supply-A`, `Gate0-Supply-A`, `SEP-124`).

Determines the minimum-cost subset of available candidate evidence sources required to separate
all competing hypotheses that differ on the scientific target Q, or explicitly refuses with
`AVAILABLE_EVIDENCE_CANNOT_SEPARATE_TARGET` when some unresolved pair remains indistinguishable.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import LinearConstraint, milp

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_minimum_missing_evidence_certificate(
    target_values: list[float],
    candidate_evidence_observations: dict[str, list[list[float]] | list[float]],
    candidate_costs: dict[str, float] | None = None,
    existing_observations: list[list[float]] | list[float] | None = None,
    target_separation_tol: float = 1e-9,
    observation_separation_tol: float = 1e-9,
) -> dict[str, object]:
    """Solve exact MILP set-cover for minimum-cost evidence supply resolving all target-distinct hypothesis pairs."""
    q = np.asarray(target_values, dtype=np.float64)
    if q.ndim != 1 or q.size < 2 or not np.isfinite(q).all():
        raise EpistemicInvariantError("target_values must be a finite 1D sequence of length >= 2.")
    if target_separation_tol < 0.0 or observation_separation_tol < 0.0:
        raise EpistemicInvariantError("Separation tolerances must be >= 0.")

    n_hyp = int(q.size)

    def _as_2d(raw: list[list[float]] | list[float] | np.ndarray) -> np.ndarray:
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2 or arr.shape[0] != n_hyp or not np.isfinite(arr).all():
            raise EpistemicInvariantError(f"Observation array must have finite shape ({n_hyp}, d).")
        return arr

    existing_arr = _as_2d(existing_observations) if existing_observations is not None else None

    unresolved_pairs: list[tuple[int, int]] = []
    for i in range(n_hyp):
        for j in range(i + 1, n_hyp):
            if abs(float(q[i] - q[j])) > target_separation_tol:
                if existing_arr is not None:
                    if float(np.linalg.norm(existing_arr[i] - existing_arr[j])) > observation_separation_tol:
                        continue
                unresolved_pairs.append((i, j))

    if not unresolved_pairs:
        return {
            "algorithm_id": "ALG-MSEC-1",
            "unresolved_target_pair_count": 0,
            "selected_evidence_sources": [],
            "minimum_total_cost": 0.0,
            "status": "VERIFIED",
            "obstruction": None,
            "source_sheets": ["Res-Supply-A", "Coeff-Supply-A", "Gate0-Supply-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-124"],
            "bar_increment": 0,
        }

    if not candidate_evidence_observations:
        return {
            "algorithm_id": "ALG-MSEC-1",
            "unresolved_target_pair_count": len(unresolved_pairs),
            "unseparable_pairs": [list(p) for p in unresolved_pairs],
            "selected_evidence_sources": None,
            "minimum_total_cost": None,
            "status": "NOT_IDENTIFIABLE",
            "obstruction": "AVAILABLE_EVIDENCE_CANNOT_SEPARATE_TARGET",
            "source_sheets": ["Res-Supply-A", "Gate0-Supply-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-124"],
            "bar_increment": 0,
        }

    source_names = sorted(candidate_evidence_observations.keys())
    source_obs = {name: _as_2d(candidate_evidence_observations[name]) for name in source_names}
    costs: list[float] = []
    for name in source_names:
        c_val = 1.0 if (candidate_costs is None or name not in candidate_costs) else float(candidate_costs[name])
        if not math.isfinite(c_val) or c_val < 0.0:
            raise EpistemicInvariantError(f"Invalid cost on evidence source {name!r}.")
        costs.append(c_val)

    n_pairs = len(unresolved_pairs)
    n_src = len(source_names)
    cover_mat = np.zeros((n_pairs, n_src), dtype=np.float64)
    unseparable: list[list[int]] = []

    for p_idx, (i, j) in enumerate(unresolved_pairs):
        for s_idx, name in enumerate(source_names):
            arr = source_obs[name]
            if float(np.linalg.norm(arr[i] - arr[j])) > observation_separation_tol:
                cover_mat[p_idx, s_idx] = 1.0
        if float(np.sum(cover_mat[p_idx])) == 0.0:
            unseparable.append([i, j])

    if unseparable:
        return {
            "algorithm_id": "ALG-MSEC-1",
            "unresolved_target_pair_count": n_pairs,
            "unseparable_pairs": unseparable,
            "selected_evidence_sources": None,
            "minimum_total_cost": None,
            "status": "NOT_IDENTIFIABLE",
            "obstruction": "AVAILABLE_EVIDENCE_CANNOT_SEPARATE_TARGET",
            "source_sheets": ["Res-Supply-A", "Coeff-Supply-A", "Gate0-Supply-A"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-124"],
            "bar_increment": 0,
        }

    constraint = LinearConstraint(cover_mat, lb=np.ones(n_pairs, dtype=np.float64), ub=np.full(n_pairs, np.inf))
    res = milp(
        c=np.asarray(costs, dtype=np.float64),
        integrality=np.ones(n_src, dtype=int),
        constraints=constraint,
    )
    if not res.success:
        raise EpistemicInvariantError("Minimum missing-evidence MILP failed to converge.")

    chosen = [source_names[idx] for idx, val in enumerate(res.x) if val > 0.5]
    total_cost = sum(costs[idx] for idx, val in enumerate(res.x) if val > 0.5)

    return {
        "algorithm_id": "ALG-MSEC-1",
        "unresolved_target_pair_count": n_pairs,
        "unseparable_pairs": [],
        "selected_evidence_sources": chosen,
        "minimum_total_cost": float(total_cost),
        "exact_minimum_certified": True,
        "status": "CONDITIONAL",
        "obstruction": None,
        "source_sheets": ["Res-Supply-A", "Coeff-Supply-A", "Gate0-Supply-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-124"],
        "bar_increment": 0,
    }
