"""Multiple-Testing Control across Explicit Hypothesis Families (Section 13.3)."""
from __future__ import annotations

import math
from entermol.core.schemas.lifted import EpistemicInvariantError


def _validate_pvalues(p_values: list[float]) -> None:
    if not p_values:
        raise EpistemicInvariantError("p_values list cannot be empty.")
    for p in p_values:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise EpistemicInvariantError(f"Invalid p-value outside [0, 1]: {p!r}")


def benjamini_hochberg_fdr(p_values: list[float], alpha: float = 0.05) -> dict[str, object]:
    _validate_pvalues(p_values)
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    q_ordered = [0.0] * m
    running_min = 1.0
    for rank_minus_1 in range(m - 1, -1, -1):
        rank = rank_minus_1 + 1
        _, p_val = indexed[rank_minus_1]
        running_min = min(running_min, p_val * m / rank)
        q_ordered[rank_minus_1] = running_min

    q_values = [0.0] * m
    for idx_rank, (orig_idx, _) in enumerate(indexed):
        q_values[orig_idx] = round(q_ordered[idx_rank], 8)

    rejected = [q <= alpha for q in q_values]
    return {
        "method": "benjamini_hochberg_fdr",
        "alpha": alpha,
        "family_size": m,
        "q_values": q_values,
        "rejected": rejected,
        "rejected_count": sum(1 for r in rejected if r),
    }


def holm_bonferroni_fwer(p_values: list[float], alpha: float = 0.05) -> dict[str, object]:
    _validate_pvalues(p_values)
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj_ordered = [0.0] * m
    running_max = 0.0
    for k, (_, p_val) in enumerate(indexed):
        running_max = max(running_max, min(1.0, p_val * (m - k)))
        adj_ordered[k] = running_max

    adjusted = [0.0] * m
    for k, (orig_idx, _) in enumerate(indexed):
        adjusted[orig_idx] = round(adj_ordered[k], 8)

    rejected = [ap <= alpha for ap in adjusted]
    return {
        "method": "holm_bonferroni_fwer",
        "alpha": alpha,
        "family_size": m,
        "adjusted_p_values": adjusted,
        "rejected": rejected,
        "rejected_count": sum(1 for r in rejected if r),
    }
