"""Identifiability Gain Matrix G_{i -> j} = B_2^2(phi_i) - B_2^2(phi_j) and Singleton-Inflation Audit (Section 5.3)."""
from __future__ import annotations

from typing import Hashable

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.loss_bounds import audit_fibres
from entermol.identifiability.multiscale import verify_partition_refinement


def compute_identifiability_gain_matrix(
    representations_by_level: dict[str, list[Hashable]],
    targets: list[float],
    representation_dims: dict[str, int] | None = None,
    representation_costs: dict[str, float] | None = None,
    held_out_rmse: dict[str, float | None] | None = None,
) -> dict[str, object]:
    """Evaluate B_2^2 across multiple representations and flag artificial singleton-inflation gains (SEP-049)."""
    if not representations_by_level or not targets:
        raise EpistemicInvariantError("Requires non-empty representations_by_level and targets.")

    n = len(targets)
    dims = representation_dims or {}
    costs = representation_costs or {}
    ho_rmse = held_out_rmse or {}

    level_summaries: dict[str, dict[str, object]] = {}
    levels = list(representations_by_level.keys())

    for lvl in levels:
        keys = representations_by_level[lvl]
        if len(keys) != n:
            raise EpistemicInvariantError(f"Representation {lvl!r} length {len(keys)} != targets length {n}.")
        stats = audit_fibres(zip(keys, targets))
        level_summaries[lvl] = {
            **stats,
            "dimensionality": dims.get(lvl),
            "relative_cost": costs.get(lvl),
            "held_out_rmse": ho_rmse.get(lvl),
        }

    transitions: list[dict[str, object]] = []
    for i, src_lvl in enumerate(levels):
        for dst_lvl in levels[i + 1 :]:
            ref_check = verify_partition_refinement(
                representations_by_level[src_lvl],
                representations_by_level[dst_lvl],
            )
            b2_src = float(level_summaries[src_lvl]["empirical_b2_squared_bound"])  # type: ignore[arg-type]
            b2_dst = float(level_summaries[dst_lvl]["empirical_b2_squared_bound"])  # type: ignore[arg-type]
            gain = b2_src - b2_dst
            sing_src = float(level_summaries[src_lvl]["singleton_fraction"])  # type: ignore[arg-type]
            sing_dst = float(level_summaries[dst_lvl]["singleton_fraction"])  # type: ignore[arg-type]

            singleton_inflation_flag = (sing_dst >= 0.90) and ((sing_dst - sing_src) >= 0.25)
            ho_dst = ho_rmse.get(dst_lvl)
            ho_src = ho_rmse.get(src_lvl)
            generalization_verified = (
                (ho_dst is not None and ho_src is not None and ho_dst < ho_src)
                if (ho_dst is not None and ho_src is not None)
                else None
            )

            transitions.append(
                {
                    "from_representation": src_lvl,
                    "to_representation": dst_lvl,
                    "is_nested_refinement": ref_check["is_exact_refinement"],
                    "b2_squared_gain": round(gain, 6),
                    "singleton_fraction_delta": round(sing_dst - sing_src, 6),
                    "artificial_singleton_inflation_risk": singleton_inflation_flag,
                    "held_out_generalization_improved": generalization_verified,
                    "applicable_rules": ["SEP-048", "SEP-049"],
                }
            )

    return {
        "n_comparable_observations": n,
        "levels": level_summaries,
        "gain_transitions": transitions,
    }
