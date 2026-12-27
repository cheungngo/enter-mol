"""M06 (`enter_selectivity`) — Partial-Observation Selectivity Calculus (POSC, Section 7, `SEP-069`).

Enforces: Not measured != inactive != selective != safe, and computes interval selectivity
S_{a,b} in [L_a - U_b, U_a - L_b] across LiftedV2 compound-target matrices.
"""
from __future__ import annotations

from entermol.core.measurement import Observation, ObservationKind
from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_interval_selectivity(
    primary_obs: Observation,
    offtarget_obs: Observation,
) -> dict[str, object]:
    """Compute S_{a,b} = y_a - y_b (in log-potency units such as pKi/pKd) preserving censoring & intervals."""
    if primary_obs.unit != offtarget_obs.unit:
        raise EpistemicInvariantError(
            f"Incompatible units in selectivity calculation: {primary_obs.unit!r} vs {offtarget_obs.unit!r}"
        )
    if primary_obs.kind in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE) or offtarget_obs.kind in (
        ObservationKind.MISSING,
        ObservationKind.INCOMPATIBLE,
    ):
        return {
            "status": "UNESTABLISHED_MISSING_OR_INCOMPATIBLE",
            "lower_delta_log": None,
            "upper_delta_log": None,
            "applicable_rules": ["SEP-062", "SEP-069"],
        }

    # Lower bound on y_a - y_b is L_a - U_b (None if L_a is None or U_b is None)
    low_s = (
        round(primary_obs.lower - offtarget_obs.upper, 6)
        if (primary_obs.lower is not None and offtarget_obs.upper is not None)
        else None
    )
    high_s = (
        round(primary_obs.upper - offtarget_obs.lower, 6)
        if (primary_obs.upper is not None and offtarget_obs.lower is not None)
        else None
    )
    return {
        "status": "INTERVAL_VALUED" if (low_s != high_s) else "EXACT_DIFFERENCE",
        "unit": f"delta_{primary_obs.unit}",
        "lower_delta_log": low_s,
        "upper_delta_log": high_s,
        "certified_selective_100x": (low_s is not None and low_s >= 2.0),
        "applicable_rules": ["SEP-069"],
    }


def evaluate_target_panel_selectivity(
    registered_targets: list[str],
    observations_by_target: dict[str, Observation],
    primary_target: str,
) -> dict[str, object]:
    """Audit full target panel completeness and refuse global selectivity when targets remain unmeasured."""
    if not registered_targets or primary_target not in registered_targets:
        raise EpistemicInvariantError("primary_target must belong to non-empty registered_targets.")
    if primary_target not in observations_by_target:
        raise EpistemicInvariantError("primary_target lacks an observation in observations_by_target.")

    prim = observations_by_target[primary_target]
    measured = 0
    comparable = 0
    censored = 0
    missing = 0
    pairwise: dict[str, dict[str, object]] = {}

    for tid in registered_targets:
        obs = observations_by_target.get(tid)
        if obs is None or obs.kind == ObservationKind.MISSING:
            missing += 1
            continue
        if obs.kind == ObservationKind.INCOMPATIBLE or obs.unit != prim.unit:
            measured += 1
            continue
        measured += 1
        comparable += 1
        if obs.kind in (ObservationKind.LEFT_CENSORED, ObservationKind.RIGHT_CENSORED, ObservationKind.INTERVAL):
            censored += 1
        if tid != primary_target:
            pairwise[tid] = compute_interval_selectivity(prim, obs)

    all_measured = (missing == 0) and (comparable == len(registered_targets))
    return {
        "algorithm": "POSC",
        "primary_target": primary_target,
        "target_panel": {
            "registered_targets": len(registered_targets),
            "measured_targets": measured,
            "comparable_targets": comparable,
            "censored_targets": censored,
            "missing_targets": missing,
        },
        "selectivity": {
            "observed_panel": "COMPLETE_PANEL" if all_measured else "PARTIALLY_CHARACTERIZED",
            "global_selectivity": "ESTABLISHED_ON_REGISTERED_PANEL" if all_measured else "NOT_ESTABLISHED",
            "uncertainty": "INTERVAL_VALUED",
        },
        "pairwise_vs_primary": pairwise,
        "applicable_rules": ["SEP-062", "SEP-069"],
    }
