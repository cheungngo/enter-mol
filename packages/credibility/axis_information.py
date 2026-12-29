"""Pareto Axis Informativeness, Interval Uncertainty Preservation, & Effective Rank Auditor
(`ALG-PARETO-4`, `UPG-06`, `UPG-19`, Section 14.1, `SEP-106`, `SEP-131`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_pareto_axes_informativeness(
    axis_matrix: dict[str, list[float | None]],
) -> dict[str, object]:
    """Inspect unique values, variance, missing fraction, and SVD effective rank across scalar Pareto summaries."""
    if not axis_matrix:
        raise EpistemicInvariantError("axis_matrix cannot be empty.")

    lengths = {len(vals) for vals in axis_matrix.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise EpistemicInvariantError("All Pareto axes must share equal candidate length >= 2.")
    n = next(iter(lengths))

    axis_reports: dict[str, dict[str, object]] = {}
    discriminating_names: list[str] = []
    clean_cols: list[np.ndarray] = []

    for name, vals in axis_matrix.items():
        finite = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
        miss_frac = (n - len(finite)) / float(n)
        uniq = len({round(v, 9) for v in finite})
        var_val = float(np.var(finite, ddof=0)) if len(finite) >= 2 else 0.0
        sd_val = math.sqrt(var_val)
        non_disc = (uniq <= 1) or (sd_val <= 1e-12)
        status = "NON_DISCRIMINATING" if non_disc else "DISCRIMINATING"
        axis_reports[name] = {
            "axis": name,
            "unique_values": uniq,
            "variance": var_val,
            "std_dev": sd_val,
            "missing_fraction": miss_frac,
            "status": status,
            "included_in_effective_dimension": not non_disc,
        }
        if not non_disc and miss_frac == 0.0:
            discriminating_names.append(name)
            arr = np.asarray(finite, dtype=np.float64)
            clean_cols.append((arr - float(np.mean(arr))) / max(float(np.std(arr)), 1e-12))

    if len(clean_cols) >= 2:
        mat = np.column_stack(clean_cols)
        svals = np.linalg.svd(mat, compute_uv=False)
        p = (svals * svals) / max(float(np.sum(svals * svals)), 1e-12)
        p_pos = p[p > 1e-12]
        eff_rank = math.exp(-float(np.sum(p_pos * np.log(p_pos))))
    else:
        eff_rank = float(len(clean_cols))

    return {
        "total_declared_axes": len(axis_matrix),
        "discriminating_axes_count": len(discriminating_names),
        "discriminating_axes": discriminating_names,
        "non_discriminating_axes": [k for k, v in axis_reports.items() if v["status"] == "NON_DISCRIMINATING"],
        "effective_independent_rank": eff_rank,
        "axes": axis_reports,
    }


def audit_interval_axes_informativeness(
    interval_matrix: dict[str, list[tuple[float, float]]],
    tol: float = 1e-12,
) -> dict[str, object]:
    """`UPG-06` & `UPG-19`: Endpoint- and width-aware interval Pareto axis audit (`SEP-106`, `SEP-131`).

    Mathematical theorem (`UPG-19`):
    - Removing an axis preserves BOTH `certainly_dominates` (L_x >= U_y) and `potentially_dominates` (U_x >= L_y)
      across all candidate pairs if and only if every candidate has the SAME zero-width point value (c, c)!
    - An axis with equal midpoints but unequal widths (e.g. [4.9, 5.1] vs [2.0, 8.0]), OR an axis with identical
      positive-width uncertainty intervals (e.g. [0, 10] vs [0, 10]), MUST be retained in `decision_active_axes`
      because L_x < U_y blocks false certain dominance!
    """
    if not interval_matrix:
        raise EpistemicInvariantError("interval_matrix cannot be empty.")
    lengths = {len(ivs) for ivs in interval_matrix.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise EpistemicInvariantError("All Pareto interval axes must share equal candidate length >= 2.")

    midpoints = {
        ax: [0.5 * (float(lo) + float(hi)) for lo, hi in ivs]
        for ax, ivs in interval_matrix.items()
    }
    base = audit_pareto_axes_informativeness(midpoints)

    decision_active: list[str] = []
    removable_point_constant: list[str] = []
    per_axis: dict[str, dict[str, object]] = {}

    for ax, ivs in interval_matrix.items():
        lows = np.asarray([float(lo) for lo, _ in ivs], dtype=np.float64)
        highs = np.asarray([float(hi) for _, hi in ivs], dtype=np.float64)
        if not (np.isfinite(lows).all() and np.isfinite(highs).all()) or np.any(lows > highs):
            raise EpistemicInvariantError(f"Invalid finite interval on Pareto axis {ax!r}.")
        widths = highs - lows
        ptp_lo = float(np.ptp(lows))
        ptp_hi = float(np.ptp(highs))
        max_w = float(np.max(widths))
        is_degenerate_constant = (max_w <= tol) and (ptp_lo <= tol) and (ptp_hi <= tol)
        if is_degenerate_constant:
            removable_point_constant.append(ax)
            status = "DEGENERATE_CONSTANT_REMOVABLE"
        elif ptp_lo <= tol and ptp_hi <= tol:
            decision_active.append(ax)
            status = "SHARED_INTERVAL_UNCERTAINTY_RETAINED"
        else:
            decision_active.append(ax)
            status = "ENDPOINT_DISCRIMINATING"

        base_ax = dict(base["axes"][ax])  # type: ignore[index]
        base_ax.update(
            {
                "lower_endpoint_ptp": ptp_lo,
                "upper_endpoint_ptp": ptp_hi,
                "max_interval_width": max_w,
                "interval_decision_status": status,
                "retained_for_dominance": not is_degenerate_constant,
            }
        )
        per_axis[ax] = base_ax

    return {
        "total_declared_axes": len(interval_matrix),
        "discriminating_axes_count": len(decision_active),
        "discriminating_axes": decision_active,
        "non_discriminating_axes": removable_point_constant,
        "effective_independent_rank": base["effective_independent_rank"],
        "axes": per_axis,
        "applicable_rules": ["SEP-060", "SEP-106", "SEP-131"],
    }
