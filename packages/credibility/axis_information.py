"""Pareto Axis Informativeness & Effective Rank Auditor (Section 14.1 — catches constant tractability = 1.0)."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_pareto_axes_informativeness(
    axis_matrix: dict[str, list[float | None]],
) -> dict[str, object]:
    """Inspect unique values, variance, missing fraction, and SVD effective rank across Pareto objectives."""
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
            "variance": round(var_val, 8),
            "std_dev": round(sd_val, 8),
            "missing_fraction": round(miss_frac, 6),
            "status": status,
            "included_in_effective_dimension": not non_disc,
        }
        if not non_disc and miss_frac == 0.0:
            discriminating_names.append(name)
            arr = np.asarray(finite, dtype=float)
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
        "effective_independent_rank": round(eff_rank, 4),
        "axes": axis_reports,
    }
