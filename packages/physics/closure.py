"""Thermodynamic Closure Residual Auditor r_i = Delta G_i - Delta H_i - (-T Delta S_i) (Section 11.1)."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_thermodynamic_closure(
    delta_g_kcal_mol: list[float],
    delta_h_kcal_mol: list[float],
    minus_t_delta_s_kcal_mol: list[float],
    tolerance_kcal_mol: float = 0.05,
) -> dict[str, object]:
    """Verify Delta G = Delta H + (-T Delta S) across calorimetric records (catches EMOL03vI -0.100143 residual)."""
    dg = np.asarray(delta_g_kcal_mol, dtype=float)
    dh = np.asarray(delta_h_kcal_mol, dtype=float)
    mtds = np.asarray(minus_t_delta_s_kcal_mol, dtype=float)
    if dg.shape != dh.shape or dg.shape != mtds.shape or dg.size < 1:
        raise EpistemicInvariantError("Mismatched or empty arrays in audit_thermodynamic_closure.")
    if not (np.isfinite(dg).all() and np.isfinite(dh).all() and np.isfinite(mtds).all()):
        raise EpistemicInvariantError("Non-finite thermodynamic quantities supplied.")

    # Identity: Delta G = Delta H - T Delta S = Delta H + (-T Delta S) => r_i = Delta G_i - Delta H_i - (-T Delta S_i)
    residuals = dg - dh - mtds
    abs_res = np.abs(residuals)
    flagged_indices = [int(i) for i, val in enumerate(abs_res) if float(val) > tolerance_kcal_mol]

    return {
        "n_records": int(dg.size),
        "tolerance_kcal_mol": tolerance_kcal_mol,
        "residuals_kcal_mol": [round(float(r), 6) for r in residuals],
        "max_abs_residual_kcal_mol": round(float(np.max(abs_res)), 6),
        "closure_violation_count": len(flagged_indices),
        "flagged_row_indices": flagged_indices,
        "closure_verified": len(flagged_indices) == 0,
    }
