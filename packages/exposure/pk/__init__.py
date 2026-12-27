"""M16 (`enter_pk`) — Noncompartmental Analysis (NCA) with linear-up / log-down AUC & extrapolation audit."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def noncompartmental_analysis(times_hr: list[float], concentrations: list[float], terminal_points: int = 3) -> dict[str, object]:
    """Compute Cmax, Tmax, linear-up/log-down AUC_{0-t}, terminal half-life, and AUC_{0-inf} extrapolation pct."""
    t = np.asarray(times_hr, dtype=float)
    c = np.asarray(concentrations, dtype=float)
    if t.size < 4 or t.size != c.size or np.any(np.diff(t) <= 0.0) or np.any(c < 0.0):
        raise EpistemicInvariantError("NCA requires >= 4 strictly increasing times and non-negative concentrations.")

    idx_max = int(np.argmax(c))
    cmax = float(c[idx_max])
    tmax = float(t[idx_max])

    auc_last = 0.0
    for i in range(t.size - 1):
        dt = float(t[i + 1] - t[i])
        c1, c2 = float(c[i]), float(c[i + 1])
        if c2 >= c1 or c1 <= 1e-12 or c2 <= 1e-12:
            auc_last += 0.5 * (c1 + c2) * dt
        else:
            auc_last += ((c1 - c2) / math.log(c1 / c2)) * dt

    pos_mask = c > 1e-12
    t_pos = t[pos_mask]
    c_pos = c[pos_mask]
    if t_pos.size < terminal_points or terminal_points < 2:
        raise EpistemicInvariantError("Insufficient positive terminal concentrations for half-life estimation.")
    t_term = t_pos[-terminal_points:]
    log_c_term = np.log(c_pos[-terminal_points:])
    slope, _ = np.polyfit(t_term, log_c_term, 1)
    lambda_z = float(-slope)
    if lambda_z <= 1e-9:
        return {
            "cmax": round(cmax, 6),
            "tmax_hr": round(tmax, 6),
            "auc_0_last": round(auc_last, 6),
            "terminal_phase_identifiable": False,
        }

    half_life = math.log(2.0) / lambda_z
    auc_extrap = float(c_pos[-1]) / lambda_z
    auc_inf = auc_last + auc_extrap
    extrap_pct = 100.0 * auc_extrap / max(auc_inf, 1e-12)

    return {
        "cmax": round(cmax, 6),
        "tmax_hr": round(tmax, 6),
        "auc_0_last": round(auc_last, 6),
        "auc_0_inf": round(auc_inf, 6),
        "extrapolated_auc_pct": round(extrap_pct, 4),
        "lambda_z_per_hr": round(lambda_z, 6),
        "terminal_half_life_hr": round(half_life, 6),
        "terminal_phase_identifiable": extrap_pct <= 20.0,
    }
