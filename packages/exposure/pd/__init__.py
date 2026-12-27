"""M17 (`enter_pd`) — Emax modelling & clockwise / counter-clockwise PK/PD hysteresis loop area."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def detect_hysteresis(concentrations_time_ordered: list[float], effects_time_ordered: list[float]) -> dict[str, object]:
    """Compute signed shoelace loop integral int E dC separating counter-clockwise delay from acute tolerance."""
    c = np.asarray(concentrations_time_ordered, dtype=float)
    e = np.asarray(effects_time_ordered, dtype=float)
    if c.size < 4 or c.size != e.size:
        raise EpistemicInvariantError("detect_hysteresis requires >= 4 time-ordered (concentration, effect) pairs.")
    # Signed area under path in (C, E) plane: positive when up-limb effect < down-limb effect (counter-clockwise delay)
    dc = np.diff(c)
    e_mid = 0.5 * (e[:-1] + e[1:])
    signed_integral = float(-np.sum(e_mid * dc))
    norm_scale = max(1e-9, float((np.max(c) - np.min(c)) * (np.max(e) - np.min(e))))
    norm_hyst = signed_integral / norm_scale
    if norm_hyst > 0.08:
        direction = "COUNTER_CLOCKWISE_DELAY_OR_BIOPHASE_EQUILIBRATION"
    elif norm_hyst < -0.08:
        direction = "CLOCKWISE_ACUTE_TOLERANCE_OR_ACTIVE_METABOLITE"
    else:
        direction = "NO_MATERIAL_HYSTERESIS"
    return {
        "signed_loop_integral": round(signed_integral, 6),
        "normalized_hysteresis_index": round(norm_hyst, 6),
        "classification": direction,
    }
