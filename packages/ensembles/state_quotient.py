"""M12 (`enter_ensemble`) — Molecular State Quotient (MSQ 2.0, `UPG-20`, Section 11.2, `SEP-072`, `SEP-127`).

Distinguishes:
1. Distributions supported anywhere on a continuous interval `[a, b]` (Bhatia–Davis variance envelope).
2. Distributions supported on a fixed finite set of known states constrained by multiple observables
   (delegating exact LP target bounds to `entermol.ensembles.moment_identification`, `NEW-18`).
"""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_molecular_state_quotient(
    observable_values: list[float],
    weights: list[float] | None = None,
    physical_bounds: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Algorithm MSQ (Section 11.2): Compute mean summary o, ensemble variance, Kish ESS, and
    the exact Bhatia-Davis variance ambiguity range [0, (b - o)(o - a)] at full float64 precision.
    """
    f = np.asarray(observable_values, dtype=np.float64)
    if f.size < 2 or not np.isfinite(f).all():
        raise EpistemicInvariantError("audit_molecular_state_quotient requires >= 2 finite observable values.")
    if weights is None:
        w = np.full(f.size, 1.0 / float(f.size), dtype=np.float64)
    else:
        w_raw = np.asarray(weights, dtype=np.float64)
        if w_raw.size != f.size or np.any(w_raw < 0.0) or float(np.sum(w_raw)) <= 0.0:
            raise EpistemicInvariantError("Invalid ensemble weights.")
        w = w_raw / float(np.sum(w_raw))

    mean_o = float(np.sum(w * f))
    var_e = float(np.sum(w * ((f - mean_o) ** 2)))
    ess = 1.0 / float(np.sum(w * w))
    entropy = float(-np.sum(w[w > 0] * np.log(w[w > 0])))

    a, b = (float(np.min(f)), float(np.max(f))) if physical_bounds is None else (float(physical_bounds[0]), float(physical_bounds[1]))
    if a > mean_o + 1e-9 or b < mean_o - 1e-9:
        raise EpistemicInvariantError("physical_bounds [a, b] must contain ensemble mean o.")

    max_possible_variance = max(0.0, (b - mean_o) * (mean_o - a))

    return {
        "algorithm": "MSQ",
        "emc_branch": "EMC-III",
        "enter_principle": "Math02-A",
        "retained_mean_summary": mean_o,
        "observed_ensemble_variance": var_e,
        "bhatia_davis_variance_ambiguity_diameter": max_possible_variance,
        "effective_sample_size_kish": ess,
        "weight_shannon_entropy_nats": entropy,
        "support_model": "CONTINUOUS_INTERVAL_ENVELOPE",
        "single_summary_recovers_ensemble_distribution": False,
        "applicable_rules": ["SEP-072", "SEP-127"],
    }
