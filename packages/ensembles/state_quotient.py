"""M12 (`enter_ensemble`) — Molecular State Quotient (MSQ, Section 11.2, `SEP-072`, `Math02-A`).

Quantifies state-variance and multimodality information discarded when a conformational
ensemble E = {(x_i, w_i)} is collapsed to a scalar mean summary o = sum_i w_i f(x_i).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_molecular_state_quotient(
    observable_values: list[float],
    weights: list[float] | None = None,
    physical_bounds: tuple[float, float] | None = None,
) -> dict[str, object]:
    """Algorithm MSQ (Section 11.2): Compute mean summary o, ensemble variance, Kish ESS, and
    the exact Bhatia-Davis variance ambiguity range [0, (b - o)(o - a)] over all ensembles sharing mean o.
    """
    f = np.asarray(observable_values, dtype=float)
    if f.size < 2 or not np.isfinite(f).all():
        raise EpistemicInvariantError("audit_molecular_state_quotient requires >= 2 finite observable values.")
    if weights is None:
        w = np.full(f.size, 1.0 / float(f.size), dtype=float)
    else:
        w_raw = np.asarray(weights, dtype=float)
        if w_raw.size != f.size or np.any(w_raw < 0.0) or float(np.sum(w_raw)) <= 0.0:
            raise EpistemicInvariantError("Invalid ensemble weights.")
        w = w_raw / float(np.sum(w_raw))

    mean_o = float(np.sum(w * f))
    var_e = float(np.sum(w * ((f - mean_o) ** 2)))
    ess = 1.0 / float(np.sum(w * w))
    entropy = float(-np.sum(w[w > 0] * np.log(w[w > 0])))

    a, b = (float(np.min(f)), float(np.max(f))) if physical_bounds is None else physical_bounds
    if a > mean_o + 1e-9 or b < mean_o - 1e-9:
        raise EpistemicInvariantError("physical_bounds [a, b] must contain ensemble mean o.")

    # Exact Bhatia-Davis supremum of variance among distributions on [a, b] with mean o; infimum is 0 (Dirac at o)
    max_possible_variance = max(0.0, (b - mean_o) * (mean_o - a))

    return {
        "algorithm": "MSQ",
        "emc_branch": "EMC-III",
        "enter_principle": "Math02-A",
        "retained_mean_summary": round(mean_o, 6),
        "observed_ensemble_variance": round(var_e, 6),
        "bhatia_davis_variance_ambiguity_diameter": round(max_possible_variance, 6),
        "effective_sample_size_kish": round(ess, 6),
        "weight_shannon_entropy_nats": round(entropy, 6),
        "single_summary_recovers_ensemble_distribution": False,
        "applicable_rules": ["SEP-072"],
    }
