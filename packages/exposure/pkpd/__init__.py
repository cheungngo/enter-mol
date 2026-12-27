"""M18 (`enter_pkpd`) — Exposure Equivalence and Recovery (EER, Section 12.4).

Identifies flip-flop and structural non-identifiability where distinct (k_a, k_e, V/F) parameter
tuples produce identical observed exposure summaries O(theta) = (AUC, Cmax, Tmax, t_{1/2}).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def bateman_oral_summaries(dose: float, ka: float, ke: float, v_over_f: float) -> dict[str, float]:
    if dose <= 0.0 or ka <= 0.0 or ke <= 0.0 or v_over_f <= 0.0 or abs(ka - ke) < 1e-6:
        raise EpistemicInvariantError("Invalid 1-compartment oral Bateman parameters.")
    auc = dose / (v_over_f * ke)
    tmax = math.log(ka / ke) / (ka - ke)
    cmax = (dose / v_over_f) * (ka / (ka - ke)) * (math.exp(-ke * tmax) - math.exp(-ka * tmax))
    # Terminal slope is min(ka, ke)!
    t_half_terminal = math.log(2.0) / min(ka, ke)
    return {"auc": auc, "cmax": cmax, "tmax": tmax, "t_half": t_half_terminal}


def audit_exposure_equivalence_recovery(
    dose: float,
    observed_auc: float,
    observed_cmax: float,
    observed_tmax: float,
    observed_t_half: float,
    rel_tolerance: float = 0.08,
    unbound_fraction_known: bool = False,
) -> dict[str, object]:
    """Algorithm EER (Section 12.4): Search (ka, ke) parameter grid including flip-flop pairs
    to test whether individual absorption/elimination parameters are uniquely recovered from summaries.
    """
    if min(dose, observed_auc, observed_cmax, observed_tmax, observed_t_half) <= 0.0:
        raise EpistemicInvariantError("Exposure summaries and dose must be strictly positive.")

    k_slow = math.log(2.0) / observed_t_half
    candidates: list[dict[str, float]] = []

    for fast_mult in np.linspace(1.25, 12.0, 44):
        k_fast = k_slow * float(fast_mult)
        for ka_cand, ke_cand in ((k_fast, k_slow), (k_slow, k_fast)):
            vf_cand = dose / (observed_auc * ke_cand)
            sim = bateman_oral_summaries(dose, ka_cand, ke_cand, vf_cand)
            err = max(
                abs(sim["cmax"] - observed_cmax) / observed_cmax,
                abs(sim["tmax"] - observed_tmax) / observed_tmax,
                abs(sim["t_half"] - observed_t_half) / observed_t_half,
            )
            if err <= rel_tolerance:
                candidates.append({"ka": round(ka_cand, 6), "ke": round(ke_cand, 6), "v_over_f": round(vf_cand, 6)})

    ka_vals = [c["ka"] for c in candidates]
    ke_vals = [c["ke"] for c in candidates]
    flip_flop_ambiguous = any(c["ka"] < c["ke"] for c in candidates) and any(c["ka"] > c["ke"] for c in candidates)

    return {
        "algorithm": "EER",
        "emc_branch": "EMC-III",
        "compatible_parameter_family_size": len(candidates),
        "flip_flop_kinetics_ambiguity": flip_flop_ambiguous,
        "ka_range": [min(ka_vals), max(ka_vals)] if ka_vals else None,
        "ke_range": [min(ke_vals), max(ke_vals)] if ke_vals else None,
        "status_summary": {
            "observed_exposure_summaries": "available",
            "compartment_model_fit": "acceptable" if candidates else "rejected",
            "individual_parameters": "partially_identifiable" if (len(candidates) > 1 or flip_flop_ambiguous) else "identifiable",
            "unbound_exposure": "available" if unbound_fraction_known else "insufficient_evidence",
            "tissue_exposure": "not_established",
            "extrapolation_beyond_observed_population": "unsupported",
            "patient_specific_dosing_recommendation": "BLOCKED_RESEARCH_ONLY",
        },
        "applicable_rules": ["SEP-070"],
    }
