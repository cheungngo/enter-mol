"""M25 (`enter_repurpose`) — Indication-aware signature reversal & negative-trial conflict audit."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_repurposing_hypothesis(
    drug_id: str,
    indication_id: str,
    disease_log2fc: list[float],
    drug_perturbation_log2fc: list[float],
    prior_negative_trials: int = 0,
    same_cellular_context: bool = False,
) -> dict[str, object]:
    d = np.asarray(disease_log2fc, dtype=float)
    p = np.asarray(drug_perturbation_log2fc, dtype=float)
    if d.size < 4 or d.size != p.size or np.linalg.norm(d) < 1e-12 or np.linalg.norm(p) < 1e-12:
        raise EpistemicInvariantError("Non-trivial matched expression vectors of length >= 4 required.")
    cos = float((d @ p) / (np.linalg.norm(d) * np.linalg.norm(p)))
    reverses_signature = cos < -0.25
    if prior_negative_trials > 0:
        status = "CONTRADICTED_BY_PRIOR_NEGATIVE_CLINICAL_TRIAL"
    elif reverses_signature and same_cellular_context:
        status = "EXPLORATORY_CONTEXT_MATCHED_HYPOTHESIS"
    elif reverses_signature:
        status = "UNBRIDGED_CELL_LINE_REVERSAL_ONLY"
    else:
        status = "NO_TRANSCRIPTOMIC_REVERSAL"
    return {
        "drug_id": drug_id,
        "indication_id": indication_id,
        "signature_cosine": round(cos, 6),
        "prior_negative_trials": prior_negative_trials,
        "status": status,
        "bar_increment": 0,
    }
