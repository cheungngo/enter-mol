"""Principled Selective Abstention Policy emitting `LiftedV2.abstained` (Sections 7.5 & 17)."""
from __future__ import annotations

from entermol.core.lifted_v2 import LiftedV2
from entermol.core.schemas.lifted import EpistemicInvariantError


def apply_selective_abstention(
    predictions: list[float],
    uncertainties: list[float],
    max_uncertainty_tau: float,
    out_of_support_flags: list[bool] | None = None,
    provenance_prefix: str = "PROV-SEL",
) -> list[LiftedV2[float]]:
    if len(predictions) != len(uncertainties):
        raise EpistemicInvariantError("Mismatched predictions and uncertainties in apply_selective_abstention.")
    oos = out_of_support_flags or [False] * len(predictions)
    if len(oos) != len(predictions):
        raise EpistemicInvariantError("Mismatched out_of_support_flags length.")

    out: list[LiftedV2[float]] = []
    for idx, (yhat, uval, is_oos) in enumerate(zip(predictions, uncertainties, oos)):
        pid = f"{provenance_prefix}-{idx + 1:04d}"
        if is_oos:
            out.append(LiftedV2.abstained("unsupported_distribution_shift_out_of_support", provenance_id=pid))
        elif uval > max_uncertainty_tau:
            out.append(LiftedV2.abstained(f"uncertainty_{uval:.4f}_exceeds_tau_{max_uncertainty_tau:.4f}", provenance_id=pid))
        else:
            out.append(LiftedV2.estimated(float(yhat), provenance_id=pid))
    return out
