"""M31 (`enter_translation`) — Preclinical-to-clinical species transportability & surrogate endpoint audit."""
from __future__ import annotations


def audit_preclinical_to_clinical_translation(
    preclinical_species: str,
    target_ortholog_pocket_identity: float,
    unbound_brain_or_tissue_kp_uu_measured: bool,
    endpoint_is_unvalidated_surrogate: bool,
) -> dict[str, object]:
    gaps: list[str] = []
    if target_ortholog_pocket_identity < 0.85:
        gaps.append("LOW_ORTHOLOG_POCKET_SEQUENCE_IDENTITY")
    if not unbound_brain_or_tissue_kp_uu_measured:
        gaps.append("MISSING_UNBOUND_TARGET_TISSUE_EXPOSURE_KPUU")
    if endpoint_is_unvalidated_surrogate:
        gaps.append("UNVALIDATED_SURROGATE_BIOMARKER")
    return {
        "preclinical_species": preclinical_species,
        "translation_gaps": gaps,
        "clinical_efficacy_established": False,
        "readiness": "BRIDGE_GAPS_IDENTIFIED" if gaps else "PRECLINICAL_PACKAGE_COHERENT_PENDING_TRIAL",
    }
