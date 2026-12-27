"""Checkpoint-specific 8-axis licensing auditor (SEP-009) distinguishing FAIR Chemistry License v1 from MIT/Apache-2.0."""
from __future__ import annotations

from entermol.core.entities.models import LicenseAxisStatus, ModelCard


def audit_model_license(model: ModelCard) -> dict[str, object]:
    lic = model.licensing
    spdx = lic.source_code_spdx
    is_fair_chem = "fair-chemistry" in spdx.lower() or "fair-chemistry" in lic.external_service_terms.lower()

    unknown_axes = [
        axis
        for axis, val in (
            ("source_code", lic.source_code),
            ("model_weights", lic.model_weights),
            ("training_data", lic.training_data),
            ("evaluation_data", lic.evaluation_data),
            ("generated_outputs", lic.generated_outputs),
            ("redistribution_rights", lic.redistribution_rights),
            ("commercial_use", lic.commercial_use),
        )
        if val in (LicenseAxisStatus.UNKNOWN, LicenseAxisStatus.REVIEW_REQUIRED)
    ]

    unrestricted_open = (
        lic.commercially_deployable
        and not is_fair_chem
        and lic.external_service_terms in ("none", "")
    )

    warnings: list[str] = []
    if is_fair_chem:
        warnings.append(
            "FAIR Chemistry License v1 is NOT equivalent to MIT or unrestricted generic open-source; "
            "geographic and acceptable-use restrictions require separate legal review."
        )
    if unknown_axes:
        warnings.append(f"Unknown or review-required license axes do not default to permission: {unknown_axes}.")
    if not lic.commercially_deployable:
        warnings.append("SEP-009: Checkpoint is restricted or requires commercial review prior to production pipeline deployment.")

    return {
        "model_id": model.id,
        "name": model.name,
        "version": model.version,
        "source_code_spdx": spdx,
        "commercially_deployable_unrestricted": unrestricted_open,
        "is_fair_chemistry_custom_license": is_fair_chem,
        "unknown_or_review_axes": unknown_axes,
        "external_service_terms": lic.external_service_terms,
        "warnings": warnings,
    }


def audit_all_model_licenses(models: dict[str, ModelCard]) -> list[dict[str, object]]:
    return [audit_model_license(models[mid]) for mid in sorted(models.keys())]
