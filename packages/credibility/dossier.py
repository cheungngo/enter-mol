"""Context-specific Credibility & Reproducibility Dossier builder (Section 17 & CLI `credibility dossier`)."""
from __future__ import annotations

from entermol.core.entities.models import ModelCard, ScientificClaim
from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.credibility.context_of_use import ContextOfUseRecord, RegulatoryPolicyRecord
from entermol.credibility.evidence_requirements import evaluate_credibility_readiness
from entermol.credibility.license_audit import audit_model_license
from entermol.credibility.reproducibility import summarize_reproducibility_posture


def build_credibility_dossier(
    cou: ContextOfUseRecord,
    model: ModelCard,
    claims: list[ScientificClaim],
    policies: list[RegulatoryPolicyRecord],
) -> Result[dict[str, object]]:
    readiness = evaluate_credibility_readiness(cou)
    lic_audit = audit_model_license(model)
    repro = summarize_reproducibility_posture(model, claims)

    dossier = {
        "context_of_use": cou.model_dump(),
        "readiness_evaluation": readiness,
        "license_audit": lic_audit,
        "reproducibility_posture": repro,
        "referenced_regulatory_policies": [p.model_dump() for p in policies],
        "disclaimer": (
            "EnterMol credibility dossiers audit registered scientific evidence requirements for a specific "
            "Context of Use only. They never constitute FDA approval, EU AI Act conformity, or clinical validation (SEP-039)."
        ),
    }
    flags = [
        Flag(
            "DOSSIER_SCOPE_BOUND",
            "SEPARATION_NOTICE",
            f"Context {cou.id} readiness={readiness['status']} (non-transferable across contexts; SEP-038/SEP-039).",
        )
    ]
    return Result(
        value=dossier,
        provenance=Provenance(
            engine="CredibilityDossierBuilder",
            engine_version="0.2.0",
            input_sha256=compute_sha256({"cou": cou.id, "model": model.id}),
            source_ids=(cou.id, model.id),
        ),
        flags=tuple(flags),
    )
