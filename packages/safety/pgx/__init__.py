"""M20 (`enter_pgx`) — Pharmacogenomic guideline & population allele-frequency applicability."""
from __future__ import annotations


def evaluate_pgx_evidence(
    gene: str,
    drug: str,
    cpic_level: str | None,
    source_ancestry: str,
    target_ancestry: str,
    clinical_pk_bridged: bool = False,
) -> dict[str, object]:
    actionable_research = cpic_level in {"A", "A/B", "B"}
    cross_pop_verified = (source_ancestry == target_ancestry) or clinical_pk_bridged
    return {
        "gene": gene,
        "drug": drug,
        "cpic_level": cpic_level,
        "guideline_evidence_tier": "STRONG_REGISTERED" if actionable_research else "PROVISIONAL_OR_MISSING",
        "population_transport_verified": cross_pop_verified,
        "clinical_prescribing_advice": "BLOCKED_NON_CLINICAL",
    }
