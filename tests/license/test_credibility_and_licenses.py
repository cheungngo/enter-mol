from __future__ import annotations

from entermol.credibility import (
    ALLOWED_CREDIBILITY_STATUSES,
    FORBIDDEN_REGULATORY_CLAIMS,
    ContextOfUseRecord,
    CouModelRef,
    CouReviewState,
    IntendedUseSpec,
    QuestionOfInterestSpec,
    audit_model_license,
    build_credibility_dossier,
    evaluate_credibility_readiness,
)
from entermol.registry import ScientificRegistry


def test_missing_mandatory_requirement_blocks_readiness_non_compensatory() -> None:
    # Ten satisfied items must NEVER compensate for one missing/failed requirement
    reqs = [f"REQ-{i}" for i in range(11)]
    statuses = {f"REQ-{i}": "SATISFIED" for i in range(10)}
    statuses["REQ-10"] = "UNKNOWN"
    cou = ContextOfUseRecord(
        id="COU-TEST-NC",
        question_of_interest=QuestionOfInterestSpec(description="Non-compensatory check"),
        intended_use=IntendedUseSpec(category="RESEARCH_ONLY"),
        model=CouModelRef(id="MODEL-BOLTZ-2"),
        requirements=reqs,
        requirement_statuses=statuses,  # type: ignore[arg-type]
        review=CouReviewState(scientific_review="VERIFIED"),
    )
    res = evaluate_credibility_readiness(cou)
    assert res["status"] == "EVIDENCE_INCOMPLETE"
    assert res["status"] in ALLOWED_CREDIBILITY_STATUSES
    assert res["status"] not in FORBIDDEN_REGULATORY_CLAIMS


def test_research_context_not_clinical_and_dossier_not_regulatory_approval() -> None:
    reg = ScientificRegistry.load()
    cou_ok = reg.contexts_of_use["COU-0001"]
    dos = build_credibility_dossier(
        cou=cou_ok,
        model=reg.models[cou_ok.model.id],
        claims=list(reg.claims.values()),
        policies=list(reg.regulatory_policies.values()),
    ).value
    assert dos["readiness_evaluation"]["status"] == "EVIDENCE_REQUIREMENTS_MET"
    assert dos["readiness_evaluation"]["transfers_to_clinical_use"] is False
    assert dos["readiness_evaluation"]["constitutes_regulatory_approval"] is False

    # Clinical context requires expert review even if checklist items are marked satisfied
    cou_clin = cou_ok.model_copy(
        update={
            "id": "COU-CLIN",
            "intended_use": IntendedUseSpec(category="CLINICAL_DECISION", decision_support=True, clinical_use=True),
        }
    )
    assert evaluate_credibility_readiness(cou_clin)["status"] == "EXPERT_REVIEW_REQUIRED"

    # Regulatory policies verify Section 2 corrections (FDA Jan 2025 is DRAFT; EU AI Act revised dates)
    fda = reg.regulatory_policies["POLICY-FDA-AI-DRAFT-2025-01"]
    eu = reg.regulatory_policies["POLICY-EU-AI-001"]
    assert fda.document_status == "DRAFT_GUIDANCE"
    assert "2027-12-02" in eu.key_dates.values()
    assert "2028-08-02" in eu.key_dates.values()


def test_unknown_license_not_unrestricted_and_fair_chemistry_distinct_from_mit() -> None:
    reg = ScientificRegistry.load()
    uma_lic = audit_model_license(reg.models["MODEL-UMA-S-1P2P1"])
    assert uma_lic["is_fair_chemistry_custom_license"] is True
    assert uma_lic["commercially_deployable_unrestricted"] is False

    chai2_lic = audit_model_license(reg.models["MODEL-CHAI-2"])
    assert chai2_lic["commercially_deployable_unrestricted"] is False
