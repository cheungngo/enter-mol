"""Generative design study auditor enforcing SEP-020..SEP-023."""
from __future__ import annotations

from entermol.design.research_records import GenerativeDesignStudyRecord


def audit_generative_study(study: GenerativeDesignStudyRecord) -> dict[str, object]:
    open_weights = study.availability.weights == "OPEN_PERMISSIVE"
    complete_denom = (
        study.reported_outcomes.total_generated is not None
        and study.reported_outcomes.total_evaluated is not None
        and study.reported_outcomes.total_experimentally_assessed is not None
    )
    notices: list[str] = []
    if not open_weights:
        notices.append("SEP-023: Public report/announcement does not supply open-permissive checkpoint weights.")
    if not complete_denom:
        notices.append("SEP-022: Incomplete generated -> filtered -> assayed outcome denominator chain.")
    if not study.verification.independently_reproduced:
        notices.append("SEP-008/SEP-020: Outcomes remain author-reported without independent external reproduction.")

    return {
        "study_id": study.id,
        "model_id": study.model_id,
        "open_weights_available": open_weights,
        "complete_denominator_chain": complete_denom,
        "independently_reproduced": study.verification.independently_reproduced,
        "separation_notices": notices,
        "applicable_rules": ["SEP-020", "SEP-021", "SEP-022", "SEP-023"],
    }
