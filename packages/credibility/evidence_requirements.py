"""Non-compensatory Context-of-Use Credibility Predicate (EQ-0115, SEP-038, SEP-039)."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.context_of_use import ContextOfUseRecord

ALLOWED_CREDIBILITY_STATUSES = frozenset(
    {
        "EVIDENCE_REQUIREMENTS_MET",
        "EVIDENCE_INCOMPLETE",
        "MANDATORY_REQUIREMENT_FAILED",
        "NOT_ASSESSED",
        "EXPERT_REVIEW_REQUIRED",
    }
)

FORBIDDEN_REGULATORY_CLAIMS = frozenset(
    {
        "FDA_APPROVED",
        "EU_COMPLIANT",
        "CLINICALLY_VALIDATED",
    }
)


def evaluate_credibility_readiness(
    cou: ContextOfUseRecord,
    status_overrides: dict[str, str] | None = None,
) -> dict[str, object]:
    r"""Compute EQ-0115 Ready(H) = /\_{r_i in R(H)} [S(r_i) = SATISFIED] (strictly non-compensatory)."""
    if not cou.requirements:
        return {
            "context_id": cou.id,
            "status": "NOT_ASSESSED",
            "all_mandatory_satisfied": False,
            "satisfied": [],
            "incomplete_or_unknown": [],
            "failed": [],
            "applicable_rules": ["SEP-037", "SEP-038", "SEP-039"],
        }

    merged = dict(cou.requirement_statuses)
    if status_overrides:
        merged.update(status_overrides)  # type: ignore[arg-type]

    satisfied: list[str] = []
    incomplete: list[str] = []
    failed: list[str] = []

    for req in cou.requirements:
        st = merged.get(req, "UNKNOWN")
        if st == "SATISFIED":
            satisfied.append(req)
        elif st == "FAILED":
            failed.append(req)
        else:
            incomplete.append(req)

    if failed:
        status = "MANDATORY_REQUIREMENT_FAILED"
    elif incomplete:
        status = "EVIDENCE_INCOMPLETE"
    elif cou.intended_use.clinical_use or cou.intended_use.category in ("REGULATORY_FILING_SUPPORT", "CLINICAL_DECISION"):
        status = "EXPERT_REVIEW_REQUIRED"
    elif cou.review.scientific_review != "VERIFIED":
        status = "EXPERT_REVIEW_REQUIRED"
    else:
        status = "EVIDENCE_REQUIREMENTS_MET"

    if status in FORBIDDEN_REGULATORY_CLAIMS or status not in ALLOWED_CREDIBILITY_STATUSES:
        raise EpistemicInvariantError(f"SEP-039 violation: illegal credibility status {status!r}")

    return {
        "context_id": cou.id,
        "model_id": cou.model.id,
        "intended_use_category": cou.intended_use.category,
        "status": status,
        "all_mandatory_satisfied": (len(satisfied) == len(cou.requirements)),
        "satisfied": satisfied,
        "incomplete_or_unknown": incomplete,
        "failed": failed,
        "transfers_to_clinical_use": False,
        "constitutes_regulatory_approval": False,
        "applicable_rules": ["SEP-037", "SEP-038", "SEP-039"],
    }
