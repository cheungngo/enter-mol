"""Generative Binder & Antibody Research Provenance package (Frontier 3 / Pillar P8, SEP-020..SEP-023)."""

from entermol.design.evidence_audit import audit_generative_study
from entermol.design.model_cards import REGISTERED_GENERATIVE_STUDIES
from entermol.design.reported_outcomes import ReportedOutcomeRate, compare_reported_rates
from entermol.design.research_records import (
    GenerativeAvailabilitySpec,
    GenerativeDesignStudyRecord,
    GenerativeReportedOutcomesSpec,
    GenerativeVerificationSpec,
)

__all__ = [
    "GenerativeAvailabilitySpec",
    "GenerativeDesignStudyRecord",
    "GenerativeReportedOutcomesSpec",
    "GenerativeVerificationSpec",
    "REGISTERED_GENERATIVE_STUDIES",
    "ReportedOutcomeRate",
    "audit_generative_study",
    "compare_reported_rates",
]
