"""Context-of-Use (COU) specification inspired by FDA Jan 2025 draft AI credibility principles (Section 17.1)."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class QuestionOfInterestSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str


class IntendedUseSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: Literal["RESEARCH_ONLY", "PRECLINICAL_TRIAGE", "REGULATORY_FILING_SUPPORT", "CLINICAL_DECISION"] = "RESEARCH_ONLY"
    decision_support: bool = False
    clinical_use: bool = False


class CouModelRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    revision: str = "REGISTERED_REVISION"


class CouReviewState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scientific_review: Literal["VERIFIED", "PENDING", "FAILED"] = "PENDING"
    regulatory_review: Literal["NOT_PERFORMED", "REQUIRES_EXTERNAL_AUTHORITY"] = "NOT_PERFORMED"


class ContextOfUseRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    question_of_interest: QuestionOfInterestSpec
    intended_use: IntendedUseSpec = Field(default_factory=IntendedUseSpec)
    model: CouModelRef
    requirements: list[str]
    requirement_statuses: dict[str, Literal["SATISFIED", "PARTIAL", "FAILED", "UNKNOWN"]] = Field(default_factory=dict)
    review: CouReviewState = Field(default_factory=CouReviewState)


class RegulatoryPolicyRecord(BaseModel):
    """Versioned regulatory reference record (never hardcoded compliance logic)."""

    model_config = ConfigDict(extra="forbid")

    policy_id: str
    jurisdiction: str
    title: str
    document_status: Literal["DRAFT_GUIDANCE", "ENACTED_REVISED_TIMELINE", "UNDER_REVIEW"]
    authority: str
    retrieved_at: str
    applicability_status: Literal["REQUIRES_REVIEW", "OUT_OF_SCOPE_EARLY_RESEARCH"] = "REQUIRES_REVIEW"
    intended_purpose_required: bool = True
    key_dates: dict[str, str] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    supersedes: str | None = None
    review_required: bool = True
