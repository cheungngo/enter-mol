"""Generative biological design provenance and retrospective study records (Frontier 3, SEP-020..SEP-023).

Scoped strictly to registered research provenance, availability splits, and denominator auditing;
does not implement autonomous biological sequence generation or closed-loop optimization.
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class GenerativeAvailabilitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    public_documentation: Literal["AVAILABLE", "PARTIAL", "UNAVAILABLE", "UNDER_REVIEW"] = "AVAILABLE"
    source_code: Literal["OPEN_PERMISSIVE", "NON_COMMERCIAL", "CLOSED", "UNDER_REVIEW"] = "UNDER_REVIEW"
    weights: Literal["OPEN_PERMISSIVE", "NON_COMMERCIAL", "ENTERPRISE_CLOSED", "UNAVAILABLE", "UNDER_REVIEW"] = "UNDER_REVIEW"
    hosted_service: Literal["PUBLIC_WEB", "ENTERPRISE_CONTRACT", "NONE", "UNDER_REVIEW"] = "UNDER_REVIEW"


class GenerativeReportedOutcomesSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_generated: int | None = None
    total_evaluated: int | None = None
    total_experimentally_assessed: int | None = None
    experimental_outcomes: int | None = None
    denominator_kind: str = "UNSPECIFIED"
    endpoint: str = "nanomolar_binding_presence"


class GenerativeVerificationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author_reported: bool = True
    computational_cross_check_only: bool = False
    independently_reproduced: bool = False


class GenerativeDesignStudyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    record_type: Literal["PUBLISHED_GENERATIVE_STUDY"] = "PUBLISHED_GENERATIVE_STUDY"
    model_id: str
    model_name: str
    checkpoint_revision: str = "UNKNOWN"
    host_id: str | None = None
    availability: GenerativeAvailabilitySpec = Field(default_factory=GenerativeAvailabilitySpec)
    reported_outcomes: GenerativeReportedOutcomesSpec = Field(default_factory=GenerativeReportedOutcomesSpec)
    verification: GenerativeVerificationSpec = Field(default_factory=GenerativeVerificationSpec)
    limitations: list[str] = Field(default_factory=list)
