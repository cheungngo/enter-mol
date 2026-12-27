"""Reported Empirical Outcome Denominator Auditor (Section 13.3, SEP-022)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReportedOutcomeRate:
    study_id: str
    k: int | None
    n: int | None
    denominator_kind: str  # e.g. "TOTAL_GENERATED" | "COMPUTATIONALLY_FILTERED" | "EXPERIMENTALLY_ASSESSED"
    endpoint: str
    host_id: str | None = None


def compare_reported_rates(a: ReportedOutcomeRate, b: ReportedOutcomeRate) -> str:
    """Reject direct numerical comparisons when denominator definitions or endpoints differ."""
    if a.denominator_kind != b.denominator_kind or a.denominator_kind == "UNSPECIFIED":
        return "INCOMPARABLE_DENOMINATORS"
    if a.endpoint != b.endpoint:
        return "INCOMPARABLE_ENDPOINTS"
    if a.n is None or b.n is None:
        return "MISSING_DENOMINATOR"
    if a.n <= 0 or b.n <= 0:
        return "INVALID_DENOMINATOR"
    if a.k is not None and (a.k < 0 or a.k > a.n):
        return "INVALID_DENOMINATOR"
    if b.k is not None and (b.k < 0 or b.k > b.n):
        return "INVALID_DENOMINATOR"
    return "ELIGIBLE_FOR_STATISTICAL_REVIEW"
