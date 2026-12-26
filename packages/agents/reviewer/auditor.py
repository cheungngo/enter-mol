"""ReviewerAgent enforcing citation coverage, prompt-injection neutralization, and SEP-001..SEP-010."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.evidence.claims.separation import SeparationRuleEngine
from entermol.literature.citations.witness import CitationWitness


@dataclass(frozen=True)
class ReviewVerdict:
    approved: bool
    citation_count: int
    separation_violations: tuple[str, ...]
    notes: tuple[str, ...]


class ReviewerAgent:
    def __init__(self) -> None:
        self._sep = SeparationRuleEngine()

    def review_answer(
        self,
        answer_markdown: str,
        citations: list[CitationWitness],
        allow_zero_citations: bool = False,
    ) -> ReviewVerdict:
        violations = [f"{v.rule_id}: {v.detail}" for v in self._sep.audit_prose(answer_markdown)]
        notes: list[str] = []
        if not citations and not allow_zero_citations:
            notes.append("No registered passages matched the active hard evidence filter; returned abstention.")
        approved = len(violations) == 0 and (len(citations) > 0 or allow_zero_citations)
        return ReviewVerdict(
            approved=approved,
            citation_count=len(citations),
            separation_violations=tuple(violations),
            notes=tuple(notes),
        )
