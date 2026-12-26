"""Three-mode EnterMol Research Companion (`Grounded`, `Develop`, `Plain`) modeled on enter.grok.me."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.agents.reviewer.auditor import ReviewerAgent, ReviewVerdict
from entermol.core.entities.models import EvidenceClass, ReasoningMode
from entermol.evidence.contradictions.detector import ContradictionDetector
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.literature.citations.witness import CitationWitness
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter, HardFilterEvidenceRetriever
from entermol.registry.publications.loader import ScientificRegistry


@dataclass(frozen=True)
class CompanionAnswer:
    mode: ReasoningMode
    question: str
    scope_summary: dict[str, object]
    answer_markdown: str
    citations: list[CitationWitness]
    surfaced_claim_ids: list[str]
    contradictions_flagged: list[str]
    unresolved_problem_ids: list[str]
    bar_increment: int
    review: ReviewVerdict


class EnterMolCompanion:
    def __init__(self, registry: ScientificRegistry) -> None:
        self.registry = registry
        self.retriever = HardFilterEvidenceRetriever(list(registry.papers.values()))
        self.contradiction_detector = ContradictionDetector()
        self.lineage = PremiseClosureEngine(registry.connections, list(registry.hypotheses.values()))
        self.reviewer = ReviewerAgent()

    def ask(
        self,
        question: str,
        mode: ReasoningMode = ReasoningMode.GROUNDED,
        scope: EvidenceScopeFilter | None = None,
        top_k: int = 5,
    ) -> CompanionAnswer:
        active_scope = scope or EvidenceScopeFilter()
        hits = self.retriever.retrieve(question, scope=active_scope, top_k=top_k)

        scope_summary: dict[str, object] = {
            "selected_paper_ids": sorted(active_scope.selected_paper_ids) if active_scope.selected_paper_ids else "ALL_REGISTERED",
            "selected_topics": sorted(active_scope.selected_topics) if active_scope.selected_topics else "ALL_TOPICS",
            "include_preprints": active_scope.include_preprints,
            "require_experimental": active_scope.require_experimental,
            "require_independent_reproduction": active_scope.require_independent_reproduction,
            "hard_filter_semantics": "boolean_set_restriction_not_ranking_boost",
        }

        if not hits:
            abstention = (
                "**No admissible evidence in active hard-filter scope.**\n\n"
                "Per EnterMol's hard-filter rule, manuscript and evidence-type selections act as strict Boolean "
                "restrictions rather than soft ranking boosts. Widen the manuscript selection or enable preprints "
                "to inspect author-reported findings."
            )
            verdict = self.reviewer.review_answer(abstention, [], allow_zero_citations=True)
            return CompanionAnswer(
                mode=mode,
                question=question,
                scope_summary=scope_summary,
                answer_markdown=abstention,
                citations=[],
                surfaced_claim_ids=[],
                contradictions_flagged=[],
                unresolved_problem_ids=sorted(self.registry.problems.keys()),
                bar_increment=0,
                review=verdict,
            )

        hit_paper_ids = {h.paper.id for h in hits}
        matched_claims = [c for c in self.registry.claims.values() if c.paper_id in hit_paper_ids]
        contradictions = self.contradiction_detector.detect(list(self.registry.claims.values()))
        relevant_contradictions = [
            c.summary for c in contradictions
            if (self.registry.claims[c.claim_a_id].paper_id in hit_paper_ids)
            or (self.registry.claims[c.claim_b_id].paper_id in hit_paper_ids)
        ]

        q_lower = question.lower()
        relevant_problems = [
            p.id
            for p in self.registry.problems.values()
            if any(tok in p.title.lower() or tok in p.question.lower() for tok in q_lower.split() if len(tok) >= 4)
        ] or sorted(self.registry.problems.keys())[:2]

        citations = [h.citation for h in hits]

        if mode == ReasoningMode.GROUNDED:
            body = self._render_grounded(hits, matched_claims, relevant_contradictions, relevant_problems)
        elif mode == ReasoningMode.DEVELOP:
            body = self._render_develop(hits, relevant_problems)
        else:
            body = self._render_plain(hits, relevant_contradictions)

        verdict = self.reviewer.review_answer(body, citations)
        return CompanionAnswer(
            mode=mode,
            question=question,
            scope_summary=scope_summary,
            answer_markdown=body,
            citations=citations,
            surfaced_claim_ids=[c.id for c in matched_claims],
            contradictions_flagged=relevant_contradictions,
            unresolved_problem_ids=relevant_problems,
            bar_increment=0,
            review=verdict,
        )

    def _render_grounded(self, hits, claims, contradictions: list[str], problem_ids: list[str]) -> str:
        author_claims = [c for c in claims if c.evidence_class == EvidenceClass.AUTHOR_REPORTED]
        repro_claims = [c for c in claims if c.evidence_class in (EvidenceClass.REPRODUCED, EvidenceClass.MEASURED)]

        lines = ["### Registered Evidence Synthesis (`GROUNDED` Mode)", "", "**1. Primary Registered Passages**"]
        for h in hits:
            lines.append(
                f'- **[{h.paper.id} · {h.passage.location}]** ({h.paper.publication_type}, {h.paper.year}): '
                f'"{h.citation.verbatim_quote}"'
            )

        lines.extend(["", "**2. Author-Reported vs Independently Reproduced Claims (`SEP-008`)**"])
        if repro_claims:
            for c in repro_claims[:4]:
                lines.append(f"- `{c.evidence_class.value}` [{c.id} / {c.paper_id}]: {c.statement}")
        else:
            lines.append("- No `REPRODUCED` or `MEASURED` claim matched inside the restricted manuscript filter.")
        for c in author_claims[:4]:
            lim = f" *(Limitations: {', '.join(c.limitations)})*" if c.limitations else ""
            lines.append(f"- `{c.evidence_class.value}` [{c.id} / {c.paper_id}]: {c.statement}{lim}")

        if contradictions:
            lines.extend(["", "**3. Contradictions & Dataset Limitations**"])
            for ct in contradictions:
                lines.append(f"- {ct}")

        lines.extend(["", "**4. Unresolved Standing Questions**"])
        for pid in problem_ids:
            prob = self.registry.problems[pid]
            lines.append(f"- **{pid} ({prob.title})**: {prob.question}")
        return "\n".join(lines)

    def _render_develop(self, hits, problem_ids: list[str]) -> str:
        lines = [
            "### Exploratory Research Plan (`DEVELOP` Mode · `PROPOSAL` · `BAR_INCREMENT = 0`)",
            "Plans are drafted strictly from registered open problems, scope limits, and declared prerequisites. "
            "Source dependencies and separations are not treated as formal premises.",
            "",
            "**Declared-Input Prerequisite Passages (Printed in Full)**",
        ]
        for h in hits[:3]:
            prereqs = self.lineage.admissible_premises(h.paper.id)
            prereq_note = f" (Admissible upstream prerequisites: {', '.join(prereqs)})" if prereqs else " (Root record)"
            lines.append(f'- **{h.paper.id} ({h.passage.location})**{prereq_note}: "{h.citation.verbatim_quote}"')

        lines.extend(["", "**Proposed Falsification Protocol (`HYPOTHESIS`, Non-Promotional)**"])
        for pid in problem_ids:
            prob = self.registry.problems[pid]
            lines.append(
                f"- Target **{pid} ({prob.title})**: Evaluate scaffold-disjoint and temporal-cutoff-clean holdouts, "
                "pair PoseBusters steric validation (`SEP-005`) with 40 ns explicit-water MD retention (`SEP-006`), "
                "and report survivorship-complete denominators before comparing against wet-lab measurements."
            )
        lines.extend(
            [
                "",
                "*Emergence Notice*: Crossing a separation boundary (e.g., inferring functional bioactivity from static "
                "pose confidence) remains a purple proposal bridge and never increments standing problem bars.",
            ]
        )
        return "\n".join(lines)

    def _render_plain(self, hits, contradictions: list[str]) -> str:
        lines = [
            "### Accessible Scientific Explanation (`PLAIN` Mode)",
            "Modern molecular AI predicts how drug-like molecules and proteins fit together in 3D, how much energy "
            "different shapes cost, and whether a compound might be absorbed safely—while keeping computer estimates "
            "strictly separate from laboratory proof.",
            "",
            "**What the Registered Studies Show**",
        ]
        for h in hits[:3]:
            lines.append(f"- From **{h.paper.title}** ([{h.paper.id}]): {h.citation.verbatim_quote}")
        lines.extend(
            [
                "",
                "**Why a Good-Looking 3D Fit Can Still Fail in the Lab (`SEP-002` / `SEP-006`)**",
                "A static 3D snapshot leaves out jostling water molecules and flexible protein loops at body temperature. "
                "Even when a model reports high geometric confidence, the molecule can clash subtly with nearby atoms or "
                "drift out of the binding pocket within billionths of a second unless verified dynamically and tested in wet-lab assays.",
            ]
        )
        if contradictions:
            lines.extend(["", f"**Active Scientific Disagreements**: {contradictions[0]}"])
        return "\n".join(lines)
