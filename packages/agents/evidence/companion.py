"""Six-mode EnterMol Research Companion (`Grounded`, `Develop`, `Plain`, `Compare`, `Review`, `Audit`)
modeled on Enter Calculus Companion (`enter.grok.me`)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.agents.reviewer.auditor import ReviewerAgent, ReviewVerdict
from entermol.core.entities.models import EvidenceClass, ModelCard, ReasoningMode
from entermol.credibility.license_audit import audit_model_license
from entermol.credibility.reproducibility import summarize_reproducibility_posture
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
    applicable_rules: tuple[str, ...] = ()


class EnterMolCompanion:
    def __init__(self, registry: ScientificRegistry) -> None:
        self.registry = registry
        self.retriever = HardFilterEvidenceRetriever(
            list(registry.papers.values()),
            claims=list(registry.claims.values()),
            equations=list(registry.equations.values()),
        )
        self.contradiction_detector = ContradictionDetector(hosts=registry.hosts)
        self.lineage = PremiseClosureEngine(registry.connections, list(registry.hypotheses.values()))
        self.reviewer = ReviewerAgent()

    def _match_models_in_question(self, question: str) -> list[ModelCard]:
        ql = question.lower()
        matched: list[ModelCard] = []
        for m in sorted(self.registry.models.values(), key=lambda x: x.id):
            tokens = [
                m.id.lower(),
                m.name.lower().split("(")[0].strip(),
                m.name.lower().split("/")[0].strip(),
            ]
            if "uma" in m.id.lower() and "uma" in ql:
                matched.append(m)
            elif "mace" in m.id.lower() and "mace" in ql:
                matched.append(m)
            elif "bioemu-2" in m.id.lower() and ("bioemu-2" in ql or "bioemu2" in ql):
                matched.append(m)
            elif any(t and len(t) >= 4 and t in ql for t in tokens):
                matched.append(m)
        return matched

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
            "include_preprints": active_scope.include_preprints and not active_scope.exclude_preprints,
            "require_experimental": active_scope.require_experimental,
            "require_independent_reproduction": active_scope.require_independent_reproduction,
            "require_registered_host": active_scope.require_registered_host,
            "hard_filter_semantics": "boolean_set_restriction_not_ranking_boost",
        }

        if not hits:
            abstention = (
                "**No admissible evidence in active hard-filter scope (`NO_IN_SCOPE_EVIDENCE`).**\n\n"
                "Per EnterMol's hard-filter rule (`EQ-0117`), manuscript and evidence-type selections act as strict Boolean "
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
                applicable_rules=("SEP-008",),
            )

        hit_paper_ids = {h.paper.id for h in hits}
        matched_claims = [c for c in self.registry.claims.values() if c.paper_id in hit_paper_ids]
        contradictions = self.contradiction_detector.detect(list(self.registry.claims.values()))
        relevant_contradictions = [
            c.summary
            for c in contradictions
            if (self.registry.claims[c.claim_a_id].paper_id in hit_paper_ids)
            or (self.registry.claims[c.claim_b_id].paper_id in hit_paper_ids)
        ]

        q_lower = question.lower()
        relevant_problems = [
            p.id
            for p in sorted(self.registry.problems.values(), key=lambda x: x.id)
            if any(tok in p.title.lower() or tok in p.question.lower() for tok in q_lower.split() if len(tok) >= 4)
        ] or sorted(self.registry.problems.keys())[:2]

        citations = [h.citation for h in hits]
        matched_models = self._match_models_in_question(question)

        if mode == ReasoningMode.GROUNDED:
            body, rules = self._render_grounded(question, hits, matched_claims, relevant_contradictions, relevant_problems)
        elif mode == ReasoningMode.DEVELOP:
            body, rules = self._render_develop(hits, relevant_problems)
        elif mode == ReasoningMode.PLAIN:
            body, rules = self._render_plain(hits, relevant_contradictions)
        elif mode == ReasoningMode.COMPARE:
            body, rules = self._render_compare(question, hits, matched_models, matched_claims)
        elif mode == ReasoningMode.REVIEW:
            body, rules = self._render_review(question, hits, matched_models, matched_claims)
        else:
            body, rules = self._render_audit(question, hits, matched_models, matched_claims)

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
            applicable_rules=rules,
        )

    def _render_grounded(
        self,
        question: str,
        hits,
        claims,
        contradictions: list[str],
        problem_ids: list[str],
    ) -> tuple[str, tuple[str, ...]]:
        ql = question.lower()
        rules: list[str] = ["SEP-008"]
        if "bioemu" in ql or "ensemble" in ql or "equilibrium" in ql:
            rules.extend(["SEP-011", "SEP-012", "SEP-013", "SEP-014"])
        if "iptm" in ql or "boltz" in ql or "affinity" in ql:
            rules.extend(["SEP-002", "SEP-003", "SEP-006"])

        author_claims = [c for c in claims if c.evidence_class == EvidenceClass.AUTHOR_REPORTED]
        repro_claims = [
            c
            for c in claims
            if c.evidence_class in (EvidenceClass.REPRODUCED, EvidenceClass.MEASURED, EvidenceClass.COMPUTATIONALLY_REPRODUCED)
        ]
        pending_claims = [c for c in claims if c.evidence_class == EvidenceClass.PENDING_SOURCE_VERIFICATION]

        lines = ["### Registered Evidence Synthesis (`GROUNDED` Mode)", ""]
        if ("bioemu" in ql or "ensemble" in ql) and ("equilibrium" in ql or "calibrated" in ql or "population" in ql):
            lines.extend(
                [
                    "**Direct Evidence Determination**: Not established by model sampling alone (`SEP-012`, `SEP-013`, `SEP-014`).",
                    "- **Established**: Registered model generates conformational ensembles.",
                    "- **Not Established**: Experimentally calibrated Boltzmann state populations or measured kinetic rates without explicit reweighting and spectroscopic anchors (`BRIDGE-0002`).",
                    "",
                ]
            )

        lines.append("**1. Primary Registered Passages**")
        for h in hits:
            lines.append(
                f'- **[{h.paper.id} · {h.passage.location}]** ({h.paper.publication_type}, {h.paper.year}): '
                f'"{h.citation.verbatim_quote}"'
            )

        lines.extend(["", "**2. Evidence Classification Separation (`SEP-008`)**"])
        if repro_claims:
            for c in repro_claims[:4]:
                lines.append(f"- `{c.evidence_class.value}` [{c.id} / {c.paper_id}]: {c.statement}")
        else:
            lines.append("- No `REPRODUCED` or `MEASURED` claim matched inside the restricted manuscript filter.")
        for c in author_claims[:4]:
            lim = f" *(Limitations: {', '.join(c.limitations)})*" if c.limitations else ""
            lines.append(f"- `{c.evidence_class.value}` [{c.id} / {c.paper_id}]: {c.statement}{lim}")
        for c in pending_claims[:2]:
            lines.append(f"- `{c.evidence_class.value}` [{c.id} / {c.paper_id}]: {c.statement}")

        if contradictions:
            lines.extend(["", "**3. Contradictions & Dataset Limitations**"])
            for ct in contradictions:
                lines.append(f"- {ct}")

        lines.extend(["", "**4. Applicable Separation Rules & Unresolved Standing Questions**"])
        lines.append(f"- **Active Separation Rules**: {', '.join(sorted(set(rules)))}")
        for pid in problem_ids[:3]:
            prob = self.registry.problems[pid]
            lines.append(f"- **{pid} ({prob.title})**: {prob.question}")
        return "\n".join(lines), tuple(sorted(set(rules)))

    def _render_develop(self, hits, problem_ids: list[str]) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Exploratory Research Plan (`DEVELOP` Mode · `PROPOSAL` · `BAR_INCREMENT = 0`)",
            "Plans are drafted strictly from registered open problems, scope limits, and declared prerequisites. "
            "Source dependencies, successor relations (`SUPERSEDES`), and separations are not treated as formal premises.",
            "",
            "**Declared-Input Prerequisite Passages (Printed in Full)**",
        ]
        for h in hits[:3]:
            prereqs = self.lineage.admissible_premises(h.paper.id)
            prereq_note = f" (Admissible upstream prerequisites: {', '.join(prereqs)})" if prereqs else " (Root record)"
            lines.append(f'- **{h.paper.id} ({h.passage.location})**{prereq_note}: "{h.citation.verbatim_quote}"')

        lines.extend(["", "**Proposed Falsification Protocol (`HYPOTHESIS`, Non-Promotional)**"])
        for pid in problem_ids[:3]:
            prob = self.registry.problems[pid]
            lines.append(
                f"- Target **{pid} ({prob.title})**: Evaluate common temporal post-cutoff cohorts (`VIEW-006`), "
                "verify host compatibility (`EQ-0101`), pair PoseBusters steric validation (`SEP-005`) with "
                "statistical-mechanical MD reweighting (`SEP-006`, `SEP-012`), and report survivorship-complete denominators."
            )
        lines.extend(
            [
                "",
                "*Emergence & Bridge Notice*: Crossing a separation boundary requires an explicit `ConditionalBridgeContract` "
                "(`EQ-0116`) and never increments standing problem bars (`SEP-040`).",
            ]
        )
        return "\n".join(lines), ("SEP-005", "SEP-006", "SEP-040")

    def _render_plain(self, hits, contradictions: list[str]) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Accessible Scientific Explanation (`PLAIN` Mode)",
            "Modern molecular AI predicts 3D structures, conformational shapes, atomic forces, and cellular gene-expression "
            "shifts—while keeping computer predictions strictly separate from wet-lab measurements.",
            "",
            "**What the Registered Studies Show**",
        ]
        for h in hits[:3]:
            lines.append(f"- From **{h.paper.title}** ([{h.paper.id}]): {h.citation.verbatim_quote}")
        lines.extend(
            [
                "",
                "**Why Computer Confidence Is Not Laboratory Proof (`SEP-002` / `SEP-006` / `SEP-012`)**",
                "A static 3D snapshot or an uncalibrated ensemble sample leaves out jostling water molecules, exact energy "
                "balances, and real cellular complexity. High geometric confidence or frequent model samples remain "
                "computational hypotheses until confirmed by calibrated physics and laboratory experiments.",
            ]
        )
        if contradictions:
            lines.extend(["", f"**Active Scientific Disagreements**: {contradictions[0]}"])
        return "\n".join(lines), ("SEP-002", "SEP-006", "SEP-012")

    def _render_compare(
        self,
        question: str,
        hits,
        models: list[ModelCard],
        claims,
    ) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Scientific Host & Cohort Comparison (`COMPARE` Mode)",
            "",
            "**Result**: Insufficiently specified universal comparison unless pinned to a common `ScientificHost` (`EQ-0101`) and `VIEW-006` common temporal cohort (`EQ-0110`).",
            "",
            "**Required Before Admitting a Direct Ranking**:",
            "- Common reference dataset and versioned split.",
            "- Compatible level of theory, energy/affinity reference convention, and physical units.",
            "- Common error reduction definition (e.g., `PER_COMPONENT_3N` vs `PER_ATOM_VECTOR_NORM`).",
            "- Registered checkpoint revisions and verified training cutoffs (`T_common = max_j T_j`).",
            "- Separate 8-axis commercial licensing comparison (`SEP-009`).",
        ]
        if models:
            lines.extend(["", "**Matched Registered Model Profiles**"])
            for m in models:
                cutoff = m.training_cutoff or "Not established (blocks common temporal cohort)"
                lines.append(
                    f"- **{m.name}** (`{m.id}`, v{m.version}): cutoff=`{cutoff}`, "
                    f"license=`{m.licensing.source_code_spdx}` (unrestricted_commercial=`{m.licensing.commercially_deployable}`)."
                )
        lines.extend(["", "**Supporting Registered Passages**"])
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        lines.append("\nA universal `#1 model` ranking is not admitted in EnterMol (`SEP-018`, `SEP-019`, `SEP-033`).")
        return "\n".join(lines), ("SEP-009", "SEP-018", "SEP-019", "SEP-033", "SEP-034")

    def _render_review(
        self,
        question: str,
        hits,
        models: list[ModelCard],
        claims,
    ) -> tuple[str, tuple[str, ...]]:
        ql = question.lower()
        rules = ["SEP-001", "SEP-008", "SEP-021", "SEP-036"]
        if "cell" in ql or "crispr" in ql:
            rules.extend(["SEP-028", "SEP-031"])
        if "ensemble" in ql or "bioemu" in ql:
            rules.extend(["SEP-012", "SEP-013"])

        lines = [
            "### Epistemic Claim & Premise Review (`REVIEW` Mode)",
            "",
            "**Decision**: Unsupported cross-layer promotion blocked unless required bridge premises are independently satisfied.",
            "",
            "**Epistemic Audit Findings**:",
            "- Computational concordance or high internal confidence is distinct from experimental evidence (`SEP-001`, `SEP-002`, `SEP-021`).",
            "- Potential shared dependencies across training corpora (PDB/AFDB/ChEMBL), model lineage, and benchmark splits reduce effective independent evidence (`SEP-036`, `EQ-0114`).",
            "- Source dependencies and successor checkpoints (`SUPERSEDES`) do not transmit formal premises.",
            "",
            "**Relevant Separation Rules**: " + ", ".join(sorted(set(rules))),
            "",
            "**Referenced Registered Passages**:",
        ]
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        lines.append("\n**Admissible Scientific Conclusion**: Host-bound computational observation only (`BAR_INCREMENT = 0`).")
        return "\n".join(lines), tuple(sorted(set(rules)))

    def _render_audit(
        self,
        question: str,
        hits,
        models: list[ModelCard],
        claims,
    ) -> tuple[str, tuple[str, ...]]:
        target_models = models or sorted(self.registry.models.values(), key=lambda x: x.id)[:3]
        lines = [
            "### Deterministic Reproducibility, Licensing & Credibility Audit (`AUDIT` Mode)",
            "",
        ]
        for m in target_models:
            lic = audit_model_license(m)
            repro = summarize_reproducibility_posture(m, list(self.registry.claims.values()))
            lines.append(
                f"- **{m.name}** (`{m.id}`): cutoff_registered=`{repro['training_cutoff_registered']}`, "
                f"unrestricted_commercial=`{lic['commercially_deployable_unrestricted']}`, "
                f"fair_chem_custom_license=`{lic['is_fair_chemistry_custom_license']}`, "
                f"reproduced_claims=`{len(repro['independently_reproduced_claims'])}`, "
                f"pending_claims=`{len(repro['pending_or_author_only_claims'])}`."
            )
            for w in lic["warnings"][:2]:
                lines.append(f"  - *Audit Notice*: {w}")

        lines.extend(["", "**Grounded Audit Passages**"])
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        lines.append(
            "\n*Governance Invariant*: Context-specific research readiness never constitutes FDA approval, "
            "EU AI Act compliance, or clinical validation (`SEP-038`, `SEP-039`)."
        )
        return "\n".join(lines), ("SEP-009", "SEP-034", "SEP-037", "SEP-038", "SEP-039")
