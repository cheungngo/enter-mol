"""Twelve-mode EnterMol Research Companion 4.0 (`Grounded`, `Develop`, `Plain`, `Compare`, `Review`, `Audit`,
`Identify`, `Challenge`, `Calibrate`, `Transport`, `Reproduce`, `Prioritize Evidence`) plus the 8-facet
Claim Challenge interface modeled on Enter Calculus Companion (`https://enter.grok.me/`)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.agents.reviewer.auditor import ReviewerAgent, ReviewVerdict
from entermol.core.entities.models import EvidenceClass, ModelCard, ReasoningMode
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.license_audit import audit_model_license
from entermol.credibility.reproducibility import summarize_reproducibility_posture
from entermol.evidence.claims.separation import SeparationRuleEngine
from entermol.evidence.contradictions.detector import ContradictionDetector
from entermol.evidence.emol03_reconciliation import summarize_emol03_r2_reconciliation
from entermol.evidence.information_value import CandidateEvidenceSource, rank_evidence_acquisition_candidates
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.identifiability.loss_bounds import audit_fibres
from entermol.literature.citations.witness import CitationWitness
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter, HardFilterEvidenceRetriever
from entermol.registry.publications.loader import ScientificRegistry
from entermol.transport.transport_penalty import GENOMIC_BOUNDARY_REFUSALS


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
        self.sep_engine = SeparationRuleEngine()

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

    def challenge_claim(self, claim_id: str) -> dict[str, object]:
        """Section 22.2: 8-facet Claim Challenge bundle for any registered ScientificClaim."""
        if claim_id not in self.registry.claims:
            raise EpistemicInvariantError(f"Unknown claim_id {claim_id!r}")
        claim = self.registry.claims[claim_id]
        paper = self.registry.papers[claim.paper_id]
        all_contradictions = self.contradiction_detector.detect(list(self.registry.claims.values()))
        claim_contradictions = [
            c.summary for c in all_contradictions if claim_id in (c.claim_a_id, c.claim_b_id)
        ]
        direct_premises = self.lineage.admitted_direct_premises(claim_id)
        paper_prereqs = self.lineage.admissible_premises(claim.paper_id)
        shared_peers = self.lineage.shared_lineage_peers(claim.model_id) if claim.model_id else []

        return {
            "claim_id": claim.id,
            "statement": claim.statement,
            "evidence": {
                "paper_id": paper.id,
                "paper_title": paper.title,
                "publication_type": paper.publication_type,
                "location": claim.location,
                "evidence_class": claim.evidence_class.value,
                "dataset_id": claim.dataset_id,
                "model_id": claim.model_id,
                "host_id": claim.host_id,
            },
            "assumptions": list(claim.assumptions) or [
                "Host reference convention and dataset split remain fixed to the originating study."
            ],
            "counterevidence": {
                "registered_contradictions": claim_contradictions,
                "automatic_resolution": False,
                "explicitly_refused_promotions": list(claim.explicitly_refused),
            },
            "dependencies": {
                "direct_admitted_premises": list(direct_premises["admitted"]),  # type: ignore[arg-type]
                "paper_declared_prerequisites": paper_prereqs,
                "model_shared_lineage_peers": shared_peers,
                "supersedes_transmits_premises": False,
            },
            "uncertainty": {
                "evidence_vector": claim.evidence_vector.model_dump(),
                "independent_validation": claim.independent_validation,
                "calibration_under_shift_verified": False,
            },
            "missing": [
                "Blinded prospective post-cutoff external replication cohort",
                "Group-conditional conformal coverage verification under scaffold/target shift",
            ]
            + ([f"Registered ScientificHost for {claim.id}"] if not claim.host_id else []),
            "reproduce": {
                "execution_level": "H2" if claim.evidence_class in (EvidenceClass.REPRODUCED, EvidenceClass.COMPUTATIONALLY_REPRODUCED) else "H1",
                "reproducibility_level": "R4" if claim.evidence_class == EvidenceClass.REPRODUCED else "R1",
                "cli_command": f"entermol claim-challenge {claim.id}",
                "api_endpoint": f"/api/v2/claims/{claim.id}/challenge",
            },
            "challenge": {
                "unsupported_stronger_interpretations": list(claim.limitations) + list(claim.explicitly_refused),
                "applicable_separation_rules": ["SEP-001", "SEP-008", "SEP-045", "SEP-061", "SEP-067"],
            },
            "bar_increment": 0,
        }

    def ask(
        self,
        question: str,
        mode: ReasoningMode = ReasoningMode.GROUNDED,
        scope: EvidenceScopeFilter | None = None,
        top_k: int = 5,
    ) -> CompanionAnswer:
        active_scope = scope or EvidenceScopeFilter()
        hits = self.retriever.retrieve(question, scope=active_scope, top_k=top_k)
        if not hits and mode in (
            ReasoningMode.IDENTIFY,
            ReasoningMode.CHALLENGE,
            ReasoningMode.CALIBRATE,
            ReasoningMode.TRANSPORT,
            ReasoningMode.REPRODUCE,
            ReasoningMode.PRIORITIZE_EVIDENCE,
        ) and active_scope.selected_paper_ids is None and not active_scope.require_experimental and not active_scope.require_independent_reproduction:
            hits = self.retriever.retrieve("molecular structure affinity ensemble perturbation benchmark", scope=active_scope, top_k=min(top_k, 3))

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
        elif mode == ReasoningMode.AUDIT:
            body, rules = self._render_audit(question, hits, matched_models, matched_claims)
        elif mode == ReasoningMode.IDENTIFY:
            body, rules = self._render_identify(question, hits)
        elif mode == ReasoningMode.CHALLENGE:
            body, rules = self._render_challenge(question, hits, matched_claims, contradictions)
        elif mode == ReasoningMode.CALIBRATE:
            body, rules = self._render_calibrate(question, hits)
        elif mode == ReasoningMode.TRANSPORT:
            body, rules = self._render_transport(question, hits)
        elif mode == ReasoningMode.REPRODUCE:
            body, rules = self._render_reproduce(question, hits)
        else:
            body, rules = self._render_prioritize_evidence(question, hits)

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
        if "toxicity" in ql or "scaffold" in ql or "emol03vq" in ql:
            rules.extend(["SEP-050", "SEP-051", "SEP-052"])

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

    def _render_identify(self, question: str, hits) -> tuple[str, tuple[str, ...]]:
        cert = audit_fibres(
            [
                ("2D_ACHIRAL_PHENYLETHANOL", 8.5),
                ("2D_ACHIRAL_PHENYLETHANOL", 5.0),
                ("2D_ACHIRAL_ETHYLBENZENE", 4.8),
            ]
        )
        lines = [
            "### Structural Identifiability & Representation Sufficiency Audit (`IDENTIFY` Mode · SIE 2.0)",
            "",
            "**Loss-Specific Empirical Fibre Bounds (`ALG-SIE-2`)**:",
            f"- Worst-case $L_\\infty$ minimax bound $B_\\infty(\\phi) = {cert['empirical_minimax_absolute_bound']:.4f}$ (witness half-diameter).",
            f"- Empirical $L_2$ RMSE lower bound $\\sqrt{{B_2^2(\\phi)}} = {cert['empirical_rmse_lower_bound']:.4f}$ (matched to benchmark RMSE; `SEP-047`).",
            f"- Empirical $L_1$ MAE lower bound $B_1(\\phi) = {cert['empirical_mae_lower_bound']:.4f}$.",
            f"- Singleton fibre fraction $= {cert['singleton_fraction']:.4f}$, `population_guarantee = {cert['population_guarantee']}` (`SEP-048`).",
            "",
            "**Multiscale Interpretation (`R0..R6`, `SEP-049`)**:",
            "Refining from achiral 2D graphs (`REP-R1`) to stereochemical (`REP-R2`) or 3D conformer (`REP-R4`) representations can eliminate observed collisions by turning fibres into singletons; zero empirical fibre bound does **not** guarantee out-of-sample generalization.",
            "",
            "**Grounded Passages**:",
        ]
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-004", "SEP-046", "SEP-047", "SEP-048", "SEP-049")

    def _render_challenge(self, question: str, hits, claims, all_contradictions) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Adversarial Counterexample & Contradiction Audit (`CHALLENGE` Mode · `automatic_resolution = False`)",
            "",
            "**Active Baseline Vulnerabilities & Counterexamples (`EMOL03_R2`)**:",
            "- **Activity-Cliff Vulnerability (`EMOL03vE`)**: Across 8 MoleculeACE targets ($15,408$ molecules), mean cliff RMSE is $0.8031$ vs non-cliff $0.6769$ ($\\Delta_{\\mathrm{cliff}} = +0.1262$, $+18.65\\%$, exact $2^8$ sign-flip one-sided $p = 1/256 = 0.003906$).",
            "- **Algebraic Coupling Risk (`EMOL03vI`)**: Row-1 closure residual is $-0.100143\\text{ kcal/mol}$, and derived $-T\\Delta S = \\Delta G - \\Delta H$ induces $\\operatorname{Cov}(\\Delta H, E) = \\operatorname{Cov}(\\Delta H, \\Delta G) - \\operatorname{Var}(\\Delta H)$ (`SEP-053`).",
            "- **Shared-Lineage Redundancy (`EMOL03vY`)**: $25$ study pairs share dataset/model lineage and cannot be counted as independent replications (`SEP-061`).",
            "- **Non-Discriminating Pareto Axis (`EMOL03vU`)**: `tractability = 1.0` across all displayed rows ($\\operatorname{Var} = 0$; `SEP-060`).",
        ]
        if all_contradictions:
            lines.extend(["", "**Preserved Registry Contradictions**:"])
            for c in all_contradictions[:3]:
                lines.append(f"- {c.summary}")
        lines.extend(["", "**Grounded Passages**:"])
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-041", "SEP-053", "SEP-060", "SEP-061", "SEP-067")

    def _render_calibrate(self, question: str, hits) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Shift-Aware Calibration & Selective Risk Audit (`CALIBRATE` Mode · Calibration 2.0)",
            "",
            "```text",
            "Verdict:",
            "    NOT ESTABLISHED",
            "",
            "Evidence:",
            "    EMOL03vQ",
            "",
            "Reported discrimination:",
            "    AUROC = 0.9019",
            "",
            "Reported calibration:",
            "    Nominal coverage = 0.9000",
            "    Empirical coverage = 0.7354",
            "",
            "Coverage deficit:",
            "    0.1646",
            "",
            "Reason:",
            "    The reported prediction-set coverage fails the",
            "    nominal reliability objective under scaffold shift.",
            "",
            "Remaining requirements:",
            "    Independent calibration cohort",
            "    Class-conditional coverage",
            "    Effective sample size",
            "    Prediction-set efficiency",
            "    External validation",
            "",
            "Applicable separations:",
            "    AUROC != calibration",
            "    Nominal coverage != empirical coverage",
            "",
            "BAR_INCREMENT:",
            "    0",
            "```",
            "",
            "**Grounded Passages**:",
        ]
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-050", "SEP-051", "SEP-052")

    def _render_transport(self, question: str, hits) -> tuple[str, tuple[str, ...]]:
        lines = [
            "### Cross-Modal Molecular–Genomic Transportability Audit (`TRANSPORT` Mode · `ALG-TRANS-1`)",
            "",
            "**Transport Penalty Criterion**: Cross-domain applicability requires direct evaluation of $\\Delta R_{\\mathrm{transport}} = R_{A \\to B} - R_{B \\to B}$ on matched entities and compatible measurement scales rather than cross-tissue correlation alone.",
            "",
            "**Enforced Genomic & Pharmacovigilance Boundaries (`enter-mol` × `enter-genomics`)**:",
        ]
        for (src_layer, dst_layer), (rule_id, msg) in list(GENOMIC_BOUNDARY_REFUSALS.items())[:5]:
            lines.append(f"- `{src_layer}` $\\not\\Rightarrow$ `{dst_layer}` (`{rule_id}`): {msg}")
        lines.append("- **OpenFDA FAERS Rule (`SEP-056`, `SEP-057`)**: Co-listed drugs require explicit `role_cod == 'PS'` verification and never establish incidence or causality.")
        lines.extend(["", "**Grounded Passages**:"])
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-029", "SEP-030", "SEP-032", "SEP-056", "SEP-057", "SEP-058")

    def _render_reproduce(self, question: str, hits) -> tuple[str, tuple[str, ...]]:
        rec = summarize_emol03_r2_reconciliation()
        anchors = rec["verified_anchors"]  # type: ignore[assignment]
        lines = [
            "### Execution & Reproducibility Reconstruction (`REPRODUCE` Mode · `H0..H5` × `R0..R6`)",
            "",
            "**Orthogonal Verification Axes (`SEP-043`, `SEP-044`, `SEP-066`)**:",
            "- **Hardware-Honest Execution (`H0..H5`)**: `H0` metadata verified $\\neq$ `H1` artifact parsed $\\neq$ `H2` outputs recomputed $\\neq$ `H3` algorithm executed $\\neq$ `H4` independent benchmark $\\neq$ `H5` wet-lab validation.",
            "- **Reproducibility Ladder (`R0..R6`)**: SHA-256 hash verification (`R1`) does not establish independent implementation (`R5`) or dataset replication (`R6`).",
            "",
            f"**Reconciled `EMOL03_R2` Baseline Summary (`{rec['reconciled_items_count']}` audited items)**:",
            f"- MoleculeACE 8-target baseline: `{anchors['moleculeace_8_targets_total_molecules']}` molecules, mean cliff penalty `+{anchors['mean_cliff_penalty']}` (`+{anchors['relative_rmse_increase_pct']}%`).",  # type: ignore[index]
            f"- `EMOL03vA` co-folding strata: `215 + 1,264 + 1,336 = 2,815` vs `3,026` total (`211` unaccounted systems explicitly tracked in `denominator_audit`).",
            "",
            "**Grounded Passages**:",
        ]
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-008", "SEP-043", "SEP-044", "SEP-065", "SEP-066")

    def _render_prioritize_evidence(self, question: str, hits) -> tuple[str, tuple[str, ...]]:
        ranked = rank_evidence_acquisition_candidates(
            [
                CandidateEvidenceSource(
                    source_id="EV-ACQ-CAL-COHORT",
                    description="Independent post-cutoff scaffold-disjoint calibration cohort",
                    target_bottleneck="EMOL03vQ 16.46 pp conformal coverage deficit",
                    expected_loss_before=0.1646,
                    expected_loss_after=0.0250,
                    acquisition_cost=1.2,
                    shared_lineage_redundancy=0.05,
                ),
                CandidateEvidenceSource(
                    source_id="EV-ACQ-STEREO-3D",
                    description="Chiral + protonation-enumerated 3D representation witness (REP-R3/R4)",
                    target_bottleneck="CHEMBL287 36 exact 2D representation collisions",
                    expected_loss_before=0.2369,
                    expected_loss_after=0.1150,
                    acquisition_cost=1.5,
                    shared_lineage_redundancy=0.10,
                ),
                CandidateEvidenceSource(
                    source_id="EV-ACQ-DUP-CHEMBL",
                    description="Re-packaged ChEMBL mirror overlapping existing training manifest",
                    target_bottleneck="Activity-cliff sample volume",
                    expected_loss_before=0.1262,
                    expected_loss_after=0.0800,
                    acquisition_cost=0.8,
                    shared_lineage_redundancy=0.92,
                ),
            ]
        )
        lines = [
            "### Lineage-Discounted Value of Information Ranking (`PRIORITIZE_EVIDENCE` Mode · `ALG-VOI-1`)",
            "",
            "**Ranked Public Evidence Additions (`VOI_c(e) = VOI_indep(e) / (Cost(e) + eps)`, `SEP-061`, `SEP-068`)**:",
        ]
        for idx, row in enumerate(ranked, start=1):
            lines.append(
                f"{idx}. **{row['source_id']}** ({row['description']}): "
                f"`VOI_c = {row['cost_adjusted_voi']}` (raw_VOI=`{row['raw_expected_voi']}`, "
                f"lineage_redundancy=`{row['shared_lineage_redundancy']}`, observed_gain=`{row['is_observed_gain']}`)."
            )
        lines.extend(["", "**Grounded Passages**:"])
        for h in hits[:3]:
            lines.append(f'- **[{h.paper.id} · {h.passage.location}]**: "{h.citation.verbatim_quote}"')
        return "\n".join(lines), ("SEP-061", "SEP-062", "SEP-068")
