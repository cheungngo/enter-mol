"""Multi-agent ResearchCoordinator orchestrating Literature, Benchmark, Contradiction, and Reviewer agents."""
from __future__ import annotations

from entermol.agents.evidence.companion import CompanionAnswer, EnterMolCompanion
from entermol.core.entities.models import ReasoningMode
from entermol.literature.retrieval.hard_filter import EvidenceScopeFilter
from entermol.registry.publications.loader import ScientificRegistry


class ResearchCoordinator:
    """Constrained scientific coordinator: read-only over registered tools, zero wet-lab synthesis permissions."""

    AUTONOMOUS_SYNTHESIS_EXECUTION_ALLOWED: bool = False

    def __init__(self, registry: ScientificRegistry) -> None:
        self.registry = registry
        self.companion = EnterMolCompanion(registry)

    def investigate(
        self,
        question: str,
        mode: ReasoningMode = ReasoningMode.GROUNDED,
        scope: EvidenceScopeFilter | None = None,
    ) -> CompanionAnswer:
        return self.companion.ask(question=question, mode=mode, scope=scope)
