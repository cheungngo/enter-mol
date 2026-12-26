"""Typed connection graph and non-transitive premise guard inspired by enter.grok.me/connections.

Core rule: 'A line is not a permission to treat one paper's theorem as another's premise.
A source dependency, a separation, and a mathematical link are not prerequisites.
Purple marks a proposal (Emergence); nothing in Emergence is written into formal premises.'
"""
from __future__ import annotations

from collections import deque

from entermol.core.entities.models import ConnectionEdge, EdgeKind, HypothesisRecord


class PremiseClosureEngine:
    """Computes admissible formal premises while blocking leakage across separation or emergence edges."""

    def __init__(
        self,
        edges: list[ConnectionEdge],
        hypotheses: list[HypothesisRecord] | None = None,
    ) -> None:
        self._edges = list(edges)
        self._hypothesis_ids = {h.id for h in (hypotheses or [])}

    def admissible_premises(self, target_id: str) -> list[str]:
        """Return upstream IDs connected strictly by chains of `DECLARED_PREREQUISITE` edges.

        Any `HYPOTHESIS`, `SOURCE_DEPENDENCY`, `SEPARATION`, `CONTRADICTION`, or
        `EMERGENCE_PROPOSAL` node/edge is strictly excluded.
        """
        reverse_prereqs: dict[str, list[str]] = {}
        for edge in self._edges:
            if edge.kind == EdgeKind.DECLARED_PREREQUISITE:
                if edge.source_id not in self._hypothesis_ids:
                    reverse_prereqs.setdefault(edge.target_id, []).append(edge.source_id)

        visited: set[str] = set()
        order: list[str] = []
        queue: deque[str] = deque(reverse_prereqs.get(target_id, []))
        while queue:
            curr = queue.popleft()
            if curr in visited or curr == target_id or curr in self._hypothesis_ids:
                continue
            visited.add(curr)
            order.append(curr)
            for parent in reverse_prereqs.get(curr, []):
                if parent not in visited:
                    queue.append(parent)
        return sorted(order)

    def separation_boundaries_for(self, node_id: str) -> list[ConnectionEdge]:
        return [
            e
            for e in self._edges
            if e.kind == EdgeKind.SEPARATION and (e.source_id == node_id or e.target_id == node_id)
        ]

    def emergence_proposals(self) -> list[ConnectionEdge]:
        """Return purple proposal bridges (kept strictly outside formal premise closure)."""
        return [e for e in self._edges if e.kind == EdgeKind.EMERGENCE_PROPOSAL]
