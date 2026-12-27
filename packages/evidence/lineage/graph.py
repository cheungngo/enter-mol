"""12-kind typed connection graph and non-transitive premise guard inspired by enter.grok.me/connections.

Core laws:
  1. Only `DECLARED_PREREQUISITE` edges with verified passages and verified scope transmit formal premises.
  2. `SUPERSEDES != DECLARED_PREREQUISITE`: a successor checkpoint or paper never silently inherits claims,
     licenses, or verification statuses from its predecessor.
  3. `SHARED_LINEAGE`, `MODEL_DEPENDENCY`, and `DATASET_DEPENDENCY` expose correlated ancestry (`SEP-036`)
     without transmitting premises.
  4. `CONDITIONAL_BRIDGE` and `EMERGENCE_PROPOSAL` carry `BAR_INCREMENT = 0` and never leak into premises.
"""
from __future__ import annotations

from collections import deque

from entermol.core.entities.models import ConnectionEdge, EdgeKind, HypothesisRecord


class PremiseClosureEngine:
    """Computes admissible formal premises while blocking leakage across separation, successor, or emergence edges."""

    def __init__(
        self,
        edges: list[ConnectionEdge],
        hypotheses: list[HypothesisRecord] | None = None,
    ) -> None:
        self._edges = list(edges)
        self._hypothesis_ids = {h.id for h in (hypotheses or [])}

    def admitted_direct_premises(self, target_id: str, require_passage: bool = True) -> dict[str, list[object]]:
        """Direct non-transitive premise inspection per Section 8.2:
        Premises(C) = { P : (P -> target_id, DECLARED_PREREQUISITE) in G with verified passage & scope }.
        """
        admitted: list[str] = []
        rejected: list[ConnectionEdge] = []
        for edge in self._edges:
            if edge.target_id != target_id:
                continue
            if edge.kind != EdgeKind.DECLARED_PREREQUISITE:
                rejected.append(edge)
                continue
            if edge.source_id in self._hypothesis_ids:
                rejected.append(edge)
                continue
            if require_passage and not edge.verified_passage_id:
                rejected.append(edge)
                continue
            if not edge.scope_verified:
                rejected.append(edge)
                continue
            admitted.append(edge.source_id)
        return {
            "admitted": sorted(set(admitted)),
            "non_premise_connections": rejected,
        }

    def admissible_premises(self, target_id: str) -> list[str]:
        """Return upstream IDs connected strictly by verified `DECLARED_PREREQUISITE` edges.

        All `HYPOTHESIS`, `SOURCE_DEPENDENCY`, `DATASET_DEPENDENCY`, `MODEL_DEPENDENCY`,
        `SEPARATION`, `CONTRADICTION`, `CONDITIONAL_BRIDGE`, `EMERGENCE_PROPOSAL`,
        `COUNTEREXAMPLE`, `SUPERSEDES`, and `SHARED_LINEAGE` edges are strictly excluded.
        """
        reverse_prereqs: dict[str, list[str]] = {}
        for edge in self._edges:
            if (
                edge.kind == EdgeKind.DECLARED_PREREQUISITE
                and edge.source_id not in self._hypothesis_ids
                and edge.scope_verified
                and edge.verified_passage_id is not None
            ):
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

    def shared_lineage_peers(self, node_id: str) -> list[str]:
        """Identify correlated models/papers/datasets sharing ancestry (`SEP-036`)."""
        lineage_kinds = {
            EdgeKind.SHARED_LINEAGE,
            EdgeKind.MODEL_DEPENDENCY,
            EdgeKind.DATASET_DEPENDENCY,
            EdgeKind.SOURCE_DEPENDENCY,
            EdgeKind.SUPERSEDES,
        }
        peers: set[str] = set()
        for e in self._edges:
            if e.kind in lineage_kinds:
                if e.source_id == node_id:
                    peers.add(e.target_id)
                elif e.target_id == node_id:
                    peers.add(e.source_id)
        return sorted(peers)

    def are_independent_sources(self, left_id: str, right_id: str) -> bool:
        if left_id == right_id:
            return False
        left_peers = set(self.shared_lineage_peers(left_id))
        right_peers = set(self.shared_lineage_peers(right_id))
        if right_id in left_peers or left_id in right_peers:
            return False
        return len(left_peers & right_peers) == 0

    def separation_boundaries_for(self, node_id: str) -> list[ConnectionEdge]:
        return [
            e
            for e in self._edges
            if e.kind == EdgeKind.SEPARATION and (e.source_id == node_id or e.target_id == node_id)
        ]

    def emergence_proposals(self) -> list[ConnectionEdge]:
        """Return purple/violet proposal bridges (kept strictly outside formal premise closure)."""
        return [
            e
            for e in self._edges
            if e.kind in (EdgeKind.EMERGENCE_PROPOSAL, EdgeKind.CONDITIONAL_BRIDGE)
        ]
