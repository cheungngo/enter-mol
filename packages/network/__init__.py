"""M24 (`enter_network`) — Interactome Proximity & Mechanism Compatibility Graph (MCG, Section 15.3, `SEP-075`)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from entermol.core.schemas.lifted import EpistemicInvariantError

MCG_EDGE_TYPES: frozenset[str] = frozenset(
    {
        "association",
        "physical_interaction",
        "statistical_dependence",
        "causal_direction",
        "intervention",
        "clinical_outcome",
    }
)


@dataclass(frozen=True)
class MechanismEdge:
    source: str
    target: str
    relation_type: str
    sign: int  # +1, -1, or 0 (unsigned/unknown)
    biological_context: str
    reliability: float = 0.80

    def __post_init__(self) -> None:
        if self.relation_type not in MCG_EDGE_TYPES or self.sign not in (-1, 0, 1):
            raise EpistemicInvariantError(f"Invalid MechanismEdge type {self.relation_type!r} or sign {self.sign}.")


def compose_mechanism_edges(e1: MechanismEdge, e2: MechanismEdge) -> dict[str, object]:
    """Algorithm MCG (Section 15.3): Compose e2 o e1 ONLY when endpoint, context, and causal semantics permit.
    Explicitly blocks transitive promotion: (A associated B) + (B associated C) =/=> (A causes C)!
    """
    if e1.target != e2.source:
        return {"composable": False, "reason": "ENDPOINT_MISMATCH"}
    if e1.biological_context != e2.biological_context:
        return {"composable": False, "reason": "BIOLOGICAL_CONTEXT_MISMATCH"}

    causal_set = {"causal_direction", "intervention"}
    if e1.relation_type in causal_set and e2.relation_type in causal_set and e1.sign != 0 and e2.sign != 0:
        composed_type = "causal_direction"
        composed_sign = e1.sign * e2.sign
    elif "association" in (e1.relation_type, e2.relation_type) or "statistical_dependence" in (e1.relation_type, e2.relation_type):
        composed_type = "non_causal_indirect_hypothesis"
        composed_sign = 0
    else:
        composed_type = "physical_pathway_candidate"
        composed_sign = e1.sign * e2.sign

    return {
        "composable": True,
        "source": e1.source,
        "target": e2.target,
        "composed_relation": composed_type,
        "establishes_causal_chain": composed_type == "causal_direction",
        "composed_sign": composed_sign,
        "weakest_bridge_reliability": round(min(e1.reliability, e2.reliability), 6),
        "applicable_rules": [] if composed_type == "causal_direction" else ["SEP-075"],
    }


def compute_network_proximity(
    adjacency: dict[str, set[str]],
    drug_targets: set[str],
    disease_genes: set[str],
) -> dict[str, object]:
    """Closest shortest-path interactome distance d_c(S, T) = (1/|S|) sum_{s in S} min_{t in T} dist(s, t)."""
    if not drug_targets or not disease_genes:
        raise EpistemicInvariantError("drug_targets and disease_genes must be non-empty.")

    def _bfs_dists(start: str) -> dict[str, int]:
        d: dict[str, int] = {start: 0}
        q: deque[str] = deque([start])
        while q:
            u = q.popleft()
            for v in adjacency.get(u, set()):
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    min_dists: list[int] = []
    for s in sorted(drug_targets):
        dm = _bfs_dists(s)
        reachable = [dm[t] for t in disease_genes if t in dm]
        if not reachable:
            return {"connected": False, "closest_distance": None, "establishes_therapeutic_efficacy": False, "applicable_rules": ["SEP-075"]}
        min_dists.append(min(reachable))

    return {
        "connected": True,
        "closest_distance": round(sum(min_dists) / float(len(min_dists)), 6),
        "establishes_therapeutic_efficacy": False,
        "applicable_rules": ["SEP-075"],
    }
