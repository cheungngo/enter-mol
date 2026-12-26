"""Cytoscape.js knowledge-graph serializer preserving enter.grok.me edge colors (green prereq vs purple emergence)."""
from __future__ import annotations

from entermol.core.entities.models import EdgeKind
from entermol.registry.publications.loader import ScientificRegistry

_EDGE_COLORS = {
    EdgeKind.DECLARED_PREREQUISITE: "#15803d",  # Green: audited prerequisite
    EdgeKind.SOURCE_DEPENDENCY: "#64748b",      # Slate: lineage only
    EdgeKind.SEPARATION: "#d97706",             # Amber: non-equivalence boundary
    EdgeKind.CONTRADICTION: "#dc2626",          # Red: empirical conflict
    EdgeKind.EMERGENCE_PROPOSAL: "#7e22ce",     # Purple: proposed bridge (bar_increment = 0)
}


def export_cytoscape_elements(registry: ScientificRegistry) -> dict[str, list[dict[str, object]]]:
    nodes: list[dict[str, object]] = []
    for pid, pap in sorted(registry.papers.items()):
        nodes.append({"data": {"id": pid, "label": pap.title[:44], "kind": "publication", "year": pap.year}})
    for mid, mod in sorted(registry.models.items()):
        nodes.append({"data": {"id": mid, "label": mod.name, "kind": "model", "version": mod.version}})
    for hid, hyp in sorted(registry.hypotheses.items()):
        nodes.append({"data": {"id": hid, "label": hyp.id, "kind": "hypothesis", "premise_eligible": False}})

    edges: list[dict[str, object]] = []
    for e in registry.connections:
        edges.append(
            {
                "data": {
                    "id": e.edge_id,
                    "source": e.source_id,
                    "target": e.target_id,
                    "kind": e.kind.value,
                    "color": _EDGE_COLORS[e.kind],
                    "rationale": e.rationale,
                    "premise_transmissible": e.kind == EdgeKind.DECLARED_PREREQUISITE,
                }
            }
        )
    return {"nodes": nodes, "edges": edges}
