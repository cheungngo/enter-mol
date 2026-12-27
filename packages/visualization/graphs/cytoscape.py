"""Cytoscape.js knowledge-graph serializer supporting all 12 EnterMol v0.2 EdgeKind relationships."""
from __future__ import annotations

from entermol.core.entities.models import EdgeKind
from entermol.registry.publications.loader import ScientificRegistry

_EDGE_COLORS: dict[EdgeKind, str] = {
    EdgeKind.DECLARED_PREREQUISITE: "#15803d",     # Green: explicitly required premise
    EdgeKind.SOURCE_DEPENDENCY: "#64748b",         # Slate: uses an existing source
    EdgeKind.DATASET_DEPENDENCY: "#2563eb",        # Blue: uses the identified dataset
    EdgeKind.MODEL_DEPENDENCY: "#1d4ed8",          # Blue: depends on another model
    EdgeKind.INDEPENDENT_REPRODUCTION: "#059669",  # Emerald: independently evaluated result
    EdgeKind.SEPARATION: "#d97706",                # Amber: scientific concepts must remain distinct
    EdgeKind.CONTRADICTION: "#dc2626",             # Red: comparable evidence conflicts
    EdgeKind.CONDITIONAL_BRIDGE: "#9333ea",        # Purple: inference requires additional assumptions
    EdgeKind.EMERGENCE_PROPOSAL: "#7c3aed",        # Violet: proposed cross-domain relationship (bar_increment = 0)
    EdgeKind.COUNTEREXAMPLE: "#ea580c",            # Orange: witness against a general assertion
    EdgeKind.SUPERSEDES: "#6b7280",                # Gray: version replacement (!= premise)
    EdgeKind.SHARED_LINEAGE: "#0891b2",            # Cyan: shared data, model, or methodological ancestry
}


def export_cytoscape_elements(
    registry: ScientificRegistry,
    edge_kinds: set[str] | None = None,
) -> dict[str, list[dict[str, object]]]:
    nodes: list[dict[str, object]] = []
    seen_nodes: set[str] = set()

    for pid, pap in sorted(registry.papers.items()):
        nodes.append({"data": {"id": pid, "label": pap.title[:44], "kind": "publication", "year": pap.year}})
        seen_nodes.add(pid)
    for mid, mod in sorted(registry.models.items()):
        nodes.append({"data": {"id": mid, "label": mod.name, "kind": "model", "version": mod.version}})
        seen_nodes.add(mid)
    for did, ds in sorted(registry.datasets.items()):
        nodes.append({"data": {"id": did, "label": ds.name[:44], "kind": "dataset", "version": ds.version}})
        seen_nodes.add(did)
    for cid, clm in sorted(registry.claims.items()):
        nodes.append({"data": {"id": cid, "label": cid, "kind": "claim", "evidence_class": clm.evidence_class.value}})
        seen_nodes.add(cid)
    for hid, hyp in sorted(registry.hypotheses.items()):
        nodes.append({"data": {"id": hid, "label": hyp.id, "kind": "hypothesis", "premise_eligible": False}})
        seen_nodes.add(hid)
    for bid, br in sorted(registry.bridges.items()):
        nodes.append({"data": {"id": bid, "label": br.id, "kind": "bridge", "bar_increment": 0}})
        seen_nodes.add(bid)

    passage_lookup: dict[str, str] = {}
    for pap in registry.papers.values():
        for pas in pap.passages:
            passage_lookup[pas.passage_id] = pas.text

    edges: list[dict[str, object]] = []
    for e in registry.connections:
        if edge_kinds is not None and e.kind.value not in edge_kinds:
            continue
        edges.append(
            {
                "data": {
                    "id": e.edge_id,
                    "source": e.source_id,
                    "target": e.target_id,
                    "kind": e.kind.value,
                    "color": _EDGE_COLORS[e.kind],
                    "rationale": e.rationale,
                    "verified_passage_id": e.verified_passage_id,
                    "source_passage_text": passage_lookup.get(e.verified_passage_id or "", ""),
                    "premise_transmissible": (
                        e.kind == EdgeKind.DECLARED_PREREQUISITE
                        and e.scope_verified
                        and e.verified_passage_id is not None
                    ),
                    "bar_increment": e.bar_increment,
                }
            }
        )
    return {"nodes": nodes, "edges": edges}
