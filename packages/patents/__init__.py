"""M33 (`enter_research_ip`) — Public patent compound-overlap provenance with mandatory non-FTO lock (`SEP-078`)."""
from __future__ import annotations

from entermol.calculus.quotient_lattice import compute_policy_key


def audit_public_patent_compound_overlap(
    query_smiles_list: list[str],
    patent_disclosed_smiles: dict[str, list[str]],
    policy: str = "connectivity",
) -> dict[str, object]:
    patent_index: dict[str, list[str]] = {}
    for pat_id, smis in patent_disclosed_smiles.items():
        for s in smis:
            patent_index.setdefault(compute_policy_key(s, policy), []).append(pat_id)

    matches: list[dict[str, object]] = []
    for qs in query_smiles_list:
        qk = compute_policy_key(qs, policy)
        if qk in patent_index:
            matches.append({"query_smiles": qs, "policy_key": qk, "matched_patent_families": sorted(set(patent_index[qk]))})

    return {
        "policy": policy,
        "n_queried": len(query_smiles_list),
        "n_overlapping": len(matches),
        "matches": matches,
        "constitutes_legal_freedom_to_operate": False,
        "legal_disclaimer": "Public patent structure matching records prior-art provenance only and is NEVER a legal freedom-to-operate or patentability determination.",
        "applicable_rules": ["SEP-078"],
    }
