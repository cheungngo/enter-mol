"""Training-Exposure, Multi-View Generalization Gap Matrix, & Static-Challenge Spoofing Exposure Auditor
(`ALG-LEAK-4`, `UPG-14`, `Oai277-C`, Sections 8.2 & 8.3, `SEP-033`, `SEP-034`, `SEP-041`, `SEP-042`).
"""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError

EXTENDED_LAMBDA4_VIEWS: dict[str, str] = {
    "VIEW-009": "Parent-identity exclusion (salts, tautomers, stereoisomers grouped)",
    "VIEW-010": "Publication holdout (study-disjoint generalization)",
    "VIEW-011": "Laboratory / assay-source holdout",
    "VIEW-012": "Representation-collision holdout",
    "VIEW-013": "Combined cold holdout (novel scaffold + novel sequence + post-cutoff)",
    "VIEW-014": "Missing-context robustness holdout",
    "VIEW-015": "Unknown-training-lineage sensitivity view",
}


def audit_benchmark_spoofing_exposure(
    total_test_entities: int,
    known_exposed_overlap_count: int = 0,
    declared_lookup_capacity: int | None = None,
    has_committed_post_cutoff_secret_holdout: bool = False,
) -> dict[str, object]:
    """`ALG-LEAK-4` (`UPG-14`, `Oai277-C`): Audit public static-benchmark memorization/lookup exposure vs
    committed secret post-cutoff evaluation without asserting an unsupported universal physical memory ceiling.
    """
    if isinstance(total_test_entities, bool) or total_test_entities < 1:
        raise EpistemicInvariantError("total_test_entities must be an integer >= 1.")
    if isinstance(known_exposed_overlap_count, bool) or not (0 <= known_exposed_overlap_count <= total_test_entities):
        raise EpistemicInvariantError("known_exposed_overlap_count must lie in [0, total_test_entities].")
    if declared_lookup_capacity is not None and (isinstance(declared_lookup_capacity, bool) or declared_lookup_capacity < 0):
        raise EpistemicInvariantError("declared_lookup_capacity must be a non-negative integer when provided.")

    unexposed = total_test_entities - known_exposed_overlap_count
    direct_overlap_frac = known_exposed_overlap_count / float(total_test_entities)
    conditional_lookup_fraction: float | None = None
    if declared_lookup_capacity is not None:
        conditional_lookup_fraction = (
            1.0 if unexposed == 0 else min(1.0, declared_lookup_capacity / float(unexposed))
        )

    status = (
        "COMMITTED_BLIND_HOLDOUT_VERIFIED"
        if (has_committed_post_cutoff_secret_holdout and known_exposed_overlap_count == 0)
        else "STATIC_CHALLENGE_SPOOFABLE_OR_EXPOSED"
    )
    return {
        "algorithm_id": "ALG-LEAK-4",
        "total_test_entities": total_test_entities,
        "known_exposed_overlap_count": known_exposed_overlap_count,
        "unexposed_test_entities": unexposed,
        "direct_manifest_overlap_fraction": direct_overlap_frac,
        "conditional_declared_lookup_fraction": conditional_lookup_fraction,
        "has_committed_post_cutoff_secret_holdout": bool(has_committed_post_cutoff_secret_holdout),
        "status": status,
        "scientific_status": "VERIFIED" if status == "COMMITTED_BLIND_HOLDOUT_VERIFIED" else "CONDITIONAL",
        "source_sheet": "Oai277-C",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-033", "SEP-041", "SEP-042"],
        "bar_increment": 0,
    }
