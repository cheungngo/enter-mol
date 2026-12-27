"""Training-Exposure & Multi-View Generalization Gap Matrix G_{m, v} = L_{m, v} - L_{m, ref} (Sections 8.2 & 8.3)."""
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
