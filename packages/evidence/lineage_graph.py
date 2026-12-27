"""MEC 2.0 Typed 15-Relation Provenance & Dependency Graph (Algorithm 8, Section 12.1)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from entermol.core.schemas.lifted import EpistemicInvariantError


class DependencyRelation(str, Enum):
    MEASURED_BY = "MEASURED_BY"
    DERIVED_FROM = "DERIVED_FROM"
    TRAINED_ON = "TRAINED_ON"
    CALIBRATED_ON = "CALIBRATED_ON"
    EVALUATED_ON = "EVALUATED_ON"
    SHARES_RECORDS = "SHARES_RECORDS"
    SHARES_ASSAY = "SHARES_ASSAY"
    SHARES_PUBLICATION = "SHARES_PUBLICATION"
    SHARES_MODEL = "SHARES_MODEL"
    SHARES_CHECKPOINT = "SHARES_CHECKPOINT"
    REPRODUCES = "REPRODUCES"
    CONTRADICTS = "CONTRADICTS"
    SUPERSEDES = "SUPERSEDES"
    REQUIRES = "REQUIRES"


@dataclass(frozen=True)
class ProvenanceDependencyEdge:
    source_id: str
    target_id: str
    relation: DependencyRelation
    dataset_family_id: str | None = None

    def __post_init__(self) -> None:
        if not self.source_id or not self.target_id:
            raise EpistemicInvariantError("ProvenanceDependencyEdge requires non-empty source_id and target_id.")

    @property
    def is_formal_premise(self) -> bool:
        # Maintain SUPERSEDES != REQUIRES
        return self.relation == DependencyRelation.REQUIRES
