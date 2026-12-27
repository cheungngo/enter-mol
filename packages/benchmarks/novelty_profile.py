"""Eight-Axis Exposure & Novelty Profile Vector N(x) (Algorithm 4, Section 8.1, SEP-041 & SEP-042)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ExposureState = Literal[
    "KNOWN",
    "POTENTIAL_OVERLAP",
    "NO_OBSERVED_OVERLAP",
    "UNKNOWN",
    "NOT_APPLICABLE",
]

ALLOWED_EXPOSURE_STATES = frozenset(
    {"KNOWN", "POTENTIAL_OVERLAP", "NO_OBSERVED_OVERLAP", "UNKNOWN", "NOT_APPLICABLE"}
)


@dataclass(frozen=True)
class NoveltyProfile:
    identity: ExposureState = "UNKNOWN"
    scaffold: ExposureState = "UNKNOWN"
    sequence: ExposureState = "UNKNOWN"
    pocket: ExposureState = "UNKNOWN"
    structure: ExposureState = "UNKNOWN"
    temporal: ExposureState = "UNKNOWN"
    publication: ExposureState = "UNKNOWN"
    lineage: ExposureState = "UNKNOWN"

    def guaranteed_zero_exposure(self) -> bool:
        # SEP-042: No observed overlap != guaranteed absence of exposure!
        return False

    def implies_model_memorization(self) -> bool:
        # SEP-041: High similarity / known overlap != demonstrated parameter memorization!
        return False

    def summary_tier(self) -> str:
        axes = (
            self.identity,
            self.scaffold,
            self.sequence,
            self.pocket,
            self.structure,
            self.temporal,
            self.publication,
            self.lineage,
        )
        if any(a == "KNOWN" for a in axes):
            return "DIRECT_EXPOSURE_DETECTED"
        if any(a == "POTENTIAL_OVERLAP" for a in axes):
            return "POTENTIAL_PROXIMITY_OVERLAP"
        if any(a == "UNKNOWN" for a in axes):
            return "EXPOSURE_PARTIALLY_UNKNOWN"
        return "NO_OBSERVED_OVERLAP_IN_REGISTERED_MANIFESTS"

    def to_dict(self) -> dict[str, object]:
        return {
            "identity": self.identity,
            "scaffold": self.scaffold,
            "sequence": self.sequence,
            "pocket": self.pocket,
            "structure": self.structure,
            "temporal": self.temporal,
            "publication": self.publication,
            "lineage": self.lineage,
            "summary_tier": self.summary_tier(),
            "guaranteed_zero_exposure": False,
            "demonstrates_memorization": False,
            "applicable_rules": ["SEP-041", "SEP-042"],
        }
