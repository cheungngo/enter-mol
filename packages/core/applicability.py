"""Applicability domain & shift regime profile D for ScientificEstimate (Section 3)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.entities.models import ApplicabilityStatus


@dataclass(frozen=True)
class ApplicabilityProfile:
    status: ApplicabilityStatus
    shift_regime: str = "UNASSESSED"  # "IN_DISTRIBUTION" | "COVARIATE_SHIFT" | "SCAFFOLD_SHIFT" | "OUT_OF_SUPPORT" | "UNASSESSED"
    nearest_support_distance: float | None = None
    calibration_exchangeable: bool = False
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "shift_regime": self.shift_regime,
            "nearest_support_distance": self.nearest_support_distance,
            "calibration_exchangeable": self.calibration_exchangeable,
            "reasons": list(self.reasons),
        }
