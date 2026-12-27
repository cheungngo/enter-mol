"""Core ENTER-MOL-Λ4 Scientific Estimate 7-tuple R = (y_hat, U, D, I, P, B, C) (Section 3)."""
from __future__ import annotations

from dataclasses import dataclass, field

from entermol.core.applicability import ApplicabilityProfile
from entermol.core.execution_level import ExecutionLevel, ReproducibilityLevel
from entermol.core.lifted_v2 import LiftedV2
from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class UncertaintyBundle:
    method: str
    nominal_coverage: float | None = None
    empirical_coverage: float | None = None
    lower_interval: float | None = None
    upper_interval: float | None = None
    standard_error: float | None = None
    calibration_status: str = "UNCALIBRATED"
    formal_guarantee: str = "NOT_ESTABLISHED"

    def to_dict(self) -> dict[str, object]:
        deficit = None
        if self.nominal_coverage is not None and self.empirical_coverage is not None:
            deficit = round(max(0.0, self.nominal_coverage - self.empirical_coverage), 6)
        return {
            "method": self.method,
            "nominal_coverage": self.nominal_coverage,
            "empirical_coverage": self.empirical_coverage,
            "coverage_deficit": deficit,
            "lower_interval": self.lower_interval,
            "upper_interval": self.upper_interval,
            "standard_error": self.standard_error,
            "calibration_status": self.calibration_status,
            "formal_guarantee": self.formal_guarantee,
        }


@dataclass(frozen=True)
class IdentifiabilityDiagnostics:
    representation_level: str
    exact_collision_detected: bool
    empirical_rmse_lower_bound: float | None = None
    minimax_absolute_bound: float | None = None
    local_modulus_q95: float | None = None
    certificate_scope: str = "OBSERVED_SAMPLE_EXACT_REPRESENTATION"
    population_guarantee: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "representation_level": self.representation_level,
            "exact_collision_detected": self.exact_collision_detected,
            "empirical_rmse_lower_bound": self.empirical_rmse_lower_bound,
            "minimax_absolute_bound": self.minimax_absolute_bound,
            "local_modulus_q95": self.local_modulus_q95,
            "certificate_scope": self.certificate_scope,
            "population_guarantee": self.population_guarantee,
        }


@dataclass(frozen=True)
class ScientificEstimate:
    """Structured Λ4 Scientific Estimate R = (y_hat, U, D, I, P, B, C)."""

    estimate_id: str
    endpoint: str
    unit: str
    host_id: str
    estimate: LiftedV2[float]
    uncertainty: UncertaintyBundle
    applicability: ApplicabilityProfile
    identifiability: IdentifiabilityDiagnostics
    provenance_dependencies: dict[str, object]
    bridge_requirements: tuple[str, ...] = ()
    context_restrictions: tuple[str, ...] = ("RESEARCH_ONLY_NON_CLINICAL",)
    execution_level: ExecutionLevel = ExecutionLevel.H2_OUTPUTS_RECOMPUTED
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.R4_STATISTICAL_RESULT_REPRODUCED
    applicable_separations: tuple[str, ...] = field(default_factory=tuple)
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise EpistemicInvariantError("ScientificEstimate must preserve bar_increment == 0.")
        if not self.host_id:
            raise EpistemicInvariantError("ScientificEstimate requires a non-empty host_id.")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema": "entermol-scientific-estimate/v2",
            "estimate_id": self.estimate_id,
            "endpoint": self.endpoint,
            "unit": self.unit,
            "host_id": self.host_id,
            "estimate": self.estimate.to_dict(),
            "uncertainty": self.uncertainty.to_dict(),
            "applicability": self.applicability.to_dict(),
            "identifiability": self.identifiability.to_dict(),
            "provenance_dependencies": self.provenance_dependencies,
            "bridge_requirements": list(self.bridge_requirements),
            "context_restrictions": list(self.context_restrictions),
            "execution_level": self.execution_level.value,
            "reproducibility_level": self.reproducibility_level.value,
            "applicable_separations": list(self.applicable_separations),
            "bar_increment": self.bar_increment,
        }
