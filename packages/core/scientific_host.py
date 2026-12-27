"""Prescribed ScientificHost & HostCompatibilityEngine inspired by Enter Calculus Companion.

In Enter Calculus (`enter.grok.me`), every theorem, readout closure, or conditional completion
is formulated on an explicitly prescribed host (`X-A-ST`, `X-B-ST`, `Host C` not created) with
fixed interfaces and conventions. Two identical numeric figures on distinct scientific hosts
represent distinct scientific statements and must never be compared or aggregated silently.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pydantic import BaseModel, ConfigDict, Field

from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.core.units.conversions import UnitDimensionalityError, convert_affinity, convert_energy, convert_length


class HostCompatibilityDecision(str, Enum):
    IDENTICAL_HOST = "IDENTICAL_HOST"
    COMPATIBLE_HOST = "COMPATIBLE_HOST"
    CONDITIONALLY_COMPARABLE = "CONDITIONALLY_COMPARABLE"
    INCOMPATIBLE_HOST = "INCOMPATIBLE_HOST"
    INSUFFICIENT_METADATA = "INSUFFICIENT_METADATA"


class HostIdentitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_registry_version: str = "2.0"
    representation_version: str = "1.0"


class HostObservationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str
    unit: str
    reference_convention: str = "declared_reference"
    measurement_type: str = "computational_reference"
    level_of_theory: str | None = None


class HostEvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version: str | None = None
    split_id: str | None = None
    metric_version: str | None = None


class HostProvenanceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str
    status: str = "REGISTERED"


class ScientificHost(BaseModel):
    """Prescribed context in which a molecular observation, prediction, or benchmark is meaningful."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(alias="host_id", default="")
    entity_type: str
    identity: HostIdentitySpec = Field(default_factory=HostIdentitySpec)
    observation: HostObservationSpec
    evaluation: HostEvaluationSpec = Field(default_factory=HostEvaluationSpec)
    provenance: HostProvenanceSpec

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @property
    def host_id(self) -> str:
        return self.id


@dataclass(frozen=True)
class HostCompatibilityReport:
    left_host_id: str
    right_host_id: str
    decision: HostCompatibilityDecision
    unit_conversion_required: bool
    differences: tuple[str, ...]
    missing_fields: tuple[str, ...]
    conditions: tuple[str, ...]

    @property
    def directly_comparable(self) -> bool:
        return self.decision in (
            HostCompatibilityDecision.IDENTICAL_HOST,
            HostCompatibilityDecision.COMPATIBLE_HOST,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "left_host_id": self.left_host_id,
            "right_host_id": self.right_host_id,
            "decision": self.decision.value,
            "directly_comparable": self.directly_comparable,
            "unit_conversion_required": self.unit_conversion_required,
            "differences": list(self.differences),
            "missing_fields": list(self.missing_fields),
            "conditions": list(self.conditions),
        }


def _units_convertible(u1: str, u2: str) -> bool:
    if u1 == u2:
        return True
    for fn in (convert_energy, convert_length, convert_affinity):
        try:
            fn(1.0, u1, u2)
            return True
        except UnitDimensionalityError:
            continue
    return False


class ScientificHostCompatibilityEngine:
    """Evaluates EQ-0101 scientific host compatibility prior to comparison or contradiction checks."""

    def compare(self, left: ScientificHost, right: ScientificHost) -> Result[HostCompatibilityReport]:
        missing: list[str] = []
        if not left.observation.endpoint or not right.observation.endpoint:
            missing.append("observation.endpoint")
        if not left.observation.unit or not right.observation.unit:
            missing.append("observation.unit")
        if not left.observation.reference_convention or not right.observation.reference_convention:
            missing.append("observation.reference_convention")
        if left.observation.reference_convention == "undeclared" or right.observation.reference_convention == "undeclared":
            missing.append("observation.reference_convention(undeclared)")
        if left.evaluation.dataset_version is None or right.evaluation.dataset_version is None:
            missing.append("evaluation.dataset_version")
        if left.evaluation.metric_version is None or right.evaluation.metric_version is None:
            missing.append("evaluation.metric_version")

        digest = compute_sha256({"left": left.model_dump(by_alias=True), "right": right.model_dump(by_alias=True)})
        prov = Provenance(
            engine="ScientificHostCompatibilityEngine",
            engine_version="0.2.0",
            input_sha256=digest,
            source_ids=(left.provenance.source_id, right.provenance.source_id),
        )

        if missing:
            rep = HostCompatibilityReport(
                left_host_id=left.host_id,
                right_host_id=right.host_id,
                decision=HostCompatibilityDecision.INSUFFICIENT_METADATA,
                unit_conversion_required=False,
                differences=(),
                missing_fields=tuple(missing),
                conditions=("Register complete dataset_version, metric_version, and reference_convention.",),
            )
            return Result(
                value=rep,
                provenance=prov,
                flags=(Flag("HOST_METADATA_INCOMPLETE", "WARNING", f"Missing host metadata: {missing}"),),
            )

        differences: list[str] = []
        conditions: list[str] = []
        hard_incompatible = False

        if left.entity_type != right.entity_type:
            differences.append(f"entity_type ({left.entity_type} vs {right.entity_type})")
            hard_incompatible = True

        if left.observation.endpoint != right.observation.endpoint:
            differences.append(f"endpoint ({left.observation.endpoint} vs {right.observation.endpoint})")
            hard_incompatible = True

        if left.observation.reference_convention != right.observation.reference_convention:
            differences.append(
                f"reference_convention ({left.observation.reference_convention} vs {right.observation.reference_convention})"
            )
            hard_incompatible = True

        if (
            left.observation.level_of_theory
            and right.observation.level_of_theory
            and left.observation.level_of_theory != right.observation.level_of_theory
        ):
            differences.append(
                f"level_of_theory ({left.observation.level_of_theory} vs {right.observation.level_of_theory})"
            )
            hard_incompatible = True

        unit_conv = False
        if left.observation.unit != right.observation.unit:
            if _units_convertible(left.observation.unit, right.observation.unit):
                unit_conv = True
                differences.append(f"convertible_unit ({left.observation.unit} -> {right.observation.unit})")
                conditions.append(f"Convert {right.observation.unit} to {left.observation.unit} via verified unit engine.")
            else:
                differences.append(f"incompatible_unit ({left.observation.unit} vs {right.observation.unit})")
                hard_incompatible = True

        if left.evaluation.metric_version != right.evaluation.metric_version:
            differences.append(
                f"metric_version ({left.evaluation.metric_version} vs {right.evaluation.metric_version})"
            )
            hard_incompatible = True

        if hard_incompatible:
            rep = HostCompatibilityReport(
                left_host_id=left.host_id,
                right_host_id=right.host_id,
                decision=HostCompatibilityDecision.INCOMPATIBLE_HOST,
                unit_conversion_required=unit_conv,
                differences=tuple(differences),
                missing_fields=(),
                conditions=("Comparison blocked across incompatible scientific hosts.",),
            )
            return Result(
                value=rep,
                provenance=prov,
                flags=(Flag("INCOMPATIBLE_HOST", "SEPARATION_NOTICE", "; ".join(differences)),),
            )

        # Check soft differences that make hosts COMPATIBLE or CONDITIONALLY_COMPARABLE
        if left.evaluation.dataset_version != right.evaluation.dataset_version:
            differences.append(
                f"dataset_version ({left.evaluation.dataset_version} vs {right.evaluation.dataset_version})"
            )
            conditions.append("Restrict comparison to shared entity intersection across dataset revisions.")
        if left.evaluation.split_id != right.evaluation.split_id:
            differences.append(f"split_id ({left.evaluation.split_id} vs {right.evaluation.split_id})")
            conditions.append("Re-align onto a common temporal/scaffold evaluation cohort.")
        if left.observation.measurement_type != right.observation.measurement_type:
            differences.append(
                f"measurement_type ({left.observation.measurement_type} vs {right.observation.measurement_type})"
            )
            conditions.append("Requires an admitted ConditionalBridgeContract across measurement layers.")
        if left.identity.representation_version != right.identity.representation_version:
            differences.append(
                f"representation_version ({left.identity.representation_version} vs {right.identity.representation_version})"
            )
            conditions.append("Verify observational fibre invariance across representation versions.")

        if not differences:
            decision = HostCompatibilityDecision.IDENTICAL_HOST
        elif conditions and not (len(differences) == 1 and unit_conv):
            decision = HostCompatibilityDecision.CONDITIONALLY_COMPARABLE
        else:
            decision = HostCompatibilityDecision.COMPATIBLE_HOST

        rep = HostCompatibilityReport(
            left_host_id=left.host_id,
            right_host_id=right.host_id,
            decision=decision,
            unit_conversion_required=unit_conv,
            differences=tuple(differences),
            missing_fields=(),
            conditions=tuple(conditions),
        )
        return Result(value=rep, provenance=prov)
