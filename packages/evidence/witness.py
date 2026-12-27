"""Enter-Calculus-inspired Witness versus Complete Reconstruction evaluator.

Directly reflects `enter.grok.me` (`X-Enter`, `X-Enter-ST`, `EntPhil-v2`):
  - A partial witness or counterexample (`PARTIAL_WITNESS`) establishes existence or refutes an
    unconditional universal claim on its host, but refuses identification with a complete
    system reconstruction (`COMPLETE_RECONSTRUCTION`).
  - An interface contract (`INTERFACE_CONTRACT`) specifies admissible inputs/outputs without
    claiming that an empirical realization has been supplied (`Gate 0: NOT_SUPPLIED`).
"""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.artifact_identity import ArtifactIdentity, EpistemicObjectRole


@dataclass(frozen=True)
class SuppliedReportAssessment:
    artifact_id: str
    role: EpistemicObjectRole
    host_id: str | None
    establishes_counterexample: bool
    establishes_complete_characterization: bool
    permitted_conclusions: tuple[str, ...]
    refused_identifications: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "artifact_id": self.artifact_id,
            "role": self.role.value,
            "host_id": self.host_id,
            "establishes_counterexample": self.establishes_counterexample,
            "establishes_complete_characterization": self.establishes_complete_characterization,
            "permitted_conclusions": list(self.permitted_conclusions),
            "refused_identifications": list(self.refused_identifications),
        }


def evaluate_witness_vs_reconstruction(
    identity: ArtifactIdentity,
    complete_domain_covered: bool = False,
    independent_host_verified: bool = False,
) -> SuppliedReportAssessment:
    if identity.role == EpistemicObjectRole.INTERFACE_CONTRACT:
        return SuppliedReportAssessment(
            artifact_id=identity.artifact_id,
            role=identity.role,
            host_id=identity.host_id,
            establishes_counterexample=False,
            establishes_complete_characterization=False,
            permitted_conclusions=("INTERFACE_WELL_FORMED",),
            refused_identifications=(
                "EMPIRICAL_REALIZATION_SUPPLIED",
                "COMPLETE_SYSTEM_RECONSTRUCTION",
            ),
        )

    is_complete = (
        identity.role == EpistemicObjectRole.COMPLETE_RECONSTRUCTION
        and identity.host_id is not None
        and complete_domain_covered
        and independent_host_verified
    )
    permitted = ["EXISTENTIAL_OR_COUNTEREXAMPLE_WITNESS", "REGISTERED_ARTIFACT_TRACE"]
    refused = ["UNCONDITIONAL_CROSS_HOST_GENERALIZATION"]
    if is_complete:
        permitted.append("HOST_SCOPED_COMPLETE_CHARACTERIZATION")
    else:
        refused.append("COMPLETE_SYSTEM_RECONSTRUCTION")

    return SuppliedReportAssessment(
        artifact_id=identity.artifact_id,
        role=identity.role,
        host_id=identity.host_id,
        establishes_counterexample=identity.can_refute_universal_claim(),
        establishes_complete_characterization=is_complete,
        permitted_conclusions=tuple(permitted),
        refused_identifications=tuple(refused),
    )
