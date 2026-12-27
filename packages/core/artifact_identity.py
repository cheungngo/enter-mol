"""Content-addressed scientific artifact identity and Enter-style Witness vs Reconstruction distinction.

Inspired by Enter Calculus Companion (`enter.grok.me`, specifically `X-Enter-ST` and `EntPhil-v2`):
  - An `INTERFACE_CONTRACT` specifies required scientific properties without claiming a realization exists.
  - A `PARTIAL_WITNESS` (e.g., one clashing pose, one stereoisomer collision, or one post-cutoff failure)
    suffices to refute a universal claim (`COUNTEREXAMPLE`), whereas establishing system-wide characterization
    requires a `COMPLETE_RECONSTRUCTION` on a prescribed `ScientificHost`.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from entermol.core.provenance.envelope import compute_sha256
from entermol.core.schemas.lifted import EpistemicInvariantError


class EpistemicObjectRole(str, Enum):
    INTERFACE_CONTRACT = "INTERFACE_CONTRACT"
    REALIZATION = "REALIZATION"
    PARTIAL_WITNESS = "PARTIAL_WITNESS"
    COMPLETE_RECONSTRUCTION = "COMPLETE_RECONSTRUCTION"


@dataclass(frozen=True)
class ArtifactIdentity:
    artifact_id: str
    artifact_kind: str
    sha256_digest: str
    schema_version: str
    role: EpistemicObjectRole
    host_id: str | None = None
    source_id: str | None = None

    def __post_init__(self) -> None:
        if len(self.sha256_digest) != 64:
            raise EpistemicInvariantError(
                f"ArtifactIdentity {self.artifact_id} requires a 64-hex SHA-256 digest."
            )

    @classmethod
    def from_payload(
        cls,
        artifact_id: str,
        artifact_kind: str,
        payload: bytes | str | dict[str, object],
        role: EpistemicObjectRole = EpistemicObjectRole.PARTIAL_WITNESS,
        schema_version: str = "2.0",
        host_id: str | None = None,
        source_id: str | None = None,
    ) -> ArtifactIdentity:
        return cls(
            artifact_id=artifact_id,
            artifact_kind=artifact_kind,
            sha256_digest=compute_sha256(payload),
            schema_version=schema_version,
            role=role,
            host_id=host_id,
            source_id=source_id,
        )

    def can_establish_global_characterization(self) -> bool:
        return self.role == EpistemicObjectRole.COMPLETE_RECONSTRUCTION and self.host_id is not None

    def can_refute_universal_claim(self) -> bool:
        return self.role in (
            EpistemicObjectRole.PARTIAL_WITNESS,
            EpistemicObjectRole.REALIZATION,
            EpistemicObjectRole.COMPLETE_RECONSTRUCTION,
        )
