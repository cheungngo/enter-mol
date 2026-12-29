"""Uniform `Result[T]` scientific envelope, API v2 claim envelope, and cross-repository
`enter-evidence-envelope/v1` contract connecting `enter-mol`, `enter-genomics`, and `enter-conjectures`."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Generic, Literal, TypeVar
from pydantic import BaseModel, ConfigDict, Field, model_validator

from entermol.core.schemas.lifted import EpistemicInvariantError

T = TypeVar("T")


def compute_sha256(payload: bytes | str | dict[str, object]) -> str:
    if isinstance(payload, bytes):
        raw = payload
    elif isinstance(payload, str):
        raw = payload.encode("utf-8")
    else:
        raw = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Flag:
    code: str
    severity: str  # "INFO" | "WARNING" | "SEPARATION_NOTICE" | "CONTAMINATION_RISK"
    message: str


@dataclass(frozen=True)
class Provenance:
    engine: str
    engine_version: str = "1.0.0"
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    input_sha256: str = ""
    source_ids: tuple[str, ...] = ()
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise EpistemicInvariantError(
                f"BAR_INCREMENT lock violated in Provenance: expected 0, got {self.bar_increment}"
            )


@dataclass(frozen=True)
class Result(Generic[T]):
    value: T
    provenance: Provenance
    flags: tuple[Flag, ...] = ()
    schema: str = "ENTERMOL-RESULT/4.0"

    def to_dict(self) -> dict[str, object]:
        val: object = self.value
        if hasattr(val, "model_dump"):
            val = val.model_dump()  # type: ignore[union-attr]
        elif hasattr(val, "to_dict"):
            val = val.to_dict()  # type: ignore[union-attr]
        return {
            "schema": self.schema,
            "value": val,
            "provenance": {
                "engine": self.provenance.engine,
                "engine_version": self.provenance.engine_version,
                "timestamp_utc": self.provenance.timestamp_utc,
                "input_sha256": self.provenance.input_sha256,
                "source_ids": list(self.provenance.source_ids),
                "bar_increment": self.provenance.bar_increment,
            },
            "flags": [
                {"code": f.code, "severity": f.severity, "message": f.message}
                for f in self.flags
            ],
        }


class EnvelopeOrigin(BaseModel):
    model_config = ConfigDict(extra="forbid")

    repository: Literal["enter-mol", "enter-genomics", "enter-conjectures"] = "enter-mol"
    record_id: str
    version: int = 1


class EnvelopeRecordRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: str
    host_id: str


class EnvelopeTransferRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    permitted_use: Literal["EVIDENCE_REFERENCE"] = "EVIDENCE_REFERENCE"
    premise_import: Literal["EXPLICIT_ONLY"] = "EXPLICIT_ONLY"
    verification_transfer: Literal[False] = False


class EnvelopeVerificationStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_verified: bool
    claim_verified: bool = False


class EnterEvidenceEnvelope(BaseModel):
    """Cross-repository non-promotional evidence reference envelope (`enter-evidence-envelope/v1`)."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_id: Literal["enter-evidence-envelope/v1"] = Field(
        default="enter-evidence-envelope/v1",
        alias="schema",
    )
    origin: EnvelopeOrigin
    record: EnvelopeRecordRef
    transfer: EnvelopeTransferRules = Field(default_factory=EnvelopeTransferRules)
    status: EnvelopeVerificationStatus
    payload_sha256: str = ""
    bar_increment: Literal[0] = 0

    @model_validator(mode="after")
    def _enforce_non_automatic_transfer(self) -> EnterEvidenceEnvelope:
        if self.transfer.verification_transfer is not False or self.bar_increment != 0:
            raise EpistemicInvariantError(
                "EnterEvidenceEnvelope forbids automatic verification transfer or non-zero bar_increment."
            )
        return self


def build_api_v2_envelope(
    result: object,
    status: str = "REGISTERED",
    evidence_ids: list[str] | None = None,
    host_ids: list[str] | None = None,
    applicable_rules: list[str] | None = None,
    assumptions: list[str] | None = None,
    limitations: list[str] | None = None,
    missing_evidence: list[str] | None = None,
    provenance: dict[str, object] | None = None,
    registry_revision: str = "enter-mol-v1.0.0-lambda7",
) -> dict[str, object]:
    """Build the standardized `/api/v2/*` scientific response envelope."""
    return {
        "schema_version": "2.0",
        "status": status,
        "result": result,
        "evidence_ids": evidence_ids or [],
        "host_ids": host_ids or [],
        "applicable_rules": applicable_rules or [],
        "assumptions": assumptions or [],
        "limitations": limitations or [],
        "missing_evidence": missing_evidence or [],
        "provenance": provenance or {"engine": "EnterMol-v1.0.0-Lambda7", "bar_increment": 0},
        "registry_revision": registry_revision,
    }
