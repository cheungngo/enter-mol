"""Uniform `Result[T]` scientific envelope with SHA-256 provenance witnesses."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Generic, TypeVar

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
    engine_version: str = "0.1.0"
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
    schema: str = "ENTERMOL-RESULT/1.0"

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
