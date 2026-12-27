"""Algebraic typed missingness (`Lifted[T]`) ensuring bot_MISS != 0.0.

Inspired by Enter-series epistemic ledgers: missing experimental measurements,
uncomputed applicability domains, incompatible hosts, or failed poses must never be
silently coerced to 0.0 or evaluated via Python truthiness shortcuts.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Generic, TypeVar

T = TypeVar("T")
U = TypeVar("U")


class EpistemicInvariantError(RuntimeError):
    """Raised when a runtime scientific or epistemic invariant is violated (python -O safe)."""


class MissingReason(str, Enum):
    NOT_MEASURED = "NOT_MEASURED"
    NOT_INDEPENDENTLY_EVALUATED = "NOT_INDEPENDENTLY_EVALUATED"
    OUTSIDE_APPLICABILITY_DOMAIN = "OUTSIDE_APPLICABILITY_DOMAIN"
    DEGENERATE_SAMPLE = "DEGENERATE_SAMPLE"
    POSE_GENERATION_FAILED = "POSE_GENERATION_FAILED"
    UNVERIFIED_EXTERNAL_ARTIFACT = "UNVERIFIED_EXTERNAL_ARTIFACT"
    OPTIONAL_BACKEND_UNAVAILABLE = "OPTIONAL_BACKEND_UNAVAILABLE"
    HARD_FILTER_EXCLUDED = "HARD_FILTER_EXCLUDED"
    INCOMPATIBLE_SCIENTIFIC_HOST = "INCOMPATIBLE_SCIENTIFIC_HOST"
    MISSING_DENOMINATOR = "MISSING_DENOMINATOR"
    EMPTY_NEIGHBOURHOOD = "EMPTY_NEIGHBOURHOOD"
    UNKNOWN_TRAINING_CUTOFF = "UNKNOWN_TRAINING_CUTOFF"
    INSUFFICIENT_METADATA = "INSUFFICIENT_METADATA"


@dataclass(frozen=True)
class Lifted(Generic[T]):
    """Explicit sum type wrapping either a verified value or a typed `MissingReason` (`⊥_MISS`)."""

    _value: T | None
    _is_present: bool
    reason: MissingReason | None = None
    detail: str = ""

    @classmethod
    def of(cls, value: T) -> Lifted[T]:
        if value is None:
            raise EpistemicInvariantError("Lifted.of() forbids None; use Lifted.missing(...) explicitly.")
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            raise EpistemicInvariantError("Lifted.of() forbids NaN/Inf floats; return Lifted.missing(DEGENERATE_SAMPLE).")
        return cls(_value=value, _is_present=True, reason=None, detail="")

    @classmethod
    def missing(cls, reason: MissingReason, detail: str = "") -> Lifted[T]:
        if not isinstance(reason, MissingReason):
            raise EpistemicInvariantError(f"Expected MissingReason enum, got {type(reason)!r}")
        return cls(_value=None, _is_present=False, reason=reason, detail=detail)

    @property
    def is_present(self) -> bool:
        return self._is_present

    @property
    def is_missing(self) -> bool:
        return not self._is_present

    def unwrap(self) -> T:
        if not self._is_present:
            raise EpistemicInvariantError(
                f"Attempted to unwrap missing Lifted value (⊥_MISS[{self.reason}]: {self.detail})"
            )
        return self._value  # type: ignore[return-value]

    def map(self, fn: Callable[[T], U]) -> Lifted[U]:
        if not self._is_present:
            return Lifted.missing(self.reason or MissingReason.NOT_MEASURED, self.detail)
        return Lifted.of(fn(self._value))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        if self._is_present:
            return {"status": "PRESENT", "value": self._value, "zero_imputed": False}
        return {
            "status": "MISSING",
            "value": None,
            "reason": self.reason.value if self.reason else "UNKNOWN",
            "detail": self.detail,
            "zero_imputed": False,
        }

    def __bool__(self) -> bool:
        raise TypeError(
            "Direct boolean evaluation of Lifted[T] is forbidden to prevent silent 0.0 / missing conflation; "
            "check .is_present or .is_missing explicitly."
        )
