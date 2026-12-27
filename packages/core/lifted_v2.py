"""Unified `LiftedV2[T]` 12-state epistemic type hierarchy (Section 17, ENTER-MOL-Λ4).

Distinguishes:
  Observed, Estimated, Derived, Interval, Censored, Distribution,
  Missing, NotApplicable, Incompatible, Restricted, Contradicted, Abstained.

Propagation laws:
  - Missing + x = Missing (unless an explicit imputation procedure is invoked separately)
  - Estimated + Observed = Derived (and Derived + Observed/Estimated = Derived)
  - Incompatible -x-> Comparable (propagates Incompatible)
  - Contradicted -x-> Resolved (propagates Contradicted without an explicit resolution record)
  - Abstained / Restricted / NotApplicable propagate cleanly without numeric coercion
  - NaN, absent records, censored values, unavailable hardware, and licensing restrictions stay distinct.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable, Generic, TypeVar

from entermol.core.schemas.lifted import EpistemicInvariantError

T = TypeVar("T")
U = TypeVar("U")
V = TypeVar("V")


class EvidenceState(str, Enum):
    OBSERVED = "observed"
    ESTIMATED = "estimated"
    DERIVED = "derived"
    INTERVAL = "interval"
    CENSORED = "censored"
    DISTRIBUTION = "distribution"
    MISSING = "missing"
    NOT_APPLICABLE = "not_applicable"
    INCOMPATIBLE = "incompatible"
    RESTRICTED = "restricted"
    CONTRADICTED = "contradicted"
    ABSTAINED = "abstained"


UNAVAILABLE_STATES: frozenset[EvidenceState] = frozenset(
    {
        EvidenceState.MISSING,
        EvidenceState.NOT_APPLICABLE,
        EvidenceState.INCOMPATIBLE,
        EvidenceState.RESTRICTED,
        EvidenceState.CONTRADICTED,
        EvidenceState.ABSTAINED,
    }
)


def _check_finite_number(val: object, label: str) -> None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if math.isnan(float(val)) or math.isinf(float(val)):
            raise EpistemicInvariantError(
                f"{label} forbids NaN/Inf numeric values; use EvidenceState.MISSING with an explicit reason."
            )


@dataclass(frozen=True)
class LiftedV2(Generic[T]):
    state: EvidenceState
    value: T | None
    provenance_id: str
    reason: str | None = None
    lower: float | None = None
    upper: float | None = None
    distribution_summary: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.state, EvidenceState):
            raise EpistemicInvariantError(f"Expected EvidenceState, received {type(self.state)!r}")
        if not self.provenance_id or not self.provenance_id.strip():
            raise EpistemicInvariantError("LiftedV2 requires a non-empty provenance_id.")

        if self.state in UNAVAILABLE_STATES:
            if self.value is not None:
                raise EpistemicInvariantError(
                    f"Unavailable evidence ({self.state.value}) cannot carry a numerical/concrete value."
                )
            if not self.reason or not self.reason.strip():
                raise EpistemicInvariantError(
                    f"Unavailable evidence ({self.state.value}) requires an explicit non-empty reason."
                )
        elif self.state in (EvidenceState.OBSERVED, EvidenceState.ESTIMATED, EvidenceState.DERIVED):
            if self.value is None:
                raise EpistemicInvariantError(f"State {self.state.value} requires a non-None value.")
            _check_finite_number(self.value, f"LiftedV2[{self.state.value}]")
        elif self.state == EvidenceState.INTERVAL:
            if self.lower is None or self.upper is None:
                raise EpistemicInvariantError("INTERVAL state requires both finite lower and upper bounds.")
            _check_finite_number(self.lower, "INTERVAL.lower")
            _check_finite_number(self.upper, "INTERVAL.upper")
            if self.lower > self.upper:
                raise EpistemicInvariantError(f"INTERVAL lower ({self.lower}) > upper ({self.upper}).")
        elif self.state == EvidenceState.CENSORED:
            if self.lower is None and self.upper is None:
                raise EpistemicInvariantError("CENSORED state requires at least one bound (lower or upper).")
            if self.lower is not None:
                _check_finite_number(self.lower, "CENSORED.lower")
            if self.upper is not None:
                _check_finite_number(self.upper, "CENSORED.upper")
            if self.lower is not None and self.upper is not None and self.lower > self.upper:
                raise EpistemicInvariantError(f"CENSORED lower ({self.lower}) > upper ({self.upper}).")
        elif self.state == EvidenceState.DISTRIBUTION:
            if not self.distribution_summary:
                raise EpistemicInvariantError("DISTRIBUTION state requires a non-empty distribution_summary.")

    @classmethod
    def observed(cls, value: T, provenance_id: str) -> LiftedV2[T]:
        return cls(state=EvidenceState.OBSERVED, value=value, provenance_id=provenance_id)

    @classmethod
    def estimated(cls, value: T, provenance_id: str) -> LiftedV2[T]:
        return cls(state=EvidenceState.ESTIMATED, value=value, provenance_id=provenance_id)

    @classmethod
    def derived(cls, value: T, provenance_id: str) -> LiftedV2[T]:
        return cls(state=EvidenceState.DERIVED, value=value, provenance_id=provenance_id)

    @classmethod
    def interval(cls, lower: float, upper: float, provenance_id: str) -> LiftedV2[None]:
        return LiftedV2(
            state=EvidenceState.INTERVAL,
            value=None,
            lower=float(lower),
            upper=float(upper),
            provenance_id=provenance_id,
        )

    @classmethod
    def censored(cls, lower: float | None, upper: float | None, provenance_id: str, reason: str = "assay_censoring") -> LiftedV2[None]:
        return LiftedV2(
            state=EvidenceState.CENSORED,
            value=None,
            lower=lower,
            upper=upper,
            provenance_id=provenance_id,
            reason=reason,
        )

    @classmethod
    def distribution(cls, summary: dict[str, float], provenance_id: str) -> LiftedV2[None]:
        return LiftedV2(
            state=EvidenceState.DISTRIBUTION,
            value=None,
            distribution_summary=dict(summary),
            provenance_id=provenance_id,
        )

    @classmethod
    def missing(cls, reason: str, provenance_id: str = "PROV-MISSING") -> LiftedV2[T]:
        return cls(state=EvidenceState.MISSING, value=None, provenance_id=provenance_id, reason=reason)

    @classmethod
    def not_applicable(cls, reason: str, provenance_id: str = "PROV-NA") -> LiftedV2[T]:
        return cls(state=EvidenceState.NOT_APPLICABLE, value=None, provenance_id=provenance_id, reason=reason)

    @classmethod
    def incompatible(cls, reason: str, provenance_id: str = "PROV-INCOMPATIBLE") -> LiftedV2[T]:
        return cls(state=EvidenceState.INCOMPATIBLE, value=None, provenance_id=provenance_id, reason=reason)

    @classmethod
    def restricted(cls, reason: str, provenance_id: str = "PROV-RESTRICTED") -> LiftedV2[T]:
        return cls(state=EvidenceState.RESTRICTED, value=None, provenance_id=provenance_id, reason=reason)

    @classmethod
    def contradicted(cls, reason: str, provenance_id: str = "PROV-CONTRADICTED") -> LiftedV2[T]:
        return cls(state=EvidenceState.CONTRADICTED, value=None, provenance_id=provenance_id, reason=reason)

    @classmethod
    def abstained(cls, reason: str, provenance_id: str = "PROV-ABSTAINED") -> LiftedV2[T]:
        return cls(state=EvidenceState.ABSTAINED, value=None, provenance_id=provenance_id, reason=reason)

    @property
    def is_available(self) -> bool:
        return self.state not in UNAVAILABLE_STATES

    def require_observed(self) -> T:
        if self.state is not EvidenceState.OBSERVED or self.value is None:
            raise EpistemicInvariantError(
                f"Observed value required; received state={self.state.value!r} (reason={self.reason!r})"
            )
        return self.value

    def require_point_value(self) -> T:
        if self.state not in (EvidenceState.OBSERVED, EvidenceState.ESTIMATED, EvidenceState.DERIVED) or self.value is None:
            raise EpistemicInvariantError(
                f"Point value required; received state={self.state.value!r} (reason={self.reason!r})"
            )
        return self.value

    def __bool__(self) -> bool:
        raise TypeError(
            "Boolean truthiness on LiftedV2 is forbidden; inspect .state or .is_available explicitly."
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "state": self.state.value,
            "value": self.value,
            "lower": self.lower,
            "upper": self.upper,
            "distribution_summary": self.distribution_summary,
            "provenance_id": self.provenance_id,
            "reason": self.reason,
            "zero_imputed": False,
        }


# Algebraic precedence for unavailable states (Contradicted & Incompatible never silently disappear)
_UNAVAILABLE_PRECEDENCE: tuple[EvidenceState, ...] = (
    EvidenceState.CONTRADICTED,
    EvidenceState.INCOMPATIBLE,
    EvidenceState.RESTRICTED,
    EvidenceState.ABSTAINED,
    EvidenceState.MISSING,
    EvidenceState.NOT_APPLICABLE,
)


def combine_lifted_v2(
    left: LiftedV2[T],
    right: LiftedV2[U],
    fn: Callable[[T, U], V],
    provenance_id: str | None = None,
) -> LiftedV2[V]:
    """Propagate EvidenceState algebraically without silent coercion or automatic contradiction resolution."""
    if not isinstance(left, LiftedV2) or not isinstance(right, LiftedV2):
        raise EpistemicInvariantError("combine_lifted_v2 requires two LiftedV2 operands.")

    merged_prov = provenance_id or f"{left.provenance_id}+{right.provenance_id}"

    for st in _UNAVAILABLE_PRECEDENCE:
        if left.state == st:
            return LiftedV2(state=st, value=None, provenance_id=merged_prov, reason=left.reason)
        if right.state == st:
            return LiftedV2(state=st, value=None, provenance_id=merged_prov, reason=right.reason)

    if left.state in (EvidenceState.CENSORED, EvidenceState.INTERVAL, EvidenceState.DISTRIBUTION) or right.state in (
        EvidenceState.CENSORED,
        EvidenceState.INTERVAL,
        EvidenceState.DISTRIBUTION,
    ):
        return LiftedV2(
            state=EvidenceState.INCOMPATIBLE,
            value=None,
            provenance_id=merged_prov,
            reason="Interval/censored/distributional operands require interval or likelihood arithmetic rather than point combination.",
        )

    out_val = fn(left.require_point_value(), right.require_point_value())
    # Observed + Observed -> Derived (or Observed only on identity); Estimated + Observed -> Derived
    out_state = EvidenceState.DERIVED
    return LiftedV2(state=out_state, value=out_val, provenance_id=merged_prov)


def resolve_contradicted_lifted(
    item: LiftedV2[T],
    resolved_value: T,
    resolution_record_id: str,
    target_state: EvidenceState = EvidenceState.DERIVED,
) -> LiftedV2[T]:
    """Explicitly resolve a CONTRADICTED record only when a non-empty resolution_record_id is supplied."""
    if item.state != EvidenceState.CONTRADICTED:
        raise EpistemicInvariantError("resolve_contradicted_lifted applies only to CONTRADICTED items.")
    if not resolution_record_id or not resolution_record_id.strip():
        raise EpistemicInvariantError("Contradicted evidence cannot be resolved without an explicit resolution_record_id.")
    if target_state in UNAVAILABLE_STATES:
        raise EpistemicInvariantError("Resolved state must be an available state.")
    return LiftedV2(
        state=target_state,
        value=resolved_value,
        provenance_id=f"{item.provenance_id}|resolved:{resolution_record_id}",
    )
