"""Typed Measurement & Censoring Transformation Engine (Algorithm 5, Sections 9.1 & 9.3).

Critical invariant:
  - A measured inequality (e.g. IC50 > 10 uM or Kd <= 5 nM) is NEVER silently coerced into an exact point.
  - A strictly decreasing mathematical transformation (e.g., Kd [uM/nM/M] -> pKd = -log10(Kd_M))
    reverses inequality directions (`RIGHT_CENSORED` '>' becomes `LEFT_CENSORED` '<'), swaps
    `(lower, upper)` and `(lower_inclusive, upper_inclusive)`, and preserves provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
from typing import Callable

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.core.units.conversions import convert_affinity, convert_energy, convert_length


class ObservationKind(str, Enum):
    EXACT = "exact"
    LEFT_CENSORED = "left_censored"    # Y <= upper (or Y < upper)
    RIGHT_CENSORED = "right_censored"  # Y >= lower (or Y > lower)
    INTERVAL = "interval"              # lower <= Y <= upper
    MISSING = "missing"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True)
class Observation:
    kind: ObservationKind
    lower: float | None
    upper: float | None
    unit: str
    endpoint: str
    source_id: str
    context_id: str
    lower_inclusive: bool = True
    upper_inclusive: bool = True
    note: str = ""

    def __post_init__(self) -> None:
        if not self.unit or not self.endpoint or not self.source_id or not self.context_id:
            raise EpistemicInvariantError("Observation requires non-empty unit, endpoint, source_id, and context_id.")
        if self.kind == ObservationKind.EXACT:
            if self.lower is None or self.upper is None or not math.isfinite(self.lower) or not math.isfinite(self.upper):
                raise EpistemicInvariantError("EXACT Observation requires finite equal lower and upper bounds.")
            if not math.isclose(self.lower, self.upper, rel_tol=1e-12, abs_tol=1e-12):
                raise EpistemicInvariantError(f"EXACT Observation bounds differ: {self.lower} vs {self.upper}.")
        elif self.kind == ObservationKind.LEFT_CENSORED:
            if self.upper is None or not math.isfinite(self.upper) or self.lower is not None:
                raise EpistemicInvariantError("LEFT_CENSORED requires finite upper bound and lower=None.")
        elif self.kind == ObservationKind.RIGHT_CENSORED:
            if self.lower is None or not math.isfinite(self.lower) or self.upper is not None:
                raise EpistemicInvariantError("RIGHT_CENSORED requires finite lower bound and upper=None.")
        elif self.kind == ObservationKind.INTERVAL:
            if self.lower is None or self.upper is None or not (math.isfinite(self.lower) and math.isfinite(self.upper)):
                raise EpistemicInvariantError("INTERVAL Observation requires finite lower and upper bounds.")
            if self.lower > self.upper:
                raise EpistemicInvariantError(f"INTERVAL lower ({self.lower}) > upper ({self.upper}).")
        elif self.kind in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE):
            if self.lower is not None or self.upper is not None:
                raise EpistemicInvariantError(f"{self.kind.value} Observation cannot carry numerical bounds.")

    @classmethod
    def exact(
        cls,
        value: float,
        unit: str,
        endpoint: str,
        source_id: str,
        context_id: str,
    ) -> Observation:
        v = float(value)
        return cls(ObservationKind.EXACT, v, v, unit, endpoint, source_id, context_id, True, True)

    @classmethod
    def greater_than(
        cls,
        threshold: float,
        unit: str,
        endpoint: str,
        source_id: str,
        context_id: str,
        inclusive: bool = False,
    ) -> Observation:
        return cls(
            ObservationKind.RIGHT_CENSORED,
            float(threshold),
            None,
            unit,
            endpoint,
            source_id,
            context_id,
            lower_inclusive=inclusive,
            upper_inclusive=False,
        )

    @classmethod
    def less_than(
        cls,
        threshold: float,
        unit: str,
        endpoint: str,
        source_id: str,
        context_id: str,
        inclusive: bool = False,
    ) -> Observation:
        return cls(
            ObservationKind.LEFT_CENSORED,
            None,
            float(threshold),
            unit,
            endpoint,
            source_id,
            context_id,
            lower_inclusive=False,
            upper_inclusive=inclusive,
        )

    def exact_value(self) -> float:
        if self.kind != ObservationKind.EXACT or self.lower is None:
            raise EpistemicInvariantError(
                f"Cannot coerce {self.kind.value} observation on {self.endpoint} into an exact point measurement."
            )
        return self.lower

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "lower": self.lower,
            "upper": self.upper,
            "lower_inclusive": self.lower_inclusive,
            "upper_inclusive": self.upper_inclusive,
            "unit": self.unit,
            "endpoint": self.endpoint,
            "source_id": self.source_id,
            "context_id": self.context_id,
            "note": self.note,
        }


def transform_observation(
    obs: Observation,
    fn: Callable[[float], float],
    monotonicity: str,  # "increasing" | "decreasing"
    target_unit: str,
    target_endpoint: str | None = None,
) -> Observation:
    """Apply a strictly monotonic transformation to an Observation, reversing inequalities when decreasing."""
    if monotonicity not in ("increasing", "decreasing"):
        raise EpistemicInvariantError(f"monotonicity must be 'increasing' or 'decreasing', got {monotonicity!r}")

    new_ep = target_endpoint or obs.endpoint
    if obs.kind in (ObservationKind.MISSING, ObservationKind.INCOMPATIBLE):
        return Observation(
            kind=obs.kind,
            lower=None,
            upper=None,
            unit=target_unit,
            endpoint=new_ep,
            source_id=obs.source_id,
            context_id=obs.context_id,
            note=obs.note,
        )

    if obs.kind == ObservationKind.EXACT:
        v = fn(float(obs.lower))  # type: ignore[arg-type]
        return Observation.exact(v, target_unit, new_ep, obs.source_id, obs.context_id)

    if monotonicity == "increasing":
        new_lo = fn(obs.lower) if obs.lower is not None else None
        new_hi = fn(obs.upper) if obs.upper is not None else None
        return Observation(
            kind=obs.kind,
            lower=new_lo,
            upper=new_hi,
            unit=target_unit,
            endpoint=new_ep,
            source_id=obs.source_id,
            context_id=obs.context_id,
            lower_inclusive=obs.lower_inclusive,
            upper_inclusive=obs.upper_inclusive,
            note=obs.note,
        )

    # Strictly decreasing transformation reverses inequalities and swaps bounds!
    if obs.kind == ObservationKind.RIGHT_CENSORED:
        # Y > L  ==>  f(Y) < f(L)
        mapped_hi = fn(float(obs.lower))  # type: ignore[arg-type]
        return Observation(
            kind=ObservationKind.LEFT_CENSORED,
            lower=None,
            upper=mapped_hi,
            unit=target_unit,
            endpoint=new_ep,
            source_id=obs.source_id,
            context_id=obs.context_id,
            lower_inclusive=False,
            upper_inclusive=obs.lower_inclusive,
            note=obs.note,
        )
    if obs.kind == ObservationKind.LEFT_CENSORED:
        # Y < U  ==>  f(Y) > f(U)
        mapped_lo = fn(float(obs.upper))  # type: ignore[arg-type]
        return Observation(
            kind=ObservationKind.RIGHT_CENSORED,
            lower=mapped_lo,
            upper=None,
            unit=target_unit,
            endpoint=new_ep,
            source_id=obs.source_id,
            context_id=obs.context_id,
            lower_inclusive=obs.upper_inclusive,
            upper_inclusive=False,
            note=obs.note,
        )
    # INTERVAL: L <= Y <= U  ==>  f(U) <= f(Y) <= f(L)
    mapped_lo = fn(float(obs.upper))  # type: ignore[arg-type]
    mapped_hi = fn(float(obs.lower))  # type: ignore[arg-type]
    return Observation(
        kind=ObservationKind.INTERVAL,
        lower=mapped_lo,
        upper=mapped_hi,
        unit=target_unit,
        endpoint=new_ep,
        source_id=obs.source_id,
        context_id=obs.context_id,
        lower_inclusive=obs.upper_inclusive,
        upper_inclusive=obs.lower_inclusive,
        note=obs.note,
    )


_POTENCY_INVERSE_LOG_UNITS = frozenset({"pKd", "pIC50", "pChEMBL"})
_MOLAR_CONC_UNITS = frozenset({"M", "mM", "uM", "nM", "pM", "log10_uM", "kcal/mol"})


def convert_observation_units(
    obs: Observation,
    to_unit: str,
    target_endpoint: str | None = None,
    temperature_k: float = 298.15,
) -> Observation:
    """Convert physical/biochemical units on an Observation while preserving or reversing censoring inequalities."""
    if obs.unit == to_unit:
        return obs if target_endpoint is None else Observation(
            kind=obs.kind,
            lower=obs.lower,
            upper=obs.upper,
            unit=obs.unit,
            endpoint=target_endpoint,
            source_id=obs.source_id,
            context_id=obs.context_id,
            lower_inclusive=obs.lower_inclusive,
            upper_inclusive=obs.upper_inclusive,
            note=obs.note,
        )

    # Energy and length conversions are strictly increasing positive linear scalings
    for conv_fn in (convert_energy, convert_length):
        try:
            conv_fn(1.0, obs.unit, to_unit)
            return transform_observation(
                obs,
                fn=lambda x: conv_fn(x, obs.unit, to_unit),
                monotonicity="increasing",
                target_unit=to_unit,
                target_endpoint=target_endpoint,
            )
        except Exception:
            continue

    # Affinity conversions: concentration/dG <-> pKd/pIC50/pChEMBL are strictly DECREASING!
    from_is_inv = obs.unit in _POTENCY_INVERSE_LOG_UNITS
    to_is_inv = to_unit in _POTENCY_INVERSE_LOG_UNITS
    if (obs.unit in _POTENCY_INVERSE_LOG_UNITS | _MOLAR_CONC_UNITS) and (
        to_unit in _POTENCY_INVERSE_LOG_UNITS | _MOLAR_CONC_UNITS
    ):
        mono = "decreasing" if (from_is_inv != to_is_inv) else "increasing"
        return transform_observation(
            obs,
            fn=lambda x: convert_affinity(x, obs.unit, to_unit, temperature_k=temperature_k),
            monotonicity=mono,
            target_unit=to_unit,
            target_endpoint=target_endpoint,
        )

    raise EpistemicInvariantError(f"Unsupported unit conversion on Observation: {obs.unit!r} -> {to_unit!r}")
