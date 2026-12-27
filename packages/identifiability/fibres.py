"""O(n) Hash-Grouped Exact Observational Fibre Auditor 2.0 (EQ-0102..EQ-0105).

Fundamental Enter-style identifiability criterion:
  Before criticizing a predictive model, determine whether its input representation Phi(x)
  contains sufficient information for the requested conclusion y = f(x).
  A property factors through Phi iff Phi(x_1) = Phi(x_2) => f(x_1) = f(x_2).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.lower_bounds import (
    compute_interval_certified_separation,
    compute_minimax_ambiguity_lower_bound,
)


@dataclass(frozen=True)
class FibreRecord:
    id: str
    observation: str
    target: float | None
    unit: str = "dimensionless"
    target_definition: str = "declared_target"
    host_id: str = "HOST-DEFAULT"
    uncertainty_half_width: float | None = None
    lower_bound: float | None = None
    upper_bound: float | None = None
    source_passage_id: str | None = None

    def interval(self) -> tuple[float, float] | None:
        if self.target is None or not math.isfinite(self.target):
            return None
        if self.lower_bound is not None and self.upper_bound is not None:
            return (self.lower_bound, self.upper_bound)
        if self.uncertainty_half_width is not None:
            hw = abs(self.uncertainty_half_width)
            return (self.target - hw, self.target + hw)
        return (self.target, self.target)


@dataclass(frozen=True)
class FibreWitness:
    observation: str
    lower_id: str
    upper_id: str
    diameter: float
    minimax_lower_bound: float
    certified_diameter: float = 0.0
    certified_minimax_lower_bound: float = 0.0
    member_count: int = 2
    host_id: str = "HOST-DEFAULT"
    unit: str = "dimensionless"

    def to_dict(self) -> dict[str, object]:
        return {
            "observation": self.observation,
            "lower_id": self.lower_id,
            "upper_id": self.upper_id,
            "diameter": round(self.diameter, 6),
            "minimax_lower_bound": round(self.minimax_lower_bound, 6),
            "certified_diameter": round(self.certified_diameter, 6),
            "certified_minimax_lower_bound": round(self.certified_minimax_lower_bound, 6),
            "member_count": self.member_count,
            "host_id": self.host_id,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class ExactFibreAuditSummary:
    total_input_records: int
    evaluated_records: int
    excluded_missing_records: int
    distinct_fibres: int
    witnesses: tuple[FibreWitness, ...]
    max_diameter: float
    max_minimax_lower_bound: float
    max_certified_diameter: float
    host_id: str
    unit: str

    def to_dict(self) -> dict[str, object]:
        return {
            "total_input_records": self.total_input_records,
            "evaluated_records": self.evaluated_records,
            "excluded_missing_records": self.excluded_missing_records,
            "distinct_fibres": self.distinct_fibres,
            "collision_count": len(self.witnesses),
            "max_diameter": round(self.max_diameter, 6),
            "max_minimax_lower_bound": round(self.max_minimax_lower_bound, 6),
            "max_certified_diameter": round(self.max_certified_diameter, 6),
            "host_id": self.host_id,
            "unit": self.unit,
            "witnesses": [w.to_dict() for w in self.witnesses],
        }


def audit_exact_fibres(records: list[FibreRecord]) -> list[FibreWitness]:
    """O(n) exact observational fibre collision & minimax lower-bound detector (Section 9.4).

    Enforces preconditions:
      - Compatible scientific hosts (single host_id across batch)
      - Consistent target units
      - Identical target definitions
      - Missing/non-finite target exclusion without zero-imputation
    """
    summary = audit_exact_fibres_detailed(records).value
    return list(summary.witnesses)


def audit_exact_fibres_detailed(records: list[FibreRecord]) -> Result[ExactFibreAuditSummary]:
    if not records:
        raise EpistemicInvariantError("audit_exact_fibres_detailed requires a non-empty record list.")

    hosts = {r.host_id for r in records}
    units = {r.unit for r in records}
    defs = {r.target_definition for r in records}
    if len(hosts) > 1:
        raise EpistemicInvariantError(
            f"Fibre audit precondition failed: incompatible scientific hosts in batch: {sorted(hosts)}"
        )
    if len(units) > 1:
        raise EpistemicInvariantError(
            f"Fibre audit precondition failed: inconsistent target units in batch: {sorted(units)}"
        )
    if len(defs) > 1:
        raise EpistemicInvariantError(
            f"Fibre audit precondition failed: mixed target definitions in batch: {sorted(defs)}"
        )

    host_id = next(iter(hosts))
    unit = next(iter(units))

    groups: dict[str, list[FibreRecord]] = defaultdict(list)
    excluded_missing = 0
    evaluated = 0

    for row in records:
        if row.target is None or not math.isfinite(row.target):
            excluded_missing += 1
            continue
        evaluated += 1
        groups[row.observation].append(row)

    witnesses: list[FibreWitness] = []
    for observation in sorted(groups.keys()):
        group = groups[observation]
        if len(group) < 2:
            continue
        low = min(group, key=lambda r: float(r.target))  # type: ignore[arg-type]
        high = max(group, key=lambda r: float(r.target))  # type: ignore[arg-type]
        diameter = float(high.target) - float(low.target)  # type: ignore[arg-type]
        intervals = [iv for iv in (g.interval() for g in group) if iv is not None]
        cert_diam = compute_interval_certified_separation(intervals)
        if diameter > 0.0:
            witnesses.append(
                FibreWitness(
                    observation=observation,
                    lower_id=low.id,
                    upper_id=high.id,
                    diameter=diameter,
                    minimax_lower_bound=compute_minimax_ambiguity_lower_bound(diameter),
                    certified_diameter=cert_diam,
                    certified_minimax_lower_bound=compute_minimax_ambiguity_lower_bound(cert_diam),
                    member_count=len(group),
                    host_id=host_id,
                    unit=unit,
                )
            )

    max_d = max((w.diameter for w in witnesses)) if witnesses else 0.0
    max_lb = max((w.minimax_lower_bound for w in witnesses)) if witnesses else 0.0
    max_cd = max((w.certified_diameter for w in witnesses)) if witnesses else 0.0

    flags: list[Flag] = []
    if excluded_missing > 0:
        flags.append(
            Flag(
                "MISSING_TARGETS_EXCLUDED",
                "INFO",
                f"Excluded {excluded_missing} records with missing/non-finite targets without zero-imputation.",
            )
        )
    if witnesses:
        flags.append(
            Flag(
                "EXACT_FIBRE_AMBIGUITY_DETECTED",
                "SEPARATION_NOTICE",
                f"Detected {len(witnesses)} colliding observational fibres; minimax error lower bound >= {max_lb:.4f} {unit}.",
            )
        )

    summary = ExactFibreAuditSummary(
        total_input_records=len(records),
        evaluated_records=evaluated,
        excluded_missing_records=excluded_missing,
        distinct_fibres=len(groups),
        witnesses=tuple(witnesses),
        max_diameter=max_d,
        max_minimax_lower_bound=max_lb,
        max_certified_diameter=max_cd,
        host_id=host_id,
        unit=unit,
    )
    return Result(
        value=summary,
        provenance=Provenance(
            engine="ExactObservationalFibreAuditor",
            engine_version="0.2.0",
            input_sha256=compute_sha256([r.id for r in records]),
        ),
        flags=tuple(flags),
    )
