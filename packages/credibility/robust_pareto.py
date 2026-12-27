"""Hard-Gated Interval Pareto Dominance Engine 3.0 (Sections 14.2 & 14.4, SEP-060)."""
from __future__ import annotations

from dataclasses import dataclass, field

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.axis_information import audit_pareto_axes_informativeness


@dataclass(frozen=True)
class ParetoCandidate:
    candidate_id: str
    axis_intervals: dict[str, tuple[float, float]]  # maximized [L_j(x), U_j(x)]
    scientific_compatible: bool = True
    required_evidence_available: bool = True
    safety_and_context_cleared: bool = True
    license_eligible: bool = True
    uncertainty_adequate: bool = True
    disqualification_notes: tuple[str, ...] = field(default_factory=tuple)

    def passes_hard_gates(self) -> tuple[bool, list[str]]:
        failed: list[str] = []
        if not self.scientific_compatible:
            failed.append("SCIENTIFIC_COMPATIBILITY_FAILED")
        if not self.required_evidence_available:
            failed.append("REQUIRED_EVIDENCE_MISSING")
        if not self.safety_and_context_cleared:
            failed.append("SAFETY_OR_CONTEXT_RESTRICTED")
        if not self.license_eligible:
            failed.append("LICENSE_INELIGIBLE")
        if not self.uncertainty_adequate:
            failed.append("UNCERTAINTY_OR_CALIBRATION_INADEQUATE")
        return (len(failed) == 0, failed)


def certainly_dominates(
    x: ParetoCandidate,
    y: ParetoCandidate,
    active_axes: list[str],
) -> bool:
    """Section 14.2: x >_certain y iff L_j(x) >= U_j(y) for all active j, with strict > for at least one j."""
    strict = False
    for ax in active_axes:
        lx, _ = x.axis_intervals[ax]
        _, uy = y.axis_intervals[ax]
        if lx < (uy - 1e-12):
            return False
        if lx > (uy + 1e-12):
            strict = True
    return strict


def potentially_dominates(
    x: ParetoCandidate,
    y: ParetoCandidate,
    active_axes: list[str],
) -> bool:
    """Exists realization in intervals where x dominates y: U_j(x) >= L_j(y) for all j and U_j(x) > L_j(y) for some j."""
    strict = False
    for ax in active_axes:
        _, ux = x.axis_intervals[ax]
        ly, _ = y.axis_intervals[ax]
        if ux < (ly - 1e-12):
            return False
        if ux > (ly + 1e-12):
            strict = True
    return strict


def evaluate_interval_pareto_frontier(candidates: list[ParetoCandidate]) -> dict[str, object]:
    """Execute Section 14.4 hard gates BEFORE interval dominance so disqualified candidates cannot knock out valid ones."""
    if len(candidates) < 2:
        raise EpistemicInvariantError("evaluate_interval_pareto_frontier requires >= 2 candidates.")

    axis_names = sorted(candidates[0].axis_intervals.keys())
    for c in candidates:
        if sorted(c.axis_intervals.keys()) != axis_names:
            raise EpistemicInvariantError(f"Candidate {c.candidate_id} has mismatched Pareto axes.")
        for ax, (lo, hi) in c.axis_intervals.items():
            if lo > hi:
                raise EpistemicInvariantError(f"Invalid interval [{lo}, {hi}] on {c.candidate_id}/{ax}.")

    eligible: list[ParetoCandidate] = []
    disqualified: dict[str, list[str]] = {}
    for c in candidates:
        ok, reasons = c.passes_hard_gates()
        if ok:
            eligible.append(c)
        else:
            disqualified[c.candidate_id] = reasons

    if len(eligible) >= 2:
        midpoints = {
            ax: [0.5 * (c.axis_intervals[ax][0] + c.axis_intervals[ax][1]) for c in eligible]
            for ax in axis_names
        }
        ax_info = audit_pareto_axes_informativeness(midpoints)
        active_axes = list(ax_info["discriminating_axes"]) or axis_names  # type: ignore[arg-type]
    else:
        ax_info = {"discriminating_axes": axis_names, "non_discriminating_axes": []}
        active_axes = axis_names

    classifications: dict[str, str] = {}
    certainly_nondominated: list[str] = []
    potentially_nondominated: list[str] = []
    certainly_dominated: list[str] = []

    for cid in disqualified:
        classifications[cid] = "DISQUALIFIED_BY_HARD_GATE"

    for c in eligible:
        is_cert_dom = any(
            other.candidate_id != c.candidate_id and certainly_dominates(other, c, active_axes)
            for other in eligible
        )
        if is_cert_dom:
            classifications[c.candidate_id] = "CERTAINLY_DOMINATED"
            certainly_dominated.append(c.candidate_id)
            continue

        is_pot_dom = any(
            other.candidate_id != c.candidate_id and potentially_dominates(other, c, active_axes)
            for other in eligible
        )
        if not is_pot_dom:
            classifications[c.candidate_id] = "CERTAINLY_NONDOMINATED"
            certainly_nondominated.append(c.candidate_id)
        else:
            classifications[c.candidate_id] = "POTENTIALLY_NONDOMINATED"
            potentially_nondominated.append(c.candidate_id)

    return {
        "axis_audit": ax_info,
        "active_axes_used": active_axes,
        "certainly_nondominated": certainly_nondominated,
        "potentially_nondominated": potentially_nondominated,
        "certainly_dominated": certainly_dominated,
        "disqualified": disqualified,
        "classifications": classifications,
        "applicable_rules": ["SEP-060"],
    }
