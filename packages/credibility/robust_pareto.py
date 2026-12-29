"""Hard-Gated & Ancestor-Propagated 3-Axis Interval Pareto Dominance Engine 4.0
(`ALG-PARETO-4`, `UPG-06`, `UPG-19`, `Math08-A-v3`, `SEP-060`, `SEP-106`, `SEP-131`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.axis_information import audit_interval_axes_informativeness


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


def propagate_three_axis_verification_dag(
    node_tiers: dict[str, tuple[int, int, int]],
    parent_edges: list[tuple[str, str]],
) -> dict[str, tuple[int, int, int]]:
    """`Math08-A-v3` 3-axis verification lattice propagation across a prerequisite DAG (`parent -> child`).

    - Effective tier is the componentwise infimum over a node and all its ancestors:
      tau_eff(v) = min_{u in anc(v) union {v}} (tau_ident(u), tau_cal(u), tau_trans(u)).
    - Cycles raise `EpistemicInvariantError`.
    - References to unregistered parent nodes fail closed to (0, 0, 0).
    """
    if not node_tiers:
        raise EpistemicInvariantError("node_tiers must be non-empty.")
    clean_tiers: dict[str, tuple[int, int, int]] = {}
    for nid, tvec in node_tiers.items():
        if len(tvec) != 3 or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in tvec):
            raise EpistemicInvariantError(f"Tier vector on {nid!r} must be 3 non-negative integers.")
        clean_tiers[nid] = (int(tvec[0]), int(tvec[1]), int(tvec[2]))

    children: dict[str, list[str]] = {nid: [] for nid in clean_tiers}
    indegree: dict[str, int] = {nid: 0 for nid in clean_tiers}
    fail_closed_nodes: set[str] = set()

    for parent, child in parent_edges:
        if child not in clean_tiers:
            raise EpistemicInvariantError(f"DAG edge references unknown child node {child!r}.")
        if parent not in clean_tiers:
            # Missing parent fails closed to (0, 0, 0) without fabricating ancestor tiers
            fail_closed_nodes.add(child)
            continue
        children[parent].append(child)
        indegree[child] += 1

    eff: dict[str, tuple[int, int, int]] = {
        nid: ((0, 0, 0) if nid in fail_closed_nodes else clean_tiers[nid])
        for nid in clean_tiers
    }

    queue: deque[str] = deque([nid for nid, deg in indegree.items() if deg == 0])
    visited = 0
    while queue:
        u = queue.popleft()
        visited += 1
        tu = eff[u]
        for v in children[u]:
            tv = eff[v]
            eff[v] = (min(tv[0], tu[0]), min(tv[1], tu[1]), min(tv[2], tu[2]))
            indegree[v] -= 1
            if indegree[v] == 0:
                queue.append(v)

    if visited != len(clean_tiers):
        raise EpistemicInvariantError("Cycle detected in verification prerequisite DAG (Math08-A-v3 / SEP-106).")

    return eff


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


def evaluate_interval_pareto_frontier(
    candidates: list[ParetoCandidate],
    verification_tiers: dict[str, tuple[int, int, int]] | None = None,
    parent_edges: list[tuple[str, str]] | None = None,
    required_min_tier: tuple[int, int, int] | None = None,
) -> dict[str, object]:
    """Execute hard gates & optional `Math08-A-v3` 3-axis DAG tier propagation BEFORE interval dominance,
    preserving all decision-relevant interval uncertainty (`UPG-06`, `UPG-19`).
    """
    if len(candidates) < 2:
        raise EpistemicInvariantError("evaluate_interval_pareto_frontier requires >= 2 candidates.")

    axis_names = sorted(candidates[0].axis_intervals.keys())
    for c in candidates:
        if sorted(c.axis_intervals.keys()) != axis_names:
            raise EpistemicInvariantError(f"Candidate {c.candidate_id} has mismatched Pareto axes.")
        for ax, (lo, hi) in c.axis_intervals.items():
            if lo > hi:
                raise EpistemicInvariantError(f"Invalid interval [{lo}, {hi}] on {c.candidate_id}/{ax}.")

    effective_tiers: dict[str, tuple[int, int, int]] | None = None
    if verification_tiers is not None:
        effective_tiers = propagate_three_axis_verification_dag(verification_tiers, parent_edges or [])

    eligible: list[ParetoCandidate] = []
    disqualified: dict[str, list[str]] = {}
    for c in candidates:
        ok, reasons = c.passes_hard_gates()
        if effective_tiers is not None and required_min_tier is not None:
            t_eff = effective_tiers.get(c.candidate_id, (0, 0, 0))
            if any(t_eff[idx] < required_min_tier[idx] for idx in range(3)):
                ok = False
                reasons.append("UPSTREAM_DAG_VERIFICATION_TIER_FAILED")
        if ok:
            eligible.append(c)
        else:
            disqualified[c.candidate_id] = reasons

    if len(eligible) >= 2:
        intervals_by_ax = {
            ax: [c.axis_intervals[ax] for c in eligible]
            for ax in axis_names
        }
        ax_info = audit_interval_axes_informativeness(intervals_by_ax)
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

    rules = ["SEP-060"]
    if effective_tiers is not None:
        rules.append("SEP-106")

    out: dict[str, object] = {
        "axis_audit": ax_info,
        "active_axes_used": active_axes,
        "certainly_nondominated": certainly_nondominated,
        "potentially_nondominated": potentially_nondominated,
        "certainly_dominated": certainly_dominated,
        "disqualified": disqualified,
        "classifications": classifications,
        "applicable_rules": rules,
    }
    if effective_tiers is not None:
        out["effective_verification_tiers"] = {k: list(v) for k, v in effective_tiers.items()}
    return out
