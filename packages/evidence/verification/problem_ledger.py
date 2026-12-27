"""Standing open-problem bar ledger (PROBLEM-001..PROBLEM-016) and non-promotional conjecture pilot evaluator
(HYP-0001..HYP-0008).

Inspired directly by enter.grok.me/problems and enter.grok.me/conjectures:
- Filled segments count verified narrow sub-results; muted segments record non-counting work (`BAR_INCREMENT = 0`).
- Terminal open problem segment remains strictly EMPTY while `is_solved == False` (EQ-0118).
- Moving a pilot control recalculates the explicit mathematical formula without promoting the conjecture (`SEP-040`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from entermol.core.entities.models import BarSegmentState, HypothesisRecord, OpenProblemRecord
from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class MilestoneSpec:
    id: str
    label: str
    kind: str = "INTERMEDIATE"  # "INTERMEDIATE" | "TERMINAL"


def problem_progress(
    problem: OpenProblemRecord,
    verified_milestone_ids: set[str] | None = None,
    terminal_resolution_verified: bool = False,
) -> dict[str, object]:
    """Compute EQ-0118 segmented scientific progress invariant."""
    all_segments: list[BarSegmentState] = [s for b in problem.bars for s in b.segments]
    total = len(all_segments)
    if total == 0:
        raise EpistemicInvariantError(f"Problem {problem.id} requires at least one milestone segment.")

    raw_filled = sum(1 for s in all_segments if s == BarSegmentState.FILLED)
    if verified_milestone_ids is not None:
        raw_filled = len(verified_milestone_ids)

    if not problem.is_solved:
        filled = min(raw_filled, total - 1)
        status = "OPEN"
    else:
        non_terminal = min(raw_filled, total - 1)
        filled = non_terminal + (1 if terminal_resolution_verified else 0)
        status = "SOLVED" if terminal_resolution_verified else "OPEN"

    return {
        "problem_id": problem.id,
        "filled": filled,
        "muted_non_counting": sum(1 for s in all_segments if s == BarSegmentState.MUTED),
        "total": total,
        "status": status,
        "terminal_bar_empty": (not problem.is_solved) and (all_segments[-1] == BarSegmentState.EMPTY),
        "bar_increment": 0,
    }


class ProblemBarLedger:
    """Audits standing open problems and summarizes filled/muted/empty bar state."""

    def __init__(self, problems: list[OpenProblemRecord]) -> None:
        self._problems = {p.id: p for p in problems}

    def get(self, problem_id: str) -> dict[str, object]:
        if problem_id not in self._problems:
            raise EpistemicInvariantError(f"Unknown problem_id: {problem_id!r}")
        for row in self.summary():
            if row["id"] == problem_id:
                return row
        raise EpistemicInvariantError(f"Problem {problem_id!r} missing from summary.")

    def summary(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for pid, prob in sorted(self._problems.items()):
            total_filled = sum(b.filled_count for b in prob.bars)
            total_muted = sum(b.muted_count for b in prob.bars)
            total_segments = sum(b.total_count for b in prob.bars)
            rows.append(
                {
                    "id": pid,
                    "title": prob.title,
                    "question": prob.question,
                    "domain": prob.domain,
                    "is_solved": prob.is_solved,
                    "filled_segments": total_filled,
                    "muted_segments_non_counting": total_muted,
                    "empty_segments": total_segments - total_filled - total_muted,
                    "total_segments": total_segments,
                    "terminal_bar_empty": prob.bars[-1].segments[-1].value == "EMPTY",
                    "explicit_non_claims": prob.explicit_non_claims,
                    "related_hypotheses": prob.related_hypotheses,
                    "bars": [
                        {
                            "label": b.label,
                            "filled": b.filled_count,
                            "muted": b.muted_count,
                            "total": b.total_count,
                            "segments": [s.value for s in b.segments],
                            "evidence_refs": b.evidence_refs,
                            "notes": b.notes,
                        }
                        for b in prob.bars
                    ],
                }
            )
        return rows


def evaluate_pilot_formula(
    hypothesis: HypothesisRecord,
    params: dict[str, float] | None = None,
) -> dict[str, object]:
    """Recalculate a conjecture's explicit mathematical pilot formula without promoting status (`SEP-040`).

    Supports all 8 EnterMol registered pilot families (`HYP-0001`..`HYP-0008`):
    1. `clash_decay_pilot` (HYP-0001)
    2. `scaffold_leakage_inflation` (HYP-0002)
    3. `macrocycle_boltzmann_strain` (HYP-0003)
    4. `conformal_rationale_gap` (HYP-0004)
    5. `representation_ambiguity_minimax` (HYP-0005 / EQ-0104): E_min >= D_f(o) / 2
    6. `benchmark_ranking_instability` (HYP-0006 / EQ-0113): Delta_rank = 1 - tau
    7. `shared_lineage_effective_n` (HYP-0007 / EQ-0114): n_eff = n / (1 + (n - 1) * rho)
    8. `scientific_bridge_incompleteness` (HYP-0008 / EQ-0116): unsatisfied_requirement_fraction
    """
    merged = dict(hypothesis.pilot_default_params)
    if params:
        merged.update(params)

    fid = hypothesis.pilot_formula_id or "clash_decay_pilot"
    if fid == "clash_decay_pilot":
        p_conf = min(max(merged.get("p_conf", 0.85), 0.0), 1.0)
        p_clash = min(max(merged.get("p_clash", 0.28), 0.0), 1.0)
        t_ns = max(merged.get("t_ns", 30.0), 0.0)
        tau_ns = max(merged.get("tau_md_ns", 40.0), 1e-6)
        value = p_conf * (1.0 - p_clash) * math.exp(-t_ns / tau_ns)
        metric_label = "retained_valid_pose_fraction"
    elif fid == "scaffold_leakage_inflation":
        true_r2 = min(max(merged.get("true_r2", 0.42), 0.0), 1.0)
        s_overlap = min(max(merged.get("scaffold_overlap", 0.55), 0.0), 1.0)
        alpha = min(max(merged.get("leakage_coupling", 0.65), 0.0), 1.0)
        value = true_r2 + alpha * (1.0 - true_r2) * s_overlap
        metric_label = "inflated_apparent_r2"
    elif fid == "macrocycle_boltzmann_strain":
        n_conf = max(merged.get("n_conformers", 25.0), 1.0)
        delta_e = merged.get("energy_rmse_kcal_mol", 0.78)
        kbt = 0.592186
        value = 1.0 / (1.0 + math.log1p(n_conf - 1.0) * (1.0 - math.exp(-abs(delta_e) / kbt)))
        metric_label = "boltzmann_rank_stability_index"
    elif fid == "conformal_rationale_gap":
        p_text = min(max(merged.get("p_plausible_rationale", 0.80), 0.0), 1.0)
        p_ident = min(max(merged.get("p_causal_identifiable", 0.25), 0.0), 1.0)
        value = p_text * (1.0 - p_ident)
        metric_label = "ungrounded_mechanism_risk"
    elif fid == "representation_ambiguity_minimax":
        fibre_diameter = max(merged.get("fibre_diameter", 3.5), 0.0)
        meas_half_width = max(merged.get("measurement_interval_half_width", 0.0), 0.0)
        certified_sep = max(0.0, fibre_diameter - 2.0 * meas_half_width)
        value = certified_sep / 2.0
        metric_label = "minimax_deterministic_error_lower_bound"
    elif fid == "benchmark_ranking_instability":
        kendall_tau = min(max(merged.get("kendall_tau", 0.333333), -1.0), 1.0)
        value = 1.0 - kendall_tau
        metric_label = "kendall_ranking_instability_delta"
    elif fid == "shared_lineage_effective_n":
        n_obs = max(merged.get("n_records", 10.0), 1.0)
        rho = min(max(merged.get("assumed_correlation_rho", 0.50), 0.0), 1.0)
        value = n_obs / (1.0 + (n_obs - 1.0) * rho)
        metric_label = "illustrative_effective_sample_size"
    elif fid == "scientific_bridge_incompleteness":
        n_req = max(merged.get("total_requirements", 4.0), 1.0)
        n_sat = min(max(merged.get("satisfied_requirements", 1.0), 0.0), n_req)
        value = (n_req - n_sat) / n_req
        metric_label = "unmet_bridge_requirement_fraction"
    else:
        raise EpistemicInvariantError(f"Unknown pilot_formula_id: {fid!r}")

    return {
        "hypothesis_id": hypothesis.id,
        "status": hypothesis.status,
        "premise_eligible": False,
        "bar_increment": 0,
        "promoted": False,
        "pilot_formula_id": fid,
        "parameters": merged,
        "metric_label": metric_label,
        "calculated_value": round(value, 6),
        "notice": "Moving parameters recalculates the explicit pilot formula only; it never promotes the conjecture (SEP-040).",
    }
