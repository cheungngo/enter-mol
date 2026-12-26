"""Standing open-problem bar ledger and non-promotional conjecture pilot evaluator.

Inspired directly by enter.grok.me/problems and enter.grok.me/conjectures:
- Filled segments count verified narrow sub-results; muted segments record non-counting work (`BAR_INCREMENT = 0`).
- Moving a pilot control recalculates the explicit mathematical formula without promoting the conjecture.
"""
from __future__ import annotations

import math

from entermol.core.entities.models import HypothesisRecord, OpenProblemRecord
from entermol.core.schemas.lifted import EpistemicInvariantError


class ProblemBarLedger:
    """Audits standing open problems and summarizes filled/muted/empty bar state."""

    def __init__(self, problems: list[OpenProblemRecord]) -> None:
        self._problems = {p.id: p for p in problems}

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
                    "domain": prob.domain,
                    "is_solved": prob.is_solved,
                    "filled_segments": total_filled,
                    "muted_segments_non_counting": total_muted,
                    "empty_segments": total_segments - total_filled - total_muted,
                    "total_segments": total_segments,
                    "terminal_bar_empty": prob.bars[-1].segments[-1].value == "EMPTY",
                    "bars": [
                        {
                            "label": b.label,
                            "filled": b.filled_count,
                            "muted": b.muted_count,
                            "total": b.total_count,
                            "segments": [s.value for s in b.segments],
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
    """Recalculate a conjecture's explicit mathematical pilot formula without promoting status.

    Supports EnterMol's registered pilot families:
    1. `clash_decay_pilot`: effective valid hit yield y_eff = p_conf * (1 - p_clash) * exp(-t_ns / tau_md_ns)
       (analogous to enter.grok.me's epoch loss-times-replacement pilot, applied to co-folded pose drift).
    2. `scaffold_leakage_inflation`: apparent_r2 = true_r2 + alpha_leak * (1 - true_r2) * s_overlap
    3. `macrocycle_boltzmann_strain`: boltzmann_active_frac = 1 / (1 + (n_conf - 1) * exp(-delta_e_kcal / (0.592 * temp_ratio)))
    4. `conformal_rationale_gap`: false_mechanism_rate = p_plausible_text * (1 - p_causal_identifiable)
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
        kbt = 0.592186  # kcal/mol at 298.15 K
        # Fraction of Boltzmann weight retained vs spurious energy noise
        value = 1.0 / (1.0 + math.log1p(n_conf - 1.0) * (1.0 - math.exp(-abs(delta_e) / kbt)))
        metric_label = "boltzmann_rank_stability_index"
    elif fid == "conformal_rationale_gap":
        p_text = min(max(merged.get("p_plausible_rationale", 0.80), 0.0), 1.0)
        p_ident = min(max(merged.get("p_causal_identifiable", 0.25), 0.0), 1.0)
        value = p_text * (1.0 - p_ident)
        metric_label = "ungrounded_mechanism_risk"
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
        "notice": "Moving parameters recalculates the explicit pilot formula only; it never promotes the conjecture.",
    }
