"""Unified ENTER-MOL-Λ4 Evidence Dossier v3 integrating Calibration 2.0 blocking gates & SIE 2.0."""
from __future__ import annotations

from entermol.calibration.group_conformal import evaluate_coverage_deficit_summary
from entermol.core.execution_level import ExecutionLevel, ReproducibilityLevel
from entermol.credibility.context_of_use import ContextOfUseRecord
from entermol.credibility.evidence_requirements import evaluate_credibility_readiness


def evaluate_readiness_dossier_v3(
    cou: ContextOfUseRecord,
    nominal_coverage: float = 0.90,
    observed_coverage: float | None = None,
    execution_level: ExecutionLevel = ExecutionLevel.H2_OUTPUTS_RECOMPUTED,
    reproducibility_level: ReproducibilityLevel = ReproducibilityLevel.R4_STATISTICAL_RESULT_REPRODUCED,
    max_coverage_deficit: float = 0.03,
) -> dict[str, object]:
    """Calibration failure under shift (e.g. EMOL03vQ 73.54% vs 90%) acts as an explicit blocking gate."""
    base_ready = evaluate_credibility_readiness(cou)
    cal_gate = None
    blocked_by_calibration = False
    if observed_coverage is not None:
        cal_gate = evaluate_coverage_deficit_summary(
            nominal_coverage=nominal_coverage,
            observed_coverage=observed_coverage,
            tolerance=max_coverage_deficit,
        )
        blocked_by_calibration = bool(cal_gate["blocking_gate_triggered"])

    final_status = str(base_ready["status"])
    if blocked_by_calibration and final_status == "EVIDENCE_REQUIREMENTS_MET":
        final_status = "MANDATORY_REQUIREMENT_FAILED"

    return {
        "schema": "entermol-evidence-dossier/v3",
        "context_id": cou.id,
        "model_id": cou.model.id,
        "checklist_readiness": base_ready,
        "calibration_gate": cal_gate,
        "blocked_by_calibration_deficit": blocked_by_calibration,
        "execution_level": execution_level.value,
        "reproducibility_level": reproducibility_level.value,
        "final_dossier_status": final_status,
        "constitutes_regulatory_approval": False,
        "bar_increment": 0,
    }
