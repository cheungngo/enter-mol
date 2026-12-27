"""Shift-Aware Conformal Calibration 2.0, Group/Class/Weighted Conformal, Coverage-Deficit Gates,
Support-Overlap Diagnostics, Risk–Coverage Selective Prediction, and Principled Abstention."""

from entermol.calibration.abstention import apply_selective_abstention
from entermol.calibration.group_conformal import (
    audit_group_conformal_coverage,
    evaluate_coverage_deficit_summary,
)
from entermol.calibration.selective_risk import compute_risk_coverage_curve
from entermol.calibration.shift_diagnostics import diagnose_support_overlap
from entermol.calibration.split_conformal import (
    audit_class_conditional_conformal_sets,
    audit_conformal_regression,
    finite_sample_conformal_quantile,
)
from entermol.calibration.weighted_conformal import weighted_conformal_predict

__all__ = [
    "apply_selective_abstention",
    "audit_class_conditional_conformal_sets",
    "audit_conformal_regression",
    "audit_group_conformal_coverage",
    "compute_risk_coverage_curve",
    "diagnose_support_overlap",
    "evaluate_coverage_deficit_summary",
    "finite_sample_conformal_quantile",
    "weighted_conformal_predict",
]
