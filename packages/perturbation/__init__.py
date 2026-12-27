"""Cellular Intelligence & Perturbation Evidence package (Pillar P7 / Frontier 5, SEP-028..SEP-032)."""

from entermol.perturbation.context_audit import (
    FlatCellReportView,
    check_modality_transfer_claim,
    comparable_cell_reports,
)
from entermol.perturbation.dataset_cards import REGISTERED_CELLULAR_BENCHMARKS
from entermol.perturbation.evaluation_reports import (
    build_cellular_benchmark_report,
    export_cellular_evidence_envelope,
)
from entermol.perturbation.evidence_records import (
    CellularDatasetSpec,
    CellularEvaluationSpec,
    CellularEvidenceQualitySpec,
    CellularEvidenceRecord,
    CellularScopeLimits,
    PerturbationBenchmarkFamily,
)
from entermol.perturbation.metric_registry import CELLULAR_METRIC_PROFILES, CellularMetricProfile

__all__ = [
    "CELLULAR_METRIC_PROFILES",
    "CellularDatasetSpec",
    "CellularEvaluationSpec",
    "CellularEvidenceQualitySpec",
    "CellularEvidenceRecord",
    "CellularMetricProfile",
    "CellularScopeLimits",
    "FlatCellReportView",
    "PerturbationBenchmarkFamily",
    "REGISTERED_CELLULAR_BENCHMARKS",
    "build_cellular_benchmark_report",
    "check_modality_transfer_claim",
    "comparable_cell_reports",
    "export_cellular_evidence_envelope",
]
