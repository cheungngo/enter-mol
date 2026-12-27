"""Registered cellular perturbation datasets and benchmark cards."""
from __future__ import annotations

from entermol.perturbation.evidence_records import (
    CellularDatasetSpec,
    CellularEvaluationSpec,
    CellularEvidenceQualitySpec,
    CellularEvidenceRecord,
    CellularScopeLimits,
    PerturbationBenchmarkFamily,
)

REGISTERED_CELLULAR_BENCHMARKS: dict[str, CellularEvidenceRecord] = {
    "BENCH-CELL-001": CellularEvidenceRecord(
        id="BENCH-CELL-001",
        model_id="MODEL-STATE-V1",
        host_id="HOST-CELL-TAHOE-V1",
        dataset=CellularDatasetSpec(
            dataset_id="DATASET-TAHOE-100M",
            dataset_revision="2026.09-cell",
            modality="TRANSCRIPTOMICS",
        ),
        evaluation=CellularEvaluationSpec(
            perturbation_class=PerturbationBenchmarkFamily.CHEMICAL_PERTURBATION,
            benchmark_id="BENCH-CELL-001",
            metric_profile_id="METRIC-PROFILE-TAHOE-CHEM-V1",
            reference_policy="vehicle_dmso_basal_control",
            evaluation_protocol_id="PROTOCOL-TAHOE-HOLDOUT-V1",
        ),
        evidence=CellularEvidenceQualitySpec(
            observation_type="PUBLISHED_BENCHMARK",
            independent_reproduction="UNKNOWN",
        ),
        scope=CellularScopeLimits(cross_context_transfer="NOT_ESTABLISHED"),
    ),
    "BENCH-CELL-VCC-2025": CellularEvidenceRecord(
        id="BENCH-CELL-VCC-2025",
        model_id=None,
        host_id="HOST-CELL-VCC-2025",
        dataset=CellularDatasetSpec(
            dataset_id="DATASET-ARC-VCC-2025",
            dataset_revision="2025.11-release",
            modality="TRANSCRIPTOMICS",
        ),
        evaluation=CellularEvaluationSpec(
            perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
            benchmark_id="BENCH-CELL-VCC-2025",
            metric_profile_id="METRIC-PROFILE-CELL-EVAL-2025",
            reference_policy="non_targeting_guide_basal",
            evaluation_protocol_id="PROTOCOL-VCC-2025",
        ),
        evidence=CellularEvidenceQualitySpec(
            observation_type="PUBLISHED_BENCHMARK",
            independent_reproduction="PARTIAL",
        ),
    ),
    "BENCH-CELL-VCC-2026": CellularEvidenceRecord(
        id="BENCH-CELL-VCC-2026",
        model_id=None,
        host_id="HOST-CELL-VCC-2026",
        dataset=CellularDatasetSpec(
            dataset_id="DATASET-ARC-VCC-2026",
            dataset_revision="2026.10-flex6",
            modality="TRANSCRIPTOMICS_10X_FLEX",
        ),
        evaluation=CellularEvaluationSpec(
            perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
            benchmark_id="BENCH-CELL-VCC-2026",
            metric_profile_id="METRIC-PROFILE-CELL-EVAL2-2026",
            reference_policy="non_targeting_guide_basal_unseen_line",
            evaluation_protocol_id="PROTOCOL-VCC-2026-ZERO-SHOT",
        ),
        evidence=CellularEvidenceQualitySpec(
            observation_type="PUBLISHED_BENCHMARK",
            independent_reproduction="UNKNOWN",
        ),
        scope=CellularScopeLimits(cross_context_transfer="BENCHMARKED_HELD_OUT_LINES"),
    ),
}
