"""Arc Virtual Cell Challenge 2026 (`cell-eval2`) CRISPRi unseen-cell-line zero-shot report adapter.

Registered independently from `cell-eval` (2025) and blocked from automatic chemical perturbation claims (`SEP-031`).
"""
from __future__ import annotations

from entermol.perturbation.evidence_records import (
    CellularDatasetSpec,
    CellularEvaluationSpec,
    CellularEvidenceRecord,
    CellularScopeLimits,
    PerturbationBenchmarkFamily,
)


class CellEval2026Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "adapter_id": "ADAPTER-CELL-EVAL2-2026",
            "metric_profile_id": "METRIC-PROFILE-CELL-EVAL2-2026",
            "competition_year": 2026,
            "perturbation_class": "GENETIC_PERTURBATION",
            "assay": "CRISPRi knockdown + 10x Flex across 6 unseen cell lines",
            "chemical_perturbation_transfer_admitted": False,
        }

    def capabilities(self) -> list[str]:
        return ["vcc_2026_zero_shot_report_import", "crispri_vs_chemical_modality_guard"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return artifact.get("metric_profile_id", "METRIC-PROFILE-CELL-EVAL2-2026") == "METRIC-PROFILE-CELL-EVAL2-2026"

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        rec = CellularEvidenceRecord(
            id=str(results.get("id", f"CELL-EV26-{run_id}")),
            model_id=str(results["model_id"]) if results.get("model_id") else None,
            host_id="HOST-CELL-VCC-2026",
            dataset=CellularDatasetSpec(
                dataset_id=str(results.get("dataset_id", "DATASET-ARC-VCC-2026")),
                dataset_revision=str(results.get("dataset_revision", "2026.10-flex6")),
                modality="TRANSCRIPTOMICS_10X_FLEX",
            ),
            evaluation=CellularEvaluationSpec(
                perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
                benchmark_id=entity_id,
                metric_profile_id="METRIC-PROFILE-CELL-EVAL2-2026",
                reference_policy="non_targeting_guide_basal_unseen_line",
                evaluation_protocol_id="PROTOCOL-VCC-2026-ZERO-SHOT",
            ),
            scope=CellularScopeLimits(cross_context_transfer="BENCHMARKED_HELD_OUT_LINES"),
            reported_metrics=dict(results.get("metrics", {})),  # type: ignore[arg-type]
        )
        return [rec]
