"""Arc Virtual Cell Challenge 2025 (`cell-eval` v1) benchmark report adapter."""
from __future__ import annotations

from entermol.perturbation.evidence_records import (
    CellularDatasetSpec,
    CellularEvaluationSpec,
    CellularEvidenceRecord,
    PerturbationBenchmarkFamily,
)


class CellEval2025Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "adapter_id": "ADAPTER-CELL-EVAL-2025",
            "metric_profile_id": "METRIC-PROFILE-CELL-EVAL-2025",
            "competition_year": 2025,
            "perturbation_class": "GENETIC_PERTURBATION",
            "distinct_from_cell_eval2": True,
        }

    def capabilities(self) -> list[str]:
        return ["vcc_2025_report_import", "metric_version_lock"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return artifact.get("metric_profile_id", "METRIC-PROFILE-CELL-EVAL-2025") == "METRIC-PROFILE-CELL-EVAL-2025"

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        rec = CellularEvidenceRecord(
            id=str(results.get("id", f"CELL-EV25-{run_id}")),
            model_id=str(results["model_id"]) if results.get("model_id") else None,
            host_id="HOST-CELL-VCC-2025",
            dataset=CellularDatasetSpec(
                dataset_id=str(results.get("dataset_id", "DATASET-ARC-VCC-2025")),
                dataset_revision=str(results.get("dataset_revision", "2025.11-release")),
            ),
            evaluation=CellularEvaluationSpec(
                perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
                benchmark_id=entity_id,
                metric_profile_id="METRIC-PROFILE-CELL-EVAL-2025",
                reference_policy="non_targeting_guide_basal",
                evaluation_protocol_id="PROTOCOL-VCC-2025",
            ),
            reported_metrics=dict(results.get("metrics", {})),  # type: ignore[arg-type]
        )
        return [rec]
