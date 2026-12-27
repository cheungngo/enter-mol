"""Metric-version & perturbation-modality compatibility auditor (Section 15.4, SEP-028..SEP-032)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.perturbation.evidence_records import CellularEvidenceRecord, PerturbationBenchmarkFamily


@dataclass(frozen=True)
class FlatCellReportView:
    dataset_revision: str | None
    metric_profile_id: str | None
    perturbation_class: str | None
    reference_policy: str | None
    evaluation_protocol_id: str | None


def _extract_view(obj: CellularEvidenceRecord | FlatCellReportView | object) -> FlatCellReportView:
    if isinstance(obj, CellularEvidenceRecord):
        return FlatCellReportView(
            dataset_revision=obj.dataset.dataset_revision,
            metric_profile_id=obj.evaluation.metric_profile_id,
            perturbation_class=obj.evaluation.perturbation_class.value,
            reference_policy=obj.evaluation.reference_policy,
            evaluation_protocol_id=obj.evaluation.evaluation_protocol_id,
        )
    if isinstance(obj, FlatCellReportView):
        return obj
    return FlatCellReportView(
        dataset_revision=getattr(obj, "dataset_revision", None),
        metric_profile_id=getattr(obj, "metric_profile_id", None),
        perturbation_class=getattr(obj, "perturbation_class", None),
        reference_policy=getattr(obj, "reference_policy", None),
        evaluation_protocol_id=getattr(obj, "evaluation_protocol_id", None),
    )


def comparable_cell_reports(a: object, b: object) -> dict[str, object]:
    """Section 15.4 metric-version and modality compatibility check."""
    va = _extract_view(a)
    vb = _extract_view(b)
    required = (
        "dataset_revision",
        "metric_profile_id",
        "perturbation_class",
        "reference_policy",
        "evaluation_protocol_id",
    )
    missing: list[str] = []
    differences: list[str] = []

    for field in required:
        left = getattr(va, field, None)
        right = getattr(vb, field, None)
        if left is None or right is None:
            missing.append(field)
        elif left != right:
            differences.append(field)

    if missing:
        return {"status": "INSUFFICIENT_METADATA", "fields": missing}
    if differences:
        rules = ["SEP-032"]
        if "perturbation_class" in differences:
            rules.append("SEP-031")
        return {
            "status": "NOT_DIRECTLY_COMPARABLE",
            "fields": differences,
            "applicable_rules": sorted(rules),
        }
    return {"status": "COMPARABLE", "fields": []}


def check_modality_transfer_claim(
    record: CellularEvidenceRecord,
    claimed_target_modality: PerturbationBenchmarkFamily,
) -> dict[str, object]:
    if record.evaluation.perturbation_class != claimed_target_modality:
        return {
            "admitted": False,
            "status": "BLOCKED_MODALITY_MISMATCH",
            "rule": "SEP-031",
            "detail": (
                f"Benchmark {record.id} evaluates {record.evaluation.perturbation_class.value} and cannot "
                f"automatically establish {claimed_target_modality.value} generalization."
            ),
        }
    return {"admitted": True, "status": "MODALITY_MATCHED"}
