"""Survival rate and missingness-safe provenance accounting for imported ensemble artifacts."""
from __future__ import annotations

from entermol.core.schemas.lifted import Lifted, MissingReason
from entermol.ensembles.records import EnsembleRecord


def summarize_ensemble_survival(record: EnsembleRecord) -> dict[str, object]:
    q = record.quality
    if q.total_records is None or q.accepted_records is None or q.total_records <= 0:
        survival: Lifted[float] = Lifted.missing(
            MissingReason.INSUFFICIENT_METADATA,
            "Sample survival counts (total_records / accepted_records) were not supplied in artifact.",
        )
    else:
        survival = Lifted.of(round(q.accepted_records / q.total_records, 6))

    return {
        "ensemble_id": record.ensemble_id,
        "model_id": record.source.model_id,
        "checkpoint_revision": record.source.checkpoint_revision,
        "artifact_id": record.source.artifact_id,
        "total_records": q.total_records,
        "accepted_records": q.accepted_records,
        "rejected_records": q.rejected_records,
        "survival_fraction": survival.to_dict(),
        "exclusion_reasons": q.exclusion_reasons,
    }
