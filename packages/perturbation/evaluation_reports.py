"""Cellular benchmark report builder and cross-repository `enter-evidence-envelope/v1` exporter."""
from __future__ import annotations

from entermol.core.provenance.envelope import (
    EnterEvidenceEnvelope,
    EnvelopeOrigin,
    EnvelopeRecordRef,
    EnvelopeVerificationStatus,
    compute_sha256,
)
from entermol.perturbation.dataset_cards import REGISTERED_CELLULAR_BENCHMARKS
from entermol.perturbation.evidence_records import CellularEvidenceRecord
from entermol.perturbation.metric_registry import CELLULAR_METRIC_PROFILES


def build_cellular_benchmark_report(benchmark_id: str) -> dict[str, object]:
    rec = REGISTERED_CELLULAR_BENCHMARKS[benchmark_id]
    prof = CELLULAR_METRIC_PROFILES.get(rec.evaluation.metric_profile_id)
    envelope = export_cellular_evidence_envelope(rec)
    return {
        "benchmark": rec.model_dump(),
        "metric_profile": {
            "profile_id": prof.profile_id,
            "name": prof.name,
            "competition_year": prof.competition_year,
            "perturbation_class": prof.perturbation_class.value,
            "assay_platform": prof.assay_platform,
            "metrics": list(prof.metrics),
            "notes": prof.notes,
        }
        if prof
        else None,
        "cross_repo_envelope": envelope.model_dump(by_alias=True),
        "applicable_separation_rules": ["SEP-028", "SEP-029", "SEP-030", "SEP-031", "SEP-032"],
    }


def export_cellular_evidence_envelope(record: CellularEvidenceRecord, version: int = 1) -> EnterEvidenceEnvelope:
    return EnterEvidenceEnvelope(
        origin=EnvelopeOrigin(repository="enter-mol", record_id=record.id, version=version),
        record=EnvelopeRecordRef(type="CELLULAR_BENCHMARK_EVIDENCE", host_id=record.host_id),
        status=EnvelopeVerificationStatus(
            source_verified=True,
            claim_verified=(record.evidence.independent_reproduction == "YES"),
        ),
        payload_sha256=compute_sha256(record.model_dump()),
    )
