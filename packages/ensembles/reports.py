"""CPU-first Ensemble Audit Report generator."""
from __future__ import annotations

from pathlib import Path

from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256
from entermol.ensembles.provenance import summarize_ensemble_survival
from entermol.ensembles.records import EnsembleRecord
from entermol.ensembles.validation import load_ensemble_record, validate_ensemble_semantics


def audit_ensemble_artifact(source: Path | str | dict[str, object] | EnsembleRecord) -> Result[dict[str, object]]:
    rec = source if isinstance(source, EnsembleRecord) else load_ensemble_record(source)
    survival = summarize_ensemble_survival(rec)
    semantics = validate_ensemble_semantics(rec)
    flags: list[Flag] = [
        Flag(
            "SEP_012_013_ACTIVE",
            "SEPARATION_NOTICE",
            "Ensemble sampling frequencies and unordered reverse-diffusion frames remain separated from Boltzmann populations and MD trajectories.",
        )
    ]
    payload = {
        "record": rec.model_dump(),
        "survival_audit": survival,
        "semantics_audit": semantics,
        "cpu_first_inspected": True,
    }
    return Result(
        value=payload,
        provenance=Provenance(
            engine="EnsembleArtifactAuditor",
            engine_version="0.2.0",
            input_sha256=compute_sha256(rec.model_dump()),
            source_ids=(rec.source.model_id, rec.source.artifact_id),
        ),
        flags=tuple(flags),
    )
