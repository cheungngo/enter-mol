"""Schema and separation-rule validator for YAML/JSON ensemble artifacts."""
from __future__ import annotations

from pathlib import Path
import yaml

from entermol.ensembles.records import EnsembleRecord
from entermol.ensembles.sample_semantics import classify_ensemble_claim


def load_ensemble_record(path_or_payload: Path | str | dict[str, object]) -> EnsembleRecord:
    if isinstance(path_or_payload, Path):
        raw = yaml.safe_load(path_or_payload.read_text(encoding="utf-8"))
    elif isinstance(path_or_payload, str):
        raw = yaml.safe_load(path_or_payload)
    else:
        raw = path_or_payload
    return EnsembleRecord.model_validate(raw)


def validate_ensemble_semantics(record: EnsembleRecord) -> dict[str, object]:
    checks = {
        "TEMPORAL_DYNAMICS": classify_ensemble_claim(record, "TEMPORAL_DYNAMICS"),
        "EQUILIBRIUM_POPULATION": classify_ensemble_claim(record, "EQUILIBRIUM_POPULATION"),
        "EXPERIMENTAL_CONFIRMATION": classify_ensemble_claim(record, "EXPERIMENTAL_CONFIRMATION"),
        "ESTABLISHED_BIOLOGICAL_MECHANISM": classify_ensemble_claim(record, "ESTABLISHED_BIOLOGICAL_MECHANISM"),
        "MODEL_GENERATED_STRUCTURAL_DIVERSITY": classify_ensemble_claim(record, "MODEL_GENERATED_STRUCTURAL_DIVERSITY"),
    }
    applicable_rules = ["SEP-011", "SEP-012", "SEP-013", "SEP-014", "SEP-015"]
    return {
        "ensemble_id": record.ensemble_id,
        "semantics": record.semantics.model_dump(),
        "claim_decisions": checks,
        "applicable_separation_rules": applicable_rules,
    }
