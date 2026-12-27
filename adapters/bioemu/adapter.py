"""BioEmu v1 (monomer backbone equilibrium sampler) CPU-first artifact ingestion adapter.

Registered strictly separately from BioEmu-2 per Section 2 corrections.
"""
from __future__ import annotations

from entermol.ensembles.records import (
    EnsembleQualitySpec,
    EnsembleRecord,
    EnsembleSemanticsSpec,
    EnsembleSourceSpec,
)
from entermol.ensembles.reports import audit_ensemble_artifact


class BioEmuV1Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-BIOEMU-V1",
            "name": "BioEmu v1.0",
            "parameters_approx": "31M",
            "scope": "monomer_backbone_only_no_ligands",
            "license": "MIT",
            "upstream_inference_hardware": "Linux + GPU recommended; CPU artifact ingestion supported",
            "distinct_from_bioemu2": True,
        }

    def capabilities(self) -> list[str]:
        return ["monomer_backbone_ensemble_artifact_import", "sample_semantics_audit"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        if artifact.get("has_explicit_ligand") or artifact.get("chain_count", 1) != 1:  # type: ignore[comparison-overlap]
            return False
        return "ensemble_id" in artifact or "accepted_records" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        rec = EnsembleRecord(
            ensemble_id=str(results.get("ensemble_id", f"ENS-{run_id}-BIOEMU1")),
            target_name=entity_id,
            modalities=["protein_monomer"],
            representation="backbone_only",
            source=EnsembleSourceSpec(
                model_id="MODEL-BIOEMU-V1",
                checkpoint_revision=str(results.get("checkpoint_revision", "bioemu-v1.0")),
                artifact_id=str(results.get("artifact_id", f"ART-{run_id}")),
            ),
            semantics=EnsembleSemanticsSpec(
                record_type="GENERATED_ENSEMBLE",
                temporal_order="NOT_ESTABLISHED",
                equilibrium_calibration="NOT_ESTABLISHED",
                experimental_support="NOT_ESTABLISHED",
            ),
            quality=EnsembleQualitySpec(
                total_records=int(results["total_records"]) if results.get("total_records") is not None else None,  # type: ignore[arg-type]
                accepted_records=int(results["accepted_records"]) if results.get("accepted_records") is not None else None,  # type: ignore[arg-type]
                rejected_records=int(results["rejected_records"]) if results.get("rejected_records") is not None else None,  # type: ignore[arg-type]
                exclusion_reasons=list(results.get("exclusion_reasons", ["steric_clash_or_chain_discontinuity"])),  # type: ignore[arg-type]
            ),
        )
        return [rec, audit_ensemble_artifact(rec).to_dict()]
