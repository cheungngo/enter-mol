"""BioEmu-2 (~500M all-atom multi-chain/ligand/nucleic-acid ensemble sampler, Oct 2026, MIT)
CPU-first artifact ingestion adapter enforcing SEP-011..SEP-015."""
from __future__ import annotations

from entermol.ensembles.records import (
    EnsembleQualitySpec,
    EnsembleRecord,
    EnsembleSemanticsSpec,
    EnsembleSourceSpec,
)
from entermol.ensembles.reports import audit_ensemble_artifact


class BioEmu2Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-BIOEMU-2",
            "name": "BioEmu-2",
            "parameters_approx": "500M",
            "release_date": "2026-10-19",
            "license": "MIT",
            "modalities": ["multi_chain_proteins", "bound_ligands", "nucleic_acids"],
            "upstream_inference_hardware": "Linux + NVIDIA GPU (tested >=80 GB A100); EnterMol runs CPU-first artifact audits",
            "raw_samples_boltzmann_calibrated": False,
        }

    def capabilities(self) -> list[str]:
        return ["all_atom_ensemble_artifact_import", "sample_semantics_audit", "survival_audit"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "ensemble_id" in artifact or "accepted_records" in artifact or "modalities" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        temporal = str(results.get("temporal_order", "NOT_ESTABLISHED"))
        if temporal not in ("NOT_ESTABLISHED", "TIME_LAGGED", "ESTABLISHED"):
            temporal = "NOT_ESTABLISHED"
        rec = EnsembleRecord(
            ensemble_id=str(results.get("ensemble_id", f"ENS-{run_id}-BIOEMU2")),
            target_name=entity_id,
            host_id=str(results["host_id"]) if results.get("host_id") else None,
            modalities=list(results.get("modalities", ["multi_chain_proteins", "bound_ligands"])),  # type: ignore[arg-type]
            representation="all_atom_cartesian",
            source=EnsembleSourceSpec(
                model_id="MODEL-BIOEMU-2",
                checkpoint_revision=str(results.get("checkpoint_revision", "bioemu2-2026-10")),
                artifact_id=str(results.get("artifact_id", f"ART-{run_id}")),
            ),
            semantics=EnsembleSemanticsSpec(
                record_type="GENERATED_ENSEMBLE",
                temporal_order=temporal,  # type: ignore[arg-type]
                equilibrium_calibration="NOT_ESTABLISHED",
                experimental_support="NOT_ESTABLISHED",
            ),
            quality=EnsembleQualitySpec(
                total_records=int(results["total_records"]) if results.get("total_records") is not None else None,  # type: ignore[arg-type]
                accepted_records=int(results["accepted_records"]) if results.get("accepted_records") is not None else None,  # type: ignore[arg-type]
                rejected_records=int(results["rejected_records"]) if results.get("rejected_records") is not None else None,  # type: ignore[arg-type]
                exclusion_reasons=list(results.get("exclusion_reasons", [])),  # type: ignore[arg-type]
            ),
        )
        return [rec, audit_ensemble_artifact(rec).to_dict()]
