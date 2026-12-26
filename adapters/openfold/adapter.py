"""OpenFold3 co-folding confidence & structure import adapter."""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus, Prediction


class OpenFold3Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": 'MODEL-OPENFOLD3',
            "name": 'OpenFold3',
            "license": 'Apache-2.0 (code & OpenBind-0 weights)',
            "training_cutoff": '2025-06-01',
            "has_builtin_affinity_head": False,
        }

    def capabilities(self) -> list[str]:
        return ["co_folding_pose_import", "confidence_import"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "iptm" in artifact or "plddt" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[Prediction]:
        preds: list[Prediction] = []
        version = str(results.get("model_version", "1.0.0"))
        if "iptm" in results:
            preds.append(
                Prediction(
                    id=f"PRED-{run_id}-OPENFOLD-IPTM",
                    entity_id=entity_id,
                    endpoint="structural_confidence_iptm",
                    value=float(results["iptm"]),  # type: ignore[arg-type]
                    unit="score_0_1",
                    model_id='MODEL-OPENFOLD3',
                    model_version=version,
                    run_id=run_id,
                    applicability_domain=ApplicabilityStatus.UNKNOWN,
                )
            )
        if "plddt" in results:
            preds.append(
                Prediction(
                    id=f"PRED-{run_id}-OPENFOLD-PLDDT",
                    entity_id=entity_id,
                    endpoint="structural_confidence_plddt",
                    value=float(results["plddt"]),  # type: ignore[arg-type]
                    unit="score_0_100",
                    model_id='MODEL-OPENFOLD3',
                    model_version=version,
                    run_id=run_id,
                    applicability_domain=ApplicabilityStatus.UNKNOWN,
                )
            )
        return preds
