"""Boltz-2 result import adapter enforcing strict separation between continuous log10(IC50/uM) and binary binder heads."""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus, Prediction


class Boltz2Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-BOLTZ-2",
            "name": "Boltz-2",
            "license": "MIT (code & weights)",
            "training_cutoff": "2023-06-01",
            "affinity_convention": "affinity_pred_value = log10(IC50 in uM); affinity_probability_binary in [0, 1]",
        }

    def capabilities(self) -> list[str]:
        return ["co_folding_pose_import", "dual_affinity_head_import", "confidence_import"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        if "affinity_probability_binary" in artifact:
            prob = float(artifact["affinity_probability_binary"])  # type: ignore[arg-type]
            if not (0.0 <= prob <= 1.0):
                return False
        return any(k in artifact for k in ("iptm", "affinity_pred_value", "affinity_probability_binary"))

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[Prediction]:
        preds: list[Prediction] = []
        version = str(results.get("model_version", "2.0.0"))
        domain = ApplicabilityStatus(str(results.get("applicability_domain", "UNKNOWN")))
        if "affinity_pred_value" in results:
            preds.append(
                Prediction(
                    id=f"PRED-{run_id}-BOLTZ-AFF",
                    entity_id=entity_id,
                    endpoint="binding_affinity_log10_ic50_um",
                    value=float(results["affinity_pred_value"]),  # type: ignore[arg-type]
                    unit="log10_uM",
                    model_id="MODEL-BOLTZ-2",
                    model_version=version,
                    run_id=run_id,
                    applicability_domain=domain,
                )
            )
        if "affinity_probability_binary" in results:
            preds.append(
                Prediction(
                    id=f"PRED-{run_id}-BOLTZ-PROB",
                    entity_id=entity_id,
                    endpoint="binding_probability_binary",
                    value=float(results["affinity_probability_binary"]),  # type: ignore[arg-type]
                    unit="probability",
                    model_id="MODEL-BOLTZ-2",
                    model_version=version,
                    run_id=run_id,
                    applicability_domain=domain,
                )
            )
        if "iptm" in results:
            preds.append(
                Prediction(
                    id=f"PRED-{run_id}-BOLTZ-IPTM",
                    entity_id=entity_id,
                    endpoint="structural_confidence_iptm",
                    value=float(results["iptm"]),  # type: ignore[arg-type]
                    unit="score_0_1",
                    model_id="MODEL-BOLTZ-2",
                    model_version=version,
                    run_id=run_id,
                    applicability_domain=domain,
                )
            )
        return preds
