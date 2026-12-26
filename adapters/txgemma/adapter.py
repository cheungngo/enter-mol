"""TxGemma adapter separating TxGemma-Predict quantitative predictions from TxGemma-Chat explanations."""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus, Prediction
from entermol.therapeutics.properties.txgemma_guard import separate_txgemma_outputs


class TxGemmaAdapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-TXGEMMA-27B",
            "name": "TxGemma (2B / 9B / 27B)",
            "training_corpus": "Therapeutics Data Commons (commercially licensed splits)",
            "separates_predict_from_chat": True,
        }

    def capabilities(self) -> list[str]:
        return ["tdc_property_prediction_import", "conversational_rationale_quarantine"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "endpoint" in artifact and "predict_score" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[object]:
        score = float(results["predict_score"])  # type: ignore[arg-type]
        is_prob = bool(results.get("is_probability", True))
        pred = Prediction(
            id=f"PRED-{run_id}-TXGEMMA",
            entity_id=entity_id,
            endpoint="admet_probability" if is_prob else "admet_regression",
            value=score,
            unit="probability" if is_prob else str(results.get("unit", "dimensionless")),
            model_id="MODEL-TXGEMMA-27B",
            model_version="1.0.0",
            run_id=run_id,
            applicability_domain=ApplicabilityStatus.UNKNOWN,
        )
        separated = separate_txgemma_outputs(
            endpoint=str(results["endpoint"]),
            predict_score=score,
            chat_explanation=str(results["chat_explanation"]) if results.get("chat_explanation") else None,
        )
        return [pred, separated]
