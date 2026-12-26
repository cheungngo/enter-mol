"""Enforces SEP-007 (`Generated explanation != Established mechanism`) on therapeutic foundation models."""
from __future__ import annotations

from entermol.core.entities.models import EvidenceClass


def separate_txgemma_outputs(
    endpoint: str,
    predict_score: float,
    chat_explanation: str | None = None,
    model_variant: str = "TxGemma-27B",
) -> dict[str, object]:
    return {
        "endpoint": endpoint,
        "quantitative_prediction": {
            "model": f"{model_variant}-Predict",
            "value": predict_score,
            "evidence_class": EvidenceClass.PREDICTED.value,
            "requires_domain_validation": True,
        },
        "conversational_rationale": (
            {
                "model": f"{model_variant}-Chat",
                "text": chat_explanation,
                "evidence_class": EvidenceClass.INFERRED.value,
                "established_biological_mechanism": False,
                "separation_rule": "SEP-007: Generated explanation != Established mechanism",
            }
            if chat_explanation
            else None
        ),
    }
