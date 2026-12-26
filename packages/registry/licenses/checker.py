"""8-axis commercial deployment auditor across registered molecular models."""
from __future__ import annotations

from entermol.core.entities.models import ModelCard


def summarize_commercial_readiness(models: dict[str, ModelCard]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for mid, card in sorted(models.items()):
        lic = card.licensing
        rows.append(
            {
                "model_id": mid,
                "name": card.name,
                "version": card.version,
                "commercially_deployable": lic.commercially_deployable,
                "source_code": lic.source_code.value,
                "source_code_spdx": lic.source_code_spdx,
                "model_weights": lic.model_weights.value,
                "training_data": lic.training_data.value,
                "generated_outputs": lic.generated_outputs.value,
                "commercial_use": lic.commercial_use.value,
            }
        )
    return rows
