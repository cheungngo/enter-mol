"""Reproducibility tier classification keeping software determinism distinct from scientific truth (SEP-037)."""
from __future__ import annotations

from entermol.core.entities.models import ModelCard, ScientificClaim


def summarize_reproducibility_posture(
    model: ModelCard,
    claims: list[ScientificClaim],
) -> dict[str, object]:
    model_claims = [c for c in claims if c.model_id == model.id]
    reproduced_ids = [c.id for c in model_claims if c.independent_validation == "reproduced"]
    contradicted_ids = [c.id for c in model_claims if c.independent_validation == "contradicted"]
    pending_ids = [c.id for c in model_claims if c.independent_validation in ("pending", "unknown")]

    has_digest = bool(model.checkpoint_digest)
    has_cutoff = bool(model.training_cutoff)

    return {
        "model_id": model.id,
        "checkpoint_digest_registered": has_digest,
        "training_cutoff_registered": has_cutoff,
        "hardware_profile": model.hardware_profile,
        "independently_reproduced_claims": reproduced_ids,
        "contradicted_claims": contradicted_ids,
        "pending_or_author_only_claims": pending_ids,
        "note": "Computational determinism (SEP-037) never substitutes for independent experimental validation (SEP-008).",
    }
