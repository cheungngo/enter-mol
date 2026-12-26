from __future__ import annotations

from pathlib import Path
import yaml

from entermol.core.entities.models import ModelCard
from entermol.core.schemas.lifted import EpistemicInvariantError


def load_models(models_dir: Path) -> dict[str, ModelCard]:
    out: dict[str, ModelCard] = {}
    if not models_dir.exists():
        return out
    for f in sorted(models_dir.glob("*.yaml")):
        raw = yaml.safe_load(f.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            card = ModelCard.model_validate(item)
            if card.id in out:
                raise EpistemicInvariantError(f"Registry ID collision on ModelCard {card.id!r} in {f}")
            out[card.id] = card
    return out
