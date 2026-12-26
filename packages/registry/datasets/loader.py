from __future__ import annotations

from pathlib import Path
import yaml

from entermol.core.entities.models import DatasetRecord
from entermol.core.schemas.lifted import EpistemicInvariantError


def load_datasets(datasets_dir: Path) -> dict[str, DatasetRecord]:
    out: dict[str, DatasetRecord] = {}
    if not datasets_dir.exists():
        return out
    for f in sorted(datasets_dir.glob("*.yaml")):
        raw = yaml.safe_load(f.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            rec = DatasetRecord.model_validate(item)
            if rec.id in out:
                raise EpistemicInvariantError(f"Registry ID collision on DatasetRecord {rec.id!r} in {f}")
            out[rec.id] = rec
    return out
