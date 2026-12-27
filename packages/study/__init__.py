"""M35 (`enter_study`) — Preregistered exploratory vs confirmatory study design & TRACE protocol contract."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class ScientificStudyDesign:
    study_id: str
    mode: str  # "EXPLORATORY" | "CONFIRMATORY"
    primary_endpoint: str
    primary_loss: str
    alpha_threshold: float = 0.05
    falsification_eligible_for_top_reproducibility_grade: bool = True
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.mode not in ("EXPLORATORY", "CONFIRMATORY"):
            raise EpistemicInvariantError(f"Invalid study mode: {self.mode!r}")
        if not (0.0 < self.alpha_threshold <= 0.10) or self.bar_increment != 0:
            raise EpistemicInvariantError("Invalid alpha_threshold or non-zero bar_increment in ScientificStudyDesign.")
