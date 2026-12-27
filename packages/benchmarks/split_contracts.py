"""Immutable Frozen Split Contracts preventing Split-Optimization Bias (Section 8.4)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.provenance.envelope import compute_sha256
from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class FrozenSplitContract:
    split_id: str
    version: str
    primary_evaluation_view: str
    study_mode: str  # "EXPLORATORY" | "CONFIRMATORY"
    train_ids: tuple[str, ...]
    calibration_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    assignment_sha256: str
    holdout_inspections: int = 0

    @classmethod
    def seal(
        cls,
        split_id: str,
        version: str,
        primary_evaluation_view: str,
        train_ids: list[str],
        calibration_ids: list[str],
        test_ids: list[str],
        study_mode: str = "CONFIRMATORY",
    ) -> FrozenSplitContract:
        if study_mode not in ("EXPLORATORY", "CONFIRMATORY"):
            raise EpistemicInvariantError(f"Invalid study_mode: {study_mode!r}")
        tr, ca, te = set(train_ids), set(calibration_ids), set(test_ids)
        if not tr or not ca or not te:
            raise EpistemicInvariantError("FrozenSplitContract requires non-empty train, calibration, and test partitions.")
        if (tr & ca) or (tr & te) or (ca & te):
            raise EpistemicInvariantError("FrozenSplitContract violation: overlapping partition IDs detected!")
        payload = {
            "split_id": split_id,
            "version": version,
            "train": sorted(tr),
            "calibration": sorted(ca),
            "test": sorted(te),
        }
        return cls(
            split_id=split_id,
            version=version,
            primary_evaluation_view=primary_evaluation_view,
            study_mode=study_mode,
            train_ids=tuple(sorted(tr)),
            calibration_ids=tuple(sorted(ca)),
            test_ids=tuple(sorted(te)),
            assignment_sha256=compute_sha256(payload),
            holdout_inspections=0,
        )

    def verify_confirmatory_eligibility(self) -> bool:
        if self.study_mode == "CONFIRMATORY" and self.holdout_inspections > 1:
            raise EpistemicInvariantError(
                f"Split optimization bias guard: confirmatory holdout {self.split_id} inspected {self.holdout_inspections} times."
            )
        return True
