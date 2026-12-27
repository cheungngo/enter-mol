"""Evidence Acquisition & Cost-Adjusted Value of Information VOI_c(e) (Algorithm 12, Section 16, SEP-068)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class CandidateEvidenceSource:
    source_id: str
    description: str
    target_bottleneck: str
    expected_loss_before: float
    expected_loss_after: float
    acquisition_cost: float
    shared_lineage_redundancy: float = 0.0  # in [0, 1]; 1.0 = exact duplicate of existing dataset


def rank_evidence_acquisition_candidates(
    candidates: list[CandidateEvidenceSource],
    cost_epsilon: float = 1e-6,
) -> list[dict[str, object]]:
    """Rank proposed public evidence additions by lineage-discounted uncertainty reduction per unit cost."""
    if not candidates or cost_epsilon <= 0.0:
        raise EpistemicInvariantError("Requires non-empty candidates and positive cost_epsilon.")

    scored: list[dict[str, object]] = []
    for c in candidates:
        if c.acquisition_cost < 0.0 or not (0.0 <= c.shared_lineage_redundancy <= 1.0):
            raise EpistemicInvariantError(f"Invalid cost or redundancy on candidate {c.source_id!r}.")
        raw_voi = max(0.0, c.expected_loss_before - c.expected_loss_after)
        independent_voi = raw_voi * (1.0 - c.shared_lineage_redundancy)
        voi_c = independent_voi / (c.acquisition_cost + cost_epsilon)
        scored.append(
            {
                "source_id": c.source_id,
                "description": c.description,
                "target_bottleneck": c.target_bottleneck,
                "raw_expected_voi": round(raw_voi, 6),
                "shared_lineage_redundancy": round(c.shared_lineage_redundancy, 6),
                "lineage_adjusted_voi": round(independent_voi, 6),
                "acquisition_cost": round(c.acquisition_cost, 6),
                "cost_adjusted_voi": round(voi_c, 6),
                "is_observed_gain": False,
                "applicable_rules": ["SEP-061", "SEP-068"],
            }
        )

    scored.sort(key=lambda r: float(r["cost_adjusted_voi"]), reverse=True)  # type: ignore[arg-type]
    return scored
