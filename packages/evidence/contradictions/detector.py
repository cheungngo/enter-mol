"""Automated detection of conflicting scientific claims across publications and independent benchmarks."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.entities.models import EvidenceClass, ScientificClaim


@dataclass(frozen=True)
class ContradictionReport:
    claim_a_id: str
    claim_b_id: str
    category: str  # "EXPLICIT_LINK" | "METRIC_DIVERGENCE" | "REPRODUCTION_FAILURE"
    dataset_id: str | None
    metric_name: str | None
    summary: str


class ContradictionDetector:
    """Detects explicit and quantitative contradictions without overwriting either registered claim."""

    def detect(self, claims: list[ScientificClaim], relative_divergence_threshold: float = 0.20) -> list[ContradictionReport]:
        reports: list[ContradictionReport] = []
        seen_pairs: set[tuple[str, str]] = set()
        by_id = {c.id: c for c in claims}

        # 1. Explicit contradiction links recorded in registry
        for c in claims:
            for other_id in c.contradicting_evidence:
                if other_id in by_id:
                    pair = (min(c.id, other_id), max(c.id, other_id))
                    if pair not in seen_pairs:
                        seen_pairs.add(pair)
                        other = by_id[other_id]
                        reports.append(
                            ContradictionReport(
                                claim_a_id=pair[0],
                                claim_b_id=pair[1],
                                category="EXPLICIT_LINK",
                                dataset_id=c.dataset_id or other.dataset_id,
                                metric_name=c.metric_name or other.metric_name,
                                summary=(
                                    f"Registered contradiction between {c.id} ({c.paper_id}) and "
                                    f"{other.id} ({other.paper_id})."
                                ),
                            )
                        )

        # 2. Quantitative metric divergence on matched (model_id, dataset_id, metric_name)
        for i, ca in enumerate(claims):
            for cb in claims[i + 1 :]:
                if (
                    ca.model_id
                    and ca.model_id == cb.model_id
                    and ca.dataset_id
                    and ca.dataset_id == cb.dataset_id
                    and ca.metric_name
                    and ca.metric_name == cb.metric_name
                    and ca.metric_value is not None
                    and cb.metric_value is not None
                ):
                    pair = (min(ca.id, cb.id), max(ca.id, cb.id))
                    if pair in seen_pairs:
                        continue
                    denom = max(abs(ca.metric_value), abs(cb.metric_value), 1e-9)
                    rel_diff = abs(ca.metric_value - cb.metric_value) / denom
                    if rel_diff >= relative_divergence_threshold:
                        seen_pairs.add(pair)
                        cat = (
                            "REPRODUCTION_FAILURE"
                            if {ca.evidence_class, cb.evidence_class}
                            == {EvidenceClass.AUTHOR_REPORTED, EvidenceClass.REPRODUCED}
                            or cb.independent_validation == "contradicted"
                            or ca.independent_validation == "contradicted"
                            else "METRIC_DIVERGENCE"
                        )
                        reports.append(
                            ContradictionReport(
                                claim_a_id=pair[0],
                                claim_b_id=pair[1],
                                category=cat,
                                dataset_id=ca.dataset_id,
                                metric_name=ca.metric_name,
                                summary=(
                                    f"Divergence ({rel_diff:.1%}) on {ca.model_id} / {ca.dataset_id} / {ca.metric_name}: "
                                    f"{ca.id}={ca.metric_value} vs {cb.id}={cb.metric_value}."
                                ),
                            )
                        )
        return reports
