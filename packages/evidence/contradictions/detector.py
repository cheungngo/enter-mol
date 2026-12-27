"""Host-aware detection of conflicting scientific claims across publications and independent benchmarks."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.entities.models import EvidenceClass, ScientificClaim
from entermol.core.scientific_host import ScientificHost, ScientificHostCompatibilityEngine


@dataclass(frozen=True)
class ContradictionReport:
    claim_a_id: str
    claim_b_id: str
    category: str  # "EXPLICIT_LINK" | "METRIC_DIVERGENCE" | "REPRODUCTION_FAILURE"
    dataset_id: str | None
    metric_name: str | None
    summary: str
    host_status: str = "COMPARABLE_OR_UNSPECIFIED"


class ContradictionDetector:
    """Detects explicit and quantitative contradictions while blocking false conflicts across incompatible hosts."""

    def __init__(self, hosts: dict[str, ScientificHost] | None = None) -> None:
        self._hosts = hosts or {}
        self._host_engine = ScientificHostCompatibilityEngine()

    def _hosts_comparable(self, ca: ScientificClaim, cb: ScientificClaim) -> tuple[bool, str]:
        if ca.host_id and cb.host_id and ca.host_id in self._hosts and cb.host_id in self._hosts:
            comp = self._host_engine.compare(self._hosts[ca.host_id], self._hosts[cb.host_id]).value
            return comp.directly_comparable, comp.decision.value
        return True, "COMPARABLE_OR_UNSPECIFIED"

    def detect(
        self,
        claims: list[ScientificClaim],
        relative_divergence_threshold: float = 0.20,
    ) -> list[ContradictionReport]:
        reports: list[ContradictionReport] = []
        seen_pairs: set[tuple[str, str]] = set()
        by_id = {c.id: c for c in claims}

        # 1. Explicit contradiction links recorded in registry
        for c in claims:
            for other_id in c.contradicting_evidence:
                if other_id in by_id:
                    pair = (min(c.id, other_id), max(c.id, other_id))
                    if pair not in seen_pairs:
                        other = by_id[other_id]
                        comparable, h_status = self._hosts_comparable(c, other)
                        if not comparable:
                            continue
                        seen_pairs.add(pair)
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
                                host_status=h_status,
                            )
                        )

        # 2. Quantitative metric divergence on matched (model_id, dataset_id, metric_name) & compatible hosts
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
                    comparable, h_status = self._hosts_comparable(ca, cb)
                    if not comparable:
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
                                host_status=h_status,
                            )
                        )
        return reports
