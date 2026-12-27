"""Matched-Entity Overlap & Denominator Reconciliation across Biological Cohorts."""
from __future__ import annotations


def audit_matched_cohort_transfer(
    source_entities: set[str],
    destination_entities: set[str],
    missing_critical_targets: set[str] | None = None,
) -> dict[str, object]:
    shared = sorted(source_entities & destination_entities)
    missing_crit = sorted((missing_critical_targets or set()) - (source_entities & destination_entities))
    return {
        "n_source": len(source_entities),
        "n_destination": len(destination_entities),
        "n_matched": len(shared),
        "jaccard_overlap": round(len(shared) / float(max(len(source_entities | destination_entities), 1)), 6),
        "missing_critical_targets": missing_crit,
        "complete_critical_coverage": len(missing_crit) == 0,
        "applicable_rules": ["SEP-062"],
    }
