"""Multi-Axis Leakage Audit, Temporal Eligibility, Common Temporal Evaluation Cohorts (EQ-0110),
and Eight Registered Benchmark Views (VIEW-001..VIEW-008) enforcing SEP-033..SEP-036."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


LeakageAxisState = Literal["CLEAR", "DETECTED", "POSSIBLE_OVERLAP", "UNKNOWN"]

BENCHMARK_VIEW_DESCRIPTIONS: dict[str, str] = {
    "VIEW-001": "All registered records",
    "VIEW-002": "Exact-duplicate-controlled",
    "VIEW-003": "Temporal post-cutoff",
    "VIEW-004": "Novel registered entity groups",
    "VIEW-005": "Novel registered scaffolds",
    "VIEW-006": "Common model-comparison cohort",
    "VIEW-007": "Independently reproduced observations",
    "VIEW-008": "Fully characterized provenance",
}


@dataclass(frozen=True)
class MultiAxisLeakageAudit:
    exact_record_overlap: LeakageAxisState = "UNKNOWN"
    temporal_overlap: LeakageAxisState = "UNKNOWN"
    molecular_scaffold_overlap: LeakageAxisState = "UNKNOWN"
    entity_family_overlap: LeakageAxisState = "UNKNOWN"
    source_dataset_overlap: LeakageAxisState = "UNKNOWN"
    benchmark_contamination: LeakageAxisState = "UNKNOWN"
    model_lineage_overlap: LeakageAxisState = "UNKNOWN"

    @property
    def overall_status(self) -> str:
        axes = (
            self.exact_record_overlap,
            self.temporal_overlap,
            self.molecular_scaffold_overlap,
            self.entity_family_overlap,
            self.source_dataset_overlap,
            self.benchmark_contamination,
            self.model_lineage_overlap,
        )
        if any(a == "DETECTED" for a in axes):
            if any(a == "UNKNOWN" for a in axes):
                return "PARTIALLY_CHARACTERIZED"
            return "OVERLAP_DETECTED"
        if all(a == "UNKNOWN" for a in axes):
            return "LEAKAGE_STATUS_UNKNOWN"
        if any(a in ("UNKNOWN", "POSSIBLE_OVERLAP") for a in axes):
            return "PARTIALLY_CHARACTERIZED"
        return "VERIFIED_CLEAR_ON_REGISTERED_AXES"

    def to_dict(self) -> dict[str, str]:
        return {
            "exact_record_overlap": self.exact_record_overlap,
            "temporal_overlap": self.temporal_overlap,
            "molecular_scaffold_overlap": self.molecular_scaffold_overlap,
            "entity_family_overlap": self.entity_family_overlap,
            "source_dataset_overlap": self.source_dataset_overlap,
            "benchmark_contamination": self.benchmark_contamination,
            "model_lineage_overlap": self.model_lineage_overlap,
            "overall_status": self.overall_status,
        }


def audit_training_manifest_leakage(
    training_manifest_supplied: bool,
    training_cutoff: str | None,
    record_release_dates: list[str | None],
    exact_overlap_detected: bool | None = None,
    scaffold_overlap_detected: bool | None = None,
    entity_family_overlap_detected: bool | None = None,
    shared_lineage_detected: bool | None = None,
) -> MultiAxisLeakageAudit:
    """SEP-034: A missing training manifest or unknown cutoff NEVER yields CLEAR / VERIFIED_NO_LEAKAGE."""
    if not training_manifest_supplied:
        temp_state: LeakageAxisState = "UNKNOWN"
        if training_cutoff is not None and record_release_dates and all(d is not None for d in record_release_dates):
            any_pre = any(str(d) <= training_cutoff for d in record_release_dates)
            temp_state = "POSSIBLE_OVERLAP" if any_pre else "CLEAR"
        return MultiAxisLeakageAudit(
            exact_record_overlap="UNKNOWN",
            temporal_overlap=temp_state,
            molecular_scaffold_overlap="UNKNOWN",
            entity_family_overlap="UNKNOWN",
            source_dataset_overlap="UNKNOWN",
            benchmark_contamination="UNKNOWN",
            model_lineage_overlap="DETECTED" if shared_lineage_detected else "UNKNOWN",
        )

    if training_cutoff is None or not record_release_dates or any(d is None for d in record_release_dates):
        t_axis: LeakageAxisState = "UNKNOWN"
    elif any(str(d) <= training_cutoff for d in record_release_dates):
        t_axis = "DETECTED"
    else:
        t_axis = "CLEAR"

    def _to_state(flag: bool | None) -> LeakageAxisState:
        if flag is None:
            return "UNKNOWN"
        return "DETECTED" if flag else "CLEAR"

    return MultiAxisLeakageAudit(
        exact_record_overlap=_to_state(exact_overlap_detected),
        temporal_overlap=t_axis,
        molecular_scaffold_overlap=_to_state(scaffold_overlap_detected),
        entity_family_overlap=_to_state(entity_family_overlap_detected),
        source_dataset_overlap="CLEAR" if exact_overlap_detected is False else "UNKNOWN",
        benchmark_contamination="CLEAR" if exact_overlap_detected is False else "UNKNOWN",
        model_lineage_overlap=_to_state(shared_lineage_detected),
    )


def evaluate_temporal_eligibility(record_public_date: str | None, model_training_cutoff: str | None) -> str:
    """Section 16.2 temporal eligibility L_time(i, M)."""
    if not record_public_date or not model_training_cutoff:
        return "UNKNOWN"
    if record_public_date <= model_training_cutoff:
        return "POSSIBLE_OVERLAP"
    return "POST_CUTOFF"


@dataclass(frozen=True)
class BenchmarkRecordMeta:
    record_id: str
    public_release_date: str | None
    is_exact_duplicate: bool = False
    is_novel_entity_group: bool = True
    is_novel_scaffold: bool = True
    independently_reproduced: bool = False
    provenance_complete: bool = True


def build_common_temporal_cohort(
    records: list[BenchmarkRecordMeta],
    model_cutoffs: dict[str, str | None],
) -> dict[str, object]:
    """EQ-0110: Multi-model fair comparison cohort T_common = max_j T_j, D_common = { x_i : T_i > T_common }."""
    per_model_cohorts: dict[str, list[str]] = {}
    unverified_models: list[str] = []

    for mid, cutoff in sorted(model_cutoffs.items()):
        if not cutoff:
            unverified_models.append(mid)
            per_model_cohorts[mid] = []
        else:
            per_model_cohorts[mid] = [
                r.record_id
                for r in records
                if evaluate_temporal_eligibility(r.public_release_date, cutoff) == "POST_CUTOFF"
            ]

    unverified_records = [r.record_id for r in records if not r.public_release_date]

    if unverified_models or not model_cutoffs:
        return {
            "status": "COMMON_COHORT_BLOCKED_UNKNOWN_CUTOFF",
            "common_cutoff": None,
            "unverified_models": unverified_models,
            "unverified_records": unverified_records,
            "model_specific_eligible_cohorts": per_model_cohorts,
            "common_comparison_cohort": [],
            "applicable_rules": ["SEP-033", "SEP-034"],
        }

    verified_cutoffs = [c for c in model_cutoffs.values() if c is not None]
    t_common = max(verified_cutoffs)
    common_ids = [
        r.record_id
        for r in records
        if evaluate_temporal_eligibility(r.public_release_date, t_common) == "POST_CUTOFF"
    ]
    return {
        "status": "COMMON_COHORT_ESTABLISHED",
        "common_cutoff": t_common,
        "unverified_models": [],
        "unverified_records": unverified_records,
        "model_specific_eligible_cohorts": per_model_cohorts,
        "common_comparison_cohort": common_ids,
        "common_sample_size": len(common_ids),
        "excluded_count": len(records) - len(common_ids),
        "applicable_rules": ["SEP-033", "SEP-034"],
    }


def materialize_benchmark_views(
    records: list[BenchmarkRecordMeta],
    model_cutoffs: dict[str, str | None],
    primary_model_cutoff: str | None = None,
) -> dict[str, dict[str, object]]:
    """Materialize VIEW-001..VIEW-008 with explicit sample size and exclusion accounting (Section 16.4)."""
    n_all = len(records)
    common_res = build_common_temporal_cohort(records, model_cutoffs)
    common_set = set(common_res["common_comparison_cohort"])  # type: ignore[arg-type]
    eff_cutoff = primary_model_cutoff or (common_res["common_cutoff"] if isinstance(common_res["common_cutoff"], str) else None)

    predicates = {
        "VIEW-001": lambda r: True,
        "VIEW-002": lambda r: not r.is_exact_duplicate,
        "VIEW-003": lambda r: evaluate_temporal_eligibility(r.public_release_date, eff_cutoff) == "POST_CUTOFF",
        "VIEW-004": lambda r: (not r.is_exact_duplicate) and r.is_novel_entity_group,
        "VIEW-005": lambda r: (not r.is_exact_duplicate) and r.is_novel_scaffold,
        "VIEW-006": lambda r: r.record_id in common_set,
        "VIEW-007": lambda r: r.independently_reproduced,
        "VIEW-008": lambda r: r.provenance_complete and (r.public_release_date is not None),
    }

    views: dict[str, dict[str, object]] = {}
    for vid, desc in BENCHMARK_VIEW_DESCRIPTIONS.items():
        included = [r.record_id for r in records if predicates[vid](r)]
        views[vid] = {
            "view_id": vid,
            "description": desc,
            "sample_size": len(included),
            "excluded_count": n_all - len(included),
            "total_registered": n_all,
            "record_ids": included,
        }
    return views
