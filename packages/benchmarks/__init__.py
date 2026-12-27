"""Benchmark intelligence v0.2: observational fibre identifiability, multi-axis leakage audits,
temporal post-cutoff common cohorts, VIEW-001..VIEW-008, grouped paired bootstrap, and denominator checks."""

from entermol.benchmarks.metrics.fibre import FibreAuditReport, ObservationalFibreAuditor
from entermol.benchmarks.reports.card import BenchmarkEntry, build_multi_endpoint_benchmark_table
from entermol.benchmarks.reports.contextual_leaderboard import format_scoped_benchmark_leader_statement
from entermol.benchmarks.splits.cohorts import (
    BENCHMARK_VIEW_DESCRIPTIONS,
    BenchmarkRecordMeta,
    MultiAxisLeakageAudit,
    audit_training_manifest_leakage,
    build_common_temporal_cohort,
    evaluate_temporal_eligibility,
    materialize_benchmark_views,
)
from entermol.benchmarks.splits.leakage import DatasetLeakageReport, audit_dataset_leakage
from entermol.benchmarks.statistics.bootstrap import audit_benchmark_denominator, paired_bootstrap_delta
from entermol.benchmarks.statistics.grouped_bootstrap import (
    effective_sample_size_shared_lineage,
    grouped_paired_bootstrap,
    kendall_ranking_instability,
)

__all__ = [
    "BENCHMARK_VIEW_DESCRIPTIONS",
    "BenchmarkEntry",
    "BenchmarkRecordMeta",
    "DatasetLeakageReport",
    "FibreAuditReport",
    "MultiAxisLeakageAudit",
    "ObservationalFibreAuditor",
    "audit_benchmark_denominator",
    "audit_dataset_leakage",
    "audit_training_manifest_leakage",
    "build_common_temporal_cohort",
    "build_multi_endpoint_benchmark_table",
    "effective_sample_size_shared_lineage",
    "evaluate_temporal_eligibility",
    "format_scoped_benchmark_leader_statement",
    "grouped_paired_bootstrap",
    "kendall_ranking_instability",
    "materialize_benchmark_views",
    "paired_bootstrap_delta",
]
