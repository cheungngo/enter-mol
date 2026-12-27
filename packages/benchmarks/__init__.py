"""Benchmark intelligence v0.4 (ENTER-MOL-Λ4): activity-cliff diagnostics & prospective firewall,
8-axis novelty profiles, 100% stratum denominator reconciliation, frozen split contracts,
generalization gap matrices, multi-axis leakage audits, VIEW-001..VIEW-015, and grouped bootstrap."""

from entermol.benchmarks.cliff_diagnostics import (
    FORBIDDEN_PROSPECTIVE_CLIFF_FEATURES,
    evaluate_activity_cliff_diagnostics,
    evaluate_cliff_candidate_vs_baseline,
    verify_prospective_cliff_firewall,
)
from entermol.benchmarks.denominator_audit import (
    reconcile_strata_denominators,
    verify_benchmark_tensor_shape,
)
from entermol.benchmarks.exposure_graph import EXTENDED_LAMBDA4_VIEWS
from entermol.benchmarks.generalization_matrix import (
    ViewCellEstimate,
    compute_generalization_gap_matrix,
)
from entermol.benchmarks.metrics.fibre import FibreAuditReport, ObservationalFibreAuditor
from entermol.benchmarks.novelty_profile import ALLOWED_EXPOSURE_STATES, NoveltyProfile
from entermol.benchmarks.reports.card import BenchmarkEntry, build_multi_endpoint_benchmark_table
from entermol.benchmarks.reports.contextual_leaderboard import format_scoped_benchmark_leader_statement
from entermol.benchmarks.split_contracts import FrozenSplitContract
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
    "ALLOWED_EXPOSURE_STATES",
    "BENCHMARK_VIEW_DESCRIPTIONS",
    "BenchmarkEntry",
    "BenchmarkRecordMeta",
    "DatasetLeakageReport",
    "EXTENDED_LAMBDA4_VIEWS",
    "FORBIDDEN_PROSPECTIVE_CLIFF_FEATURES",
    "FibreAuditReport",
    "FrozenSplitContract",
    "MultiAxisLeakageAudit",
    "NoveltyProfile",
    "ObservationalFibreAuditor",
    "ViewCellEstimate",
    "audit_benchmark_denominator",
    "audit_dataset_leakage",
    "audit_training_manifest_leakage",
    "build_common_temporal_cohort",
    "build_multi_endpoint_benchmark_table",
    "compute_generalization_gap_matrix",
    "effective_sample_size_shared_lineage",
    "evaluate_activity_cliff_diagnostics",
    "evaluate_cliff_candidate_vs_baseline",
    "evaluate_temporal_eligibility",
    "format_scoped_benchmark_leader_statement",
    "grouped_paired_bootstrap",
    "kendall_ranking_instability",
    "materialize_benchmark_views",
    "paired_bootstrap_delta",
    "reconcile_strata_denominators",
    "verify_benchmark_tensor_shape",
    "verify_prospective_cliff_firewall",
]
