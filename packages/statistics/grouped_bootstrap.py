"""Cluster-aware paired bootstrap re-exported inside packages/statistics/."""
from entermol.benchmarks.statistics.grouped_bootstrap import (
    effective_sample_size_shared_lineage,
    grouped_paired_bootstrap,
    kendall_ranking_instability,
)

__all__ = [
    "effective_sample_size_shared_lineage",
    "grouped_paired_bootstrap",
    "kendall_ranking_instability",
]
