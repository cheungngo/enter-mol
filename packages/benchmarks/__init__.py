"""Benchmark intelligence: observational fibre identifiability, leakage audits, bootstrap CIs, and denominator checks."""

from entermol.benchmarks.metrics.fibre import FibreAuditReport, ObservationalFibreAuditor
from entermol.benchmarks.reports.card import BenchmarkEntry, build_multi_endpoint_benchmark_table
from entermol.benchmarks.splits.leakage import DatasetLeakageReport, audit_dataset_leakage
from entermol.benchmarks.statistics.bootstrap import audit_benchmark_denominator, paired_bootstrap_delta

__all__ = [
    "BenchmarkEntry",
    "DatasetLeakageReport",
    "FibreAuditReport",
    "ObservationalFibreAuditor",
    "audit_benchmark_denominator",
    "audit_dataset_leakage",
    "build_multi_endpoint_benchmark_table",
    "paired_bootstrap_delta",
]
