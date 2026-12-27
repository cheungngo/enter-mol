"""Contextual Host- & Cohort-Scoped Benchmark Card refusing '#1 Best molecular model'."""
from __future__ import annotations


def format_scoped_benchmark_leader_statement(
    benchmark_id: str,
    dataset_revision: str,
    evaluation_cohort_view: str,
    metric_id: str,
    model_id: str,
    checkpoint_revision: str,
    observed_value: float,
    verification_status: str,
    remaining_leakage_uncertainty: str,
) -> dict[str, object]:
    return {
        "unqualified_global_rank": None,
        "policy": "EnterMol forbids unqualified '#1 Best molecular model' claims outside a declared host and cohort.",
        "scoped_observation": {
            "best_observed_model_id": model_id,
            "observed_value": observed_value,
            "benchmark": benchmark_id,
            "dataset_revision": dataset_revision,
            "evaluation_cohort": evaluation_cohort_view,
            "metric": metric_id,
            "model_checkpoint": checkpoint_revision,
            "verification": verification_status,
            "remaining_leakage_uncertainty": remaining_leakage_uncertainty,
        },
    }
