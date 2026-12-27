"""Universal Atomistic Models & DFT Reference Evaluation package (Frontier 2, SEP-016..SEP-019)."""

from entermol.atomistic.comparability import (
    AtomisticComparabilityDecision,
    AtomisticComparabilityResult,
    check_atomistic_comparability,
)
from entermol.atomistic.domain_audit import (
    ATOMISTIC_DOMAINS,
    compare_atomistic_reports,
    summarize_atomistic_domains,
)
from entermol.atomistic.energy_metrics import compute_relative_energy_errors
from entermol.atomistic.force_metrics import compute_force_rmse
from entermol.atomistic.reference_sets import (
    AtomisticConventions,
    AtomisticEvaluationReport,
    AtomisticSystemObservation,
)

__all__ = [
    "ATOMISTIC_DOMAINS",
    "AtomisticComparabilityDecision",
    "AtomisticComparabilityResult",
    "AtomisticConventions",
    "AtomisticEvaluationReport",
    "AtomisticSystemObservation",
    "check_atomistic_comparability",
    "compare_atomistic_reports",
    "compute_force_rmse",
    "compute_relative_energy_errors",
    "summarize_atomistic_domains",
]
