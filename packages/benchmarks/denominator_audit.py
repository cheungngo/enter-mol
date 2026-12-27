"""100% Partition Stratum Denominator & Benchmark Tensor Shape Auditor (Section 2.1 vA, vH, vM)."""
from __future__ import annotations

import math
from entermol.core.schemas.lifted import EpistemicInvariantError


def reconcile_strata_denominators(
    displayed_strata_counts: dict[str, int],
    declared_total: int,
) -> dict[str, object]:
    """Reconcile stratum counts against declared total (e.g. EMOL03vA: 215+1264+1336=2815 vs 3026 -> 211 unclassified)."""
    if declared_total <= 0 or any(v < 0 for v in displayed_strata_counts.values()):
        raise EpistemicInvariantError("Invalid negative or zero counts in reconcile_strata_denominators.")
    accounted = sum(displayed_strata_counts.values())
    if accounted > declared_total:
        raise EpistemicInvariantError(
            f"Displayed strata sum ({accounted}) exceeds declared total ({declared_total})."
        )
    unaccounted = declared_total - accounted
    complete_strata = dict(displayed_strata_counts)
    if unaccounted > 0:
        complete_strata["unclassified_or_missing"] = unaccounted

    fractions = {k: round(v / float(declared_total), 6) for k, v in complete_strata.items()}
    return {
        "declared_total": declared_total,
        "displayed_sum": accounted,
        "unaccounted_omitted_count": unaccounted,
        "unaccounted_fraction": round(unaccounted / float(declared_total), 6),
        "partition_complete_before_reconciliation": unaccounted == 0,
        "reconciled_strata_counts": complete_strata,
        "reconciled_strata_fractions": fractions,
    }


def verify_benchmark_tensor_shape(
    axis_sizes: dict[str, int],
    observed_row_count: int,
) -> dict[str, object]:
    """Verify explicit tensor dimensions match observed rows (catches EMOL03vH 12x30=360 vs 720 discrepancy)."""
    if not axis_sizes or any(v <= 0 for v in axis_sizes.values()) or observed_row_count <= 0:
        raise EpistemicInvariantError("Invalid tensor axis sizes or row count.")
    expected = math.prod(axis_sizes.values())
    return {
        "declared_axes": axis_sizes,
        "expected_cartesian_size": expected,
        "observed_row_count": observed_row_count,
        "exact_match": expected == observed_row_count,
        "unexplained_multiplier": round(observed_row_count / float(expected), 6),
    }
