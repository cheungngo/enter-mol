"""SIE 2.1 Loss-Specific Identifiability Bounds with Full Precision & Explicit Complexity Separation (`ALG-008`, `ALG-017`).

Separates constant-per-fibre streaming variance/extrema accumulation (`audit_fibres_streaming_l2_minimax`:
O(n) time, O(k) additional storage) from sorting-based exact median MAE calculation
(`audit_fibres_exact_median` / `audit_fibres`: O(n log n) worst-case time, O(n) value storage).

Retains full IEEE-754 floating-point precision in all returned computational fields (`SEP-088`),
providing `format_fibre_report_for_display()` strictly for human-readable presentation.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from statistics import median
from typing import Hashable, Iterable

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass
class StreamingFibreStats:
    """True O(1)-space per-fibre Welford & extrema accumulator (stores zero raw observation lists)."""

    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")

    def update(self, value: float) -> None:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise EpistemicInvariantError(f"Non-finite observation in StreamingFibreStats.update: {value!r}")
        self.n += 1
        delta = numeric - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (numeric - self.mean)
        if numeric < self.minimum:
            self.minimum = numeric
        if numeric > self.maximum:
            self.maximum = numeric


@dataclass
class FibreStats(StreamingFibreStats):
    """Full fibre accumulator storing per-fibre values (O(n) total space) for exact L1 median computation."""

    values: list[float] = field(default_factory=list)

    def update(self, value: float) -> None:
        super().update(value)
        self.values.append(float(value))


def audit_fibres_streaming_l2_minimax(records: Iterable[tuple[Hashable, float]]) -> dict[str, object]:
    """True O(n) time, O(k) memory streaming auditor for squared-error (B_2^2, RMSE) and minimax (B_inf) bounds."""
    fibres: dict[Hashable, StreamingFibreStats] = defaultdict(StreamingFibreStats)
    total = 0

    for key, value in records:
        if key is None or (isinstance(key, str) and key == ""):
            raise EpistemicInvariantError("Missing representation key in audit_fibres_streaming_l2_minimax (SEP-085).")
        fibres[key].update(float(value))
        total += 1

    if total == 0:
        raise EpistemicInvariantError("No comparable observations supplied to audit_fibres_streaming_l2_minimax.")

    groups = list(fibres.values())
    collision_groups = [g for g in groups if g.n > 1]
    empirical_sse_bound = sum(g.m2 for g in groups)
    empirical_b2_squared_bound = empirical_sse_bound / float(total)
    observed_rmse_bound = math.sqrt(max(0.0, empirical_b2_squared_bound))
    maximum_absolute_bound = max((g.maximum - g.minimum) / 2.0 for g in groups)
    singleton_frac = sum(1 for g in groups if g.n == 1) / float(len(groups))
    collision_obs_frac = sum(g.n for g in collision_groups) / float(total)
    conflicting_count = sum(1 for g in collision_groups if g.maximum > g.minimum)

    return {
        "observations": total,
        "unique_fibres": len(groups),
        "collision_fibres": len(collision_groups),
        "conflicting_fibres": conflicting_count,
        "singleton_fraction": singleton_frac,
        "collision_observation_fraction": collision_obs_frac,
        "empirical_sse_bound": empirical_sse_bound,
        "empirical_b2_squared_bound": empirical_b2_squared_bound,
        "empirical_rmse_lower_bound": observed_rmse_bound,
        "empirical_minimax_absolute_bound": maximum_absolute_bound,
        "time_complexity": "O(n)",
        "space_complexity": "O(k)",
        "streaming_constant_per_fibre": True,
        "population_guarantee": False,
        "certificate_scope": "OBSERVED_SAMPLE_EXACT_REPRESENTATION",
        "applicable_rules": ["SEP-046", "SEP-047", "SEP-048", "SEP-049", "SEP-088", "SEP-096"],
    }


def audit_fibres_exact_median(records: Iterable[tuple[Hashable, float]]) -> dict[str, object]:
    """O(sum_z n_z log n_z) time, O(n) storage exact L1 median + L2 + minimax fibre auditor."""
    fibres: dict[Hashable, FibreStats] = defaultdict(FibreStats)
    total = 0

    for key, value in records:
        if key is None or (isinstance(key, str) and key == ""):
            raise EpistemicInvariantError("Missing representation key in audit_fibres (SEP-085).")
        fibres[key].update(float(value))
        total += 1

    if total == 0:
        raise EpistemicInvariantError("No comparable observations supplied to audit_fibres.")

    groups = list(fibres.values())
    collision_groups = [g for g in groups if g.n > 1]

    empirical_sse_bound = sum(g.m2 for g in groups)
    empirical_b2_squared_bound = empirical_sse_bound / float(total)
    observed_rmse_bound = math.sqrt(max(0.0, empirical_b2_squared_bound))

    empirical_sae_bound = 0.0
    for g in groups:
        if g.n > 1:
            med = median(g.values)
            empirical_sae_bound += sum(abs(v - med) for v in g.values)
    observed_mae_bound = empirical_sae_bound / float(total)

    maximum_absolute_bound = max((g.maximum - g.minimum) / 2.0 for g in groups)
    singleton_frac = sum(1 for g in groups if g.n == 1) / float(len(groups))
    collision_obs_frac = sum(g.n for g in collision_groups) / float(total)
    conflicting_count = sum(1 for g in collision_groups if g.maximum > g.minimum)

    note = (
        "All fibres are singletons in the observed sample; zero empirical collision bound does NOT imply zero population uncertainty (SEP-048, SEP-049, SEP-096)."
        if len(collision_groups) == 0
        else "Loss-specific exact-fibre lower bounds apply strictly to the observed sample under fixed representation (SEP-047, SEP-048, SEP-088)."
    )

    return {
        "observations": total,
        "unique_fibres": len(groups),
        "collision_fibres": len(collision_groups),
        "conflicting_fibres": conflicting_count,
        "singleton_fraction": singleton_frac,
        "collision_observation_fraction": collision_obs_frac,
        "empirical_sse_bound": empirical_sse_bound,
        "empirical_b2_squared_bound": empirical_b2_squared_bound,
        "empirical_rmse_lower_bound": observed_rmse_bound,
        "empirical_mae_lower_bound": observed_mae_bound,
        "empirical_minimax_absolute_bound": maximum_absolute_bound,
        "time_complexity": "O(n log n)",
        "space_complexity": "O(n)",
        "streaming_constant_per_fibre": False,
        "population_guarantee": False,
        "certificate_scope": "OBSERVED_SAMPLE_EXACT_REPRESENTATION",
        "interpretation_note": note,
        "applicable_rules": ["SEP-046", "SEP-047", "SEP-048", "SEP-049", "SEP-088", "SEP-096"],
    }


def audit_fibres(records: Iterable[tuple[Hashable, float]]) -> dict[str, object]:
    """Combined full-precision L2 / L1 (exact sorting median, O(n) storage) / L_inf fibre auditor."""
    return audit_fibres_exact_median(records)


def audit_categorical_fibres(records: Iterable[tuple[Hashable, Hashable]]) -> dict[str, object]:
    """Full-precision categorical 0-1 classification ambiguity B_01(phi) = (1/n) sum_z (n_z - max_c n_{z,c})."""
    counts_by_fibre: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    total = 0
    for key, label in records:
        if key is None or label is None or (isinstance(key, str) and key == ""):
            raise EpistemicInvariantError("Missing representation key or categorical label in audit_categorical_fibres.")
        counts_by_fibre[key][label] += 1
        total += 1

    if total == 0:
        raise EpistemicInvariantError("No comparable categorical observations supplied.")

    irreducible_errors = 0
    conflicting_fibres = 0
    collision_fibres = 0
    for counter in counts_by_fibre.values():
        n_z = sum(counter.values())
        if n_z > 1:
            collision_fibres += 1
        maj = max(counter.values())
        if n_z > maj:
            conflicting_fibres += 1
            irreducible_errors += (n_z - maj)

    b01 = irreducible_errors / float(total)
    return {
        "observations": total,
        "unique_fibres": len(counts_by_fibre),
        "collision_fibres": collision_fibres,
        "conflicting_fibres": conflicting_fibres,
        "irreducible_misclassifications": irreducible_errors,
        "empirical_01_error_lower_bound": b01,
        "empirical_max_accuracy_ceiling": 1.0 - b01,
        "time_complexity": "O(n)",
        "space_complexity": "O(k * |C|)",
        "population_guarantee": False,
        "certificate_scope": "OBSERVED_SAMPLE_EXACT_REPRESENTATION",
        "applicable_rules": ["SEP-047", "SEP-048", "SEP-088", "SEP-096"],
    }


def format_fibre_report_for_display(report: dict[str, object], digits: int = 6) -> dict[str, object]:
    """Presentation-only formatter; never feed rounded display output back into calculations (`SEP-088`)."""
    formatted: dict[str, object] = {}
    for k, v in report.items():
        if isinstance(v, float):
            formatted[k] = round(v, digits)
        else:
            formatted[k] = v
    formatted["display_rounded"] = True
    return formatted
