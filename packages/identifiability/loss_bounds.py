"""SIE 2.0 Linear-Time Streaming Loss-Specific Identifiability Bounds (Sections 5.2 & 20).

Computes four distinct loss-matched empirical bounds over exact observational fibres F_phi(z):
  - B_inf: Worst-case minimax absolute-error bound max_z (max y - min y) / 2
  - B_2 / RMSE_min: Empirical squared-error bound sqrt( (1/n) sum_z sum_{i in F(z)} (y_i - y_bar_z)^2 )
  - B_1 / MAE_min: Empirical absolute-error bound (1/n) sum_z sum_{i in F(z)} |y_i - median(y_z)|
  - B_01: Categorical classification ambiguity bound (1/n) sum_z (n_z - max_c n_{z,c})

Enforces SEP-047 (worst-case != average loss) and SEP-048 (empirical sample bound != population bound).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from statistics import median
from typing import Hashable, Iterable

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass
class FibreStats:
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float = float("inf")
    maximum: float = float("-inf")
    values: list[float] = field(default_factory=list)

    def update(self, value: float) -> None:
        if not math.isfinite(value):
            raise EpistemicInvariantError(f"Non-finite observation in FibreStats.update: {value!r}")
        self.n += 1
        delta = value - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (value - self.mean)
        self.minimum = min(self.minimum, value)
        self.maximum = max(self.maximum, value)
        self.values.append(float(value))


def audit_fibres(records: Iterable[tuple[Hashable, float]]) -> dict[str, object]:
    """O(n) Welford streaming exact-fibre loss-bound auditor (Section 20 + B_1 MAE extension)."""
    fibres: dict[Hashable, FibreStats] = defaultdict(FibreStats)
    total = 0

    for key, value in records:
        if key is None:
            raise EpistemicInvariantError("Missing representation key (None) in audit_fibres.")
        fibres[key].update(float(value))
        total += 1

    if total == 0:
        raise EpistemicInvariantError("No comparable observations supplied to audit_fibres.")

    groups = list(fibres.values())
    collision_groups = [g for g in groups if g.n > 1]

    empirical_sse_bound = sum(g.m2 for g in groups)
    observed_rmse_bound = math.sqrt(max(0.0, empirical_sse_bound / total))

    empirical_sae_bound = 0.0
    for g in groups:
        if g.n > 1:
            med = median(g.values)
            empirical_sae_bound += sum(abs(v - med) for v in g.values)
    observed_mae_bound = empirical_sae_bound / total

    maximum_absolute_bound = max((g.maximum - g.minimum) / 2.0 for g in groups)
    singleton_frac = sum(1 for g in groups if g.n == 1) / len(groups)
    collision_obs_frac = sum(g.n for g in collision_groups) / total
    conflicting_count = sum(1 for g in collision_groups if g.maximum > g.minimum)

    note = (
        "All fibres are singletons in the observed sample; zero empirical collision bound does NOT imply out-of-sample predictability (SEP-048, SEP-049)."
        if len(collision_groups) == 0
        else "Loss-specific exact-fibre lower bounds apply strictly to the observed sample under fixed representation (SEP-047, SEP-048)."
    )

    return {
        "observations": total,
        "unique_fibres": len(groups),
        "collision_fibres": len(collision_groups),
        "conflicting_fibres": conflicting_count,
        "singleton_fraction": round(singleton_frac, 6),
        "collision_observation_fraction": round(collision_obs_frac, 6),
        "empirical_sse_bound": round(empirical_sse_bound, 6),
        "empirical_b2_squared_bound": round(empirical_sse_bound / total, 6),
        "empirical_rmse_lower_bound": round(observed_rmse_bound, 6),
        "empirical_mae_lower_bound": round(observed_mae_bound, 6),
        "empirical_minimax_absolute_bound": round(maximum_absolute_bound, 6),
        "population_guarantee": False,
        "certificate_scope": "OBSERVED_SAMPLE_EXACT_REPRESENTATION",
        "interpretation_note": note,
        "applicable_rules": ["SEP-046", "SEP-047", "SEP-048", "SEP-049"],
    }


def audit_categorical_fibres(records: Iterable[tuple[Hashable, Hashable]]) -> dict[str, object]:
    """Compute Section 5.2D categorical 0-1 classification ambiguity B_01(phi) = (1/n) sum_z (n_z - max_c n_{z,c})."""
    counts_by_fibre: dict[Hashable, Counter[Hashable]] = defaultdict(Counter)
    total = 0
    for key, label in records:
        if key is None or label is None:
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

    b01 = irreducible_errors / total
    return {
        "observations": total,
        "unique_fibres": len(counts_by_fibre),
        "collision_fibres": collision_fibres,
        "conflicting_fibres": conflicting_fibres,
        "irreducible_misclassifications": irreducible_errors,
        "empirical_01_error_lower_bound": round(b01, 6),
        "empirical_max_accuracy_ceiling": round(1.0 - b01, 6),
        "population_guarantee": False,
        "certificate_scope": "OBSERVED_SAMPLE_EXACT_REPRESENTATION",
    }
