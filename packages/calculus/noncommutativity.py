"""Algorithm G — Enter Molecular Noncommutativity Audit (EMNA 2.0, `UPG-21`, Section 18, `SEP-079`, `SEP-088`).

Preserves full IEEE-754 float64 precision (no intermediate 8-decimal rounding), isolates deep-copied
execution states so mutating operations cannot cross-contaminate, separates Jensen nonlinearity from
censoring-threshold noncommutativity (`UPG-21`), and returns concrete counterexamples.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, TypeVar

from entermol.calculus.quotient_lattice import MolecularIdentityRecord, compute_policy_key
from entermol.core.schemas.lifted import EpistemicInvariantError

S = TypeVar("S")


def evaluate_operator_commutator(
    operation_a_name: str,
    operation_b_name: str,
    op_a: Callable[[S], S],
    op_b: Callable[[S], S],
    state: S,
    discrepancy_fn: Callable[[S, S], float],
    tolerance: float = 1e-9,
    equivalence_policy: str = "DECLARED_METRIC_TOLERANCE",
) -> dict[str, object]:
    """Pointwise workflow commutator [T_a, T_b]_d(state) = d(T_a(T_b(state)), T_b(T_a(state))) with isolated copies."""
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise EpistemicInvariantError("tolerance must be finite and >= 0.")
    state_for_ab = copy.deepcopy(state)
    state_for_ba = copy.deepcopy(state)
    ab = op_a(op_b(state_for_ab))
    ba = op_b(op_a(state_for_ba))
    disc = float(discrepancy_fn(ab, ba))
    if not math.isfinite(disc) or disc < 0.0:
        raise EpistemicInvariantError("discrepancy_fn must return a finite non-negative float.")
    commutes = disc <= tolerance
    return {
        "algorithm": "EMNA",
        "operation_a": operation_a_name,
        "operation_b": operation_b_name,
        "commutator_discrepancy": disc,
        "commutation_status": "COMMUTING" if commutes else "NONCOMMUTING",
        "pointwise_scope": "EVALUATED_INPUT_ONLY",
        "universal_commutation_proved": False,
        "equivalence_policy": equivalence_policy,
        "counterexample_witness": None if commutes else {"ab_output": ab, "ba_output": ba},
        "applicable_rules": [] if commutes else ["SEP-079", "SEP-133"],
    }


def audit_deduplicate_vs_split_noncommutativity(
    records: list[MolecularIdentityRecord],
    identity_policy: str = "parent",
    train_fraction: float = 0.8,
) -> dict[str, object]:
    """Compare (Deduplicate -> Split) vs (Split -> Deduplicate within each split)."""
    if len(records) < 4 or not (0.1 < train_fraction < 0.9):
        raise EpistemicInvariantError("Requires >= 4 records and train_fraction in (0.1, 0.9).")

    seen_global: set[str] = set()
    dedup_first: list[MolecularIdentityRecord] = []
    for r in records:
        k = compute_policy_key(r.raw_smiles, identity_policy)
        if k not in seen_global:
            seen_global.add(k)
            dedup_first.append(r)
    cut1 = max(1, int(round(train_fraction * len(dedup_first))))
    p1_train_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in dedup_first[:cut1]}
    p1_test_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in dedup_first[cut1:]}

    cut2 = max(1, int(round(train_fraction * len(records))))
    p2_train_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in records[:cut2]}
    p2_test_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in records[cut2:]}

    leaked_keys = sorted(p2_train_keys & p2_test_keys)
    sym_diff_test = sorted((p1_test_keys ^ p2_test_keys) | set(leaked_keys))
    changed = len(sym_diff_test)

    return {
        "algorithm": "EMNA",
        "operation_a": f"deduplicate({identity_policy})",
        "operation_b": "train_test_split",
        "commutation_status": "COMMUTING" if changed == 0 else "NONCOMMUTING",
        "changed_records": changed,
        "cross_split_leaked_identities_when_split_first": len(leaked_keys),
        "counterexample_keys": sym_diff_test[:10],
        "impact": {
            "train_test_membership": "affected" if changed > 0 else "unchanged",
            "benchmark_validity": "requires_review" if len(leaked_keys) > 0 else "clean",
        },
        "applicable_rules": ["SEP-079"] if changed > 0 else [],
    }


def audit_censor_clamp_vs_log_transform_noncommutativity(
    kd_nm_values: list[float],
    assay_ceiling_nm: float = 10000.0,
) -> dict[str, object]:
    """`UPG-21`: Separate pointwise clamp-vs-log commutation from nonlinear Jensen aggregation discrepancy!

    1. Pointwise element level: min(9 - log10(x), 9 - log10(C)) == 9 - log10(min(x, C)) commutes identically!
    2. Aggregation level: 9 - log10(mean(x)) != mean(9 - log10(x)) due to Jensen's inequality on -log10 even
       when ZERO records are censored, plus an additional censoring-clamp shift when max(x) > C.
    """
    if not kd_nm_values or any(v <= 0.0 or not math.isfinite(v) for v in kd_nm_values):
        raise EpistemicInvariantError("kd_nm_values must be finite and strictly positive.")
    if not math.isfinite(assay_ceiling_nm) or assay_ceiling_nm <= 0.0:
        raise EpistemicInvariantError("assay_ceiling_nm must be finite and > 0.")

    floor_pkd = 9.0 - math.log10(assay_ceiling_nm)
    # 1. Pure pointwise transformation order check (no aggregation)
    pointwise_diffs = [
        abs((9.0 - math.log10(min(v, assay_ceiling_nm))) - max(9.0 - math.log10(v), floor_pkd))
        for v in kd_nm_values
    ]
    max_pointwise_diff = max(pointwise_diffs)

    # 2. Uncensored Jensen aggregation discrepancy: f(mean(x)) vs mean(f(x))
    uncensored_pkd_of_mean = 9.0 - math.log10(sum(kd_nm_values) / float(len(kd_nm_values)))
    uncensored_mean_of_pkd = sum(9.0 - math.log10(v) for v in kd_nm_values) / float(len(kd_nm_values))
    jensen_only_gap = abs(uncensored_pkd_of_mean - uncensored_mean_of_pkd)

    # 3. Combined clamp + aggregation discrepancy
    clamped_nm = [min(v, assay_ceiling_nm) for v in kd_nm_values]
    pkd_after_nm_mean = 9.0 - math.log10(sum(clamped_nm) / float(len(clamped_nm)))
    clamped_pkd = [max(9.0 - math.log10(v), floor_pkd) for v in kd_nm_values]
    mean_pkd_first = sum(clamped_pkd) / float(len(clamped_pkd))
    diff = abs(pkd_after_nm_mean - mean_pkd_first)
    any_censored = any(v > assay_ceiling_nm for v in kd_nm_values)

    return {
        "algorithm": "EMNA",
        "operation_a": "censor_clamp_and_aggregate",
        "operation_b": "nonlinear_kd_to_pkd_transform",
        "commutator_discrepancy": diff,
        "pointwise_clamp_vs_log_discrepancy": max_pointwise_diff,
        "uncensored_jensen_aggregation_discrepancy": jensen_only_gap,
        "censoring_threshold_active": any_censored,
        "discrepancy_cause": (
            "JENSEN_NONLINEARITY_AND_CENSORING" if any_censored else ("JENSEN_NONLINEARITY_ONLY" if diff > 1e-12 else "NONE")
        ),
        "commutation_status": "COMMUTING" if diff <= 1e-9 else "NONCOMMUTING",
        "applicable_rules": ["SEP-079", "SEP-088"] if diff > 1e-9 else [],
    }
