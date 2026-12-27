"""Algorithm G — Enter Molecular Noncommutativity Audit (EMNA, Section 18, `SEP-079`).

Computes the workflow commutator discrepancy [T_a, T_b]_d(x) = d(T_a(T_b(x)), T_b(T_a(x)))
for molecular preprocessing, deduplication/splitting, censoring/conversion, and hard-filtering pipelines.
"""
from __future__ import annotations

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
) -> dict[str, object]:
    """Generic workflow commutator [T_a, T_b]_d(state) = d(T_a(T_b(state)), T_b(T_a(state)))."""
    ab = op_a(op_b(state))
    ba = op_b(op_a(state))
    disc = float(discrepancy_fn(ab, ba))
    commutes = disc <= tolerance
    return {
        "algorithm": "EMNA",
        "operation_a": operation_a_name,
        "operation_b": operation_b_name,
        "commutator_discrepancy": round(disc, 8),
        "commutation_status": "COMMUTING" if commutes else "NONCOMMUTING",
        "applicable_rules": [] if commutes else ["SEP-079"],
    }


def audit_deduplicate_vs_split_noncommutativity(
    records: list[MolecularIdentityRecord],
    identity_policy: str = "parent",
    train_fraction: float = 0.8,
) -> dict[str, object]:
    """Compare (Deduplicate -> Split) vs (Split -> Deduplicate within each split)."""
    if len(records) < 4 or not (0.1 < train_fraction < 0.9):
        raise EpistemicInvariantError("Requires >= 4 records and train_fraction in (0.1, 0.9).")

    # Path 1: Deduplicate globally under identity_policy, then deterministic index split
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

    # Path 2: Split raw table first, then deduplicate separately inside train and test
    cut2 = max(1, int(round(train_fraction * len(records))))
    p2_train_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in records[:cut2]}
    p2_test_keys = {compute_policy_key(r.raw_smiles, identity_policy) for r in records[cut2:]}

    leaked_keys = p2_train_keys & p2_test_keys
    sym_diff_test = (p1_test_keys ^ p2_test_keys) | leaked_keys
    changed = len(sym_diff_test)

    return {
        "algorithm": "EMNA",
        "operation_a": f"deduplicate({identity_policy})",
        "operation_b": "train_test_split",
        "commutation_status": "COMMUTING" if changed == 0 else "NONCOMMUTING",
        "changed_records": changed,
        "cross_split_leaked_identities_when_split_first": len(leaked_keys),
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
    """Compare clamping at detection limit vs log-potency summary mean (Jensen + censoring noncommutativity)."""
    if not kd_nm_values or any(v <= 0.0 for v in kd_nm_values):
        raise EpistemicInvariantError("kd_nm_values must be positive.")
    # Order A: Clamp in nM, take mean nM, convert mean nM to pKd
    clamped_nm = [min(v, assay_ceiling_nm) for v in kd_nm_values]
    pkd_after_nm_mean = 9.0 - math.log10(sum(clamped_nm) / float(len(clamped_nm)))
    # Order B: Convert each to pKd, clamp at floor pKd, take mean pKd
    floor_pkd = 9.0 - math.log10(assay_ceiling_nm)
    clamped_pkd = [max(9.0 - math.log10(v), floor_pkd) for v in kd_nm_values]
    mean_pkd_first = sum(clamped_pkd) / float(len(clamped_pkd))
    diff = abs(pkd_after_nm_mean - mean_pkd_first)
    return {
        "algorithm": "EMNA",
        "operation_a": "censor_clamp_and_aggregate",
        "operation_b": "nonlinear_kd_to_pkd_transform",
        "commutator_discrepancy": round(diff, 8),
        "commutation_status": "COMMUTING" if diff <= 1e-9 else "NONCOMMUTING",
        "applicable_rules": ["SEP-079"] if diff > 1e-9 else [],
    }
