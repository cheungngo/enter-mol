"""All 12 Metamorphic Scientific Invariant Tests specified in Section 23.2 of ENTER-MOL-Λ4."""
from __future__ import annotations

import math
import numpy as np
import pytest

from entermol.calibration.group_conformal import evaluate_coverage_deficit_summary
from entermol.core.entities.models import EvidenceClass, ScientificClaim
from entermol.core.lifted_v2 import EvidenceState, LiftedV2, combine_lifted_v2
from entermol.core.measurement import (
    Observation,
    ObservationKind,
    convert_observation_units,
    transform_observation,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.robust_pareto import ParetoCandidate, evaluate_interval_pareto_frontier
from entermol.evidence.contradictions.detector import ContradictionDetector
from entermol.evidence.dependency_audit import audit_study_evidence_multiplication
from entermol.evidence.minimal_premises import extract_minimal_premises
from entermol.identifiability.loss_bounds import audit_fibres


# 1. Reorder input observations -> Same aggregate result
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_metamorphic_01_reorder_observations_invariance(seed: int) -> None:
    rng = np.random.default_rng(seed)
    base = [(f"F{i % 4}", float(5.0 + 0.7 * i)) for i in range(20)]
    perm = [base[idx] for idx in rng.permutation(len(base))]
    r1 = audit_fibres(base)
    r2 = audit_fibres(perm)
    assert r1["empirical_rmse_lower_bound"] == pytest.approx(r2["empirical_rmse_lower_bound"], abs=1e-7)
    assert r1["empirical_mae_lower_bound"] == pytest.approx(r2["empirical_mae_lower_bound"], abs=1e-7)
    assert r1["empirical_minimax_absolute_bound"] == pytest.approx(r2["empirical_minimax_absolute_bound"], abs=1e-7)


# 2. Reorder evidence sources -> Same eligibility result
def test_metamorphic_02_reorder_candidates_preserves_pareto_eligibility() -> None:
    cands = [
        ParetoCandidate("C1", {"a": (0.8, 0.9), "b": (0.7, 0.8)}),
        ParetoCandidate("C2", {"a": (0.5, 0.6), "b": (0.4, 0.5)}),
        ParetoCandidate("C3", {"a": (0.9, 1.0), "b": (0.9, 1.0)}, license_eligible=False),
    ]
    f1 = evaluate_interval_pareto_frontier(cands)
    f2 = evaluate_interval_pareto_frontier(list(reversed(cands)))
    assert f1["classifications"] == f2["classifications"]


# 3. Duplicate an evidence source -> No new independent replication
@pytest.mark.parametrize("dup_count", [2, 5, 10])
def test_metamorphic_03_duplicating_evidence_source_adds_zero_independent_replications(dup_count: int) -> None:
    studies = {f"Study_{i}": {"DATASET-OMOL25"} for i in range(dup_count)}
    rep = audit_study_evidence_multiplication(studies)
    assert rep["supporting_analyses"] == dup_count
    assert rep["distinct_dataset_families"] == 1
    assert rep["independent_replications"] == 0


# 4. Convert compatible units -> Equivalent normalized result
@pytest.mark.parametrize("kcal", [1.5, 5.0, 12.3])
def test_metamorphic_04_unit_conversion_roundtrip_equivalence(kcal: float) -> None:
    obs = Observation(ObservationKind.EXACT, kcal, kcal, "kcal/mol", "dG", "S", "C")
    in_kj = convert_observation_units(obs, "kJ/mol")
    back = convert_observation_units(in_kj, "kcal/mol")
    assert back.lower == pytest.approx(kcal, rel=1e-6)
    assert back.upper == pytest.approx(kcal, rel=1e-6)


# 5. Replace an observation with missing -> Not silently replaced with zero
def test_metamorphic_05_replacing_observation_with_missing_never_becomes_zero() -> None:
    a = LiftedV2(EvidenceState.OBSERVED, 8.2, "P1")
    b_obs = LiftedV2(EvidenceState.OBSERVED, 0.0, "P2")
    b_miss = LiftedV2(EvidenceState.MISSING, None, "P2", reason="assay_not_run")

    sum_zero = combine_lifted_v2(a, b_obs, lambda x, y: x + y)
    sum_miss = combine_lifted_v2(a, b_miss, lambda x, y: x + y)
    assert sum_zero.value == pytest.approx(8.2)
    assert sum_miss.state == EvidenceState.MISSING
    assert sum_miss.value is None
    with pytest.raises(EpistemicInvariantError):
        sum_miss.require_observed()


# 6. Reverse a monotonic measurement scale -> Correct inequality transformation
def test_metamorphic_06_reversing_monotonic_scale_flips_inequality_direction() -> None:
    obs_gt = Observation(ObservationKind.RIGHT_CENSORED, 10000.0, None, "nM", "Kd", "S", "C", lower_inclusive=False)
    pkd_lt = transform_observation(obs_gt, lambda x: 9.0 - math.log10(x), "decreasing", "pKd", "pKd")
    assert pkd_lt.kind == ObservationKind.LEFT_CENSORED
    assert pkd_lt.upper == pytest.approx(5.0)
    assert pkd_lt.upper_inclusive is False


# 7. Add a constant Pareto axis -> No change in deterministic dominance
@pytest.mark.parametrize("const_val", [0.0, 1.0, 42.0])
def test_metamorphic_07_adding_constant_pareto_axis_preserves_dominance(const_val: float) -> None:
    base = [
        ParetoCandidate("A", {"p": (0.8, 0.9), "s": (0.8, 0.9)}),
        ParetoCandidate("B", {"p": (0.5, 0.6), "s": (0.5, 0.6)}),
    ]
    with_const = [
        ParetoCandidate("A", {"p": (0.8, 0.9), "s": (0.8, 0.9), "tractability": (const_val, const_val)}),
        ParetoCandidate("B", {"p": (0.5, 0.6), "s": (0.5, 0.6), "tractability": (const_val, const_val)}),
    ]
    assert evaluate_interval_pareto_frontier(base)["classifications"] == evaluate_interval_pareto_frontier(with_const)["classifications"]


# 8. Apply positive affine normalization to an axis -> Same dominance relationships
@pytest.mark.parametrize("scale,shift", [(2.5, -1.0), (10.0, 5.0), (0.1, 100.0)])
def test_metamorphic_08_positive_affine_axis_transform_preserves_dominance(scale: float, shift: float) -> None:
    raw = [
        ParetoCandidate("X", {"a": (0.8, 0.9), "b": (0.7, 0.75)}),
        ParetoCandidate("Y", {"a": (0.5, 0.6), "b": (0.4, 0.50)}),
        ParetoCandidate("Z", {"a": (0.75, 0.85), "b": (0.72, 0.80)}),
    ]
    aff = [
        ParetoCandidate(
            c.candidate_id,
            {k: (scale * lo + shift, scale * hi + shift) for k, (lo, hi) in c.axis_intervals.items()},
        )
        for c in raw
    ]
    assert evaluate_interval_pareto_frontier(raw)["classifications"] == evaluate_interval_pareto_frontier(aff)["classifications"]


# 9. Refine a genuinely nested representation -> Non-increasing exact empirical squared-error bound
@pytest.mark.parametrize("seed", [10, 20, 30])
def test_metamorphic_09_nested_representation_refinement_never_increases_rmse_lower_bound(seed: int) -> None:
    rng = np.random.default_rng(seed)
    y = rng.normal(7.0, 1.4, size=30).tolist()
    coarse = [f"C{i // 6}" for i in range(30)]
    fine = [f"C{i // 6}_F{i // 2}" for i in range(30)]
    b_coarse = float(audit_fibres(list(zip(coarse, y)))["empirical_rmse_lower_bound"])  # type: ignore[arg-type]
    b_fine = float(audit_fibres(list(zip(fine, y)))["empirical_rmse_lower_bound"])  # type: ignore[arg-type]
    assert b_fine <= b_coarse + 1e-12


# 10. Remove a required premise -> Dependent conclusion becomes unsupported
def test_metamorphic_10_removing_required_premise_drops_entailment() -> None:
    req = {"PREM-HOST", "PREM-CUTOFF", "PREM-CALIBRATION"}
    entails = lambda s: req.issubset(s)
    res = extract_minimal_premises(sorted(req), entails)
    assert set(res["critical_single_points_of_failure"]) == req  # type: ignore[arg-type]
    for p in req:
        assert entails(frozenset(req - {p})) is False


# 11. Insert conflicting records -> Contradiction remains visible
def test_metamorphic_11_inserting_conflicting_claim_preserves_visible_contradiction() -> None:
    c1 = ScientificClaim(
        id="CL-POS",
        statement="Model M achieves pKd RMSE 0.45 on DATASET-TEST.",
        claim_type="benchmark",
        paper_id="PAPER-0001",
        location="Table 1",
        evidence_class=EvidenceClass.AUTHOR_REPORTED,
        model_id="MODEL-BOLTZ-2",
        dataset_id="DATASET-POSEBUSTERS",
        metric_name="rmse",
        metric_value=0.45,
        contradicting_evidence=["CL-NEG"],
    )
    c2 = ScientificClaim(
        id="CL-NEG",
        statement="Independent rerun finds pKd RMSE 0.92 on DATASET-TEST.",
        claim_type="benchmark",
        paper_id="PAPER-0002",
        location="Table 2",
        evidence_class=EvidenceClass.REPRODUCED,
        model_id="MODEL-BOLTZ-2",
        dataset_id="DATASET-POSEBUSTERS",
        metric_name="rmse",
        metric_value=0.92,
    )
    found = ContradictionDetector().detect([c1, c2])
    assert len(found) >= 1


# 12. Present an unsupported distribution -> No unconditional calibration guarantee
def test_metamorphic_12_shifted_distribution_refuses_unconditional_calibration_guarantee() -> None:
    rep = evaluate_coverage_deficit_summary(0.90, 0.91, under_shift=True)
    assert rep["formal_guarantee"] == "NOT_ESTABLISHED_UNDER_SHIFT"
