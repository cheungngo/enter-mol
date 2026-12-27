"""Comprehensive scientific tests for Enter Molecular Calculus (`EMC-I`..`EMC-XII`),
Enter Calculus principles (`Math01-A`..`Math03-D`), executable `EMC-*` formulas, and flagship `TRACE`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from entermol.calculus import (
    BUILT_IN_COUNTEREXAMPLES,
    EMRL_CANONICAL_RUNGS,
    ENTER_CALCULUS_PRINCIPLES_CROSSWALK,
    CandidateAnalysisTask,
    MolecularIdentityRecord,
    ObservationStage,
    PremiseCheckItem,
    TRACE,
    allocate_scientific_resources,
    audit_censor_clamp_vs_log_transform_noncommutativity,
    audit_deduplicate_vs_split_noncommutativity,
    audit_information_bottleneck,
    audit_observation_channel,
    audit_scalar_invariance,
    audit_so3_force_equivariance,
    build_molecular_quotient_lattice,
    challenge_universal_statement,
    compute_policy_key,
    compute_recoverability_deficit,
    discrete_tv_ambiguity_bound,
    empirical_binary_01_bound,
    empirical_l1_bound,
    empirical_sample_ambiguity_bound,
    empirical_squared_bound,
    evaluate_closure_deficit,
    evaluate_executable_formula,
    evaluate_operator_commutator,
    evaluate_resolution_ladder,
    find_counterexamples,
    minimize_counterexample,
    optimal_empirical_recovery_risk,
    resolve_executable_formula,
    verify_all_executable_formulas,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.registry.publications.loader import ScientificRegistry


@pytest.mark.parametrize(
    "math_id",
    ["Math01-A", "Math01-B", "Math02-A", "Math02-B", "Math02-C", "Math03-A", "Math03-D"],
)
def test_enter_calculus_principles_crosswalk_complete(math_id: str) -> None:
    assert math_id in ENTER_CALCULUS_PRINCIPLES_CROSSWALK
    entry = ENTER_CALCULUS_PRINCIPLES_CROSSWALK[math_id]
    assert len(entry["principle"]) > 10
    assert len(entry["emc_algorithm"]) > 3


@pytest.mark.parametrize("loss_kind", ["squared_error", "absolute_error", "zero_one_error"])
def test_emoc_observation_channel_monotonicity(loss_kind: str) -> None:
    targets = [8.4, 5.2, 5.0, 7.9] if loss_kind != "zero_one_error" else [1, 0, 0, 1]
    stages = [
        ObservationStage("exact_chiral", "3D stereochemical identity", ("R_OH", "S_OH", "EtPh", "PrPh")),
        ObservationStage("achiral_2d", "2D connectivity fingerprint", ("OH_Ph", "OH_Ph", "EtPh", "PrPh")),
        ObservationStage("coarse_class", "Aromatic class", ("AROM", "AROM", "AROM", "AROM")),
    ]
    rep = audit_observation_channel(stages, targets, loss=loss_kind)
    risks = [float(s["optimal_empirical_risk"]) for s in rep["stages"]]
    assert risks[0] <= risks[1] + 1e-12
    assert risks[1] <= risks[2] + 1e-12
    assert rep["compression_monotonicity_verified"] is True


def test_emoc_empty_or_mismatched_raises_epistemic_error() -> None:
    with pytest.raises(EpistemicInvariantError):
        optimal_empirical_recovery_risk([], [], loss="squared_error")


@pytest.mark.parametrize(
    "policy",
    ["exact", "stereochemical", "tautomer", "parent", "connectivity", "representation"],
)
def test_mql_policy_keys_and_partial_order_lattice(policy: str) -> None:
    k1 = compute_policy_key("C[C@H](O)c1ccccc1.Cl", policy)
    k2 = compute_policy_key("C[C@@H](O)c1ccccc1", policy)
    assert isinstance(k1, str) and len(k1) > 0
    if policy == "connectivity":
        assert k1 == k2


def test_mql_detects_cross_split_parent_leakage_and_conflict() -> None:
    recs = [
        MolecularIdentityRecord("M1", "C[C@H](O)c1ccccc1.Cl", 8.5, split="train"),
        MolecularIdentityRecord("M2", "C[C@H](O)c1ccccc1", 8.4, split="test"),
        MolecularIdentityRecord("M3", "C[C@@H](O)c1ccccc1", 5.1, split="test"),
    ]
    lat = build_molecular_quotient_lattice(recs)
    assert lat["policies"]["parent"]["cross_split_leakage_classes"] >= 1
    assert lat["policies"]["connectivity"]["conflicting_measurement_classes"] >= 1
    assert lat["destructive_merge_performed"] is False


def test_mrd_pythagorean_recoverability_deficit_and_non_nested_rejection() -> None:
    fine = ["R_enantiomer", "S_enantiomer", "achiral_1", "achiral_2"]
    coarse = ["achiral_pair", "achiral_pair", "achiral_1", "achiral_2"]
    y = [8.4, 5.0, 4.8, 6.2]
    rep = compute_recoverability_deficit(fine, coarse, y, fitted_mse_x=0.35, fitted_mse_o=1.80)
    assert rep["nested_information_verified"] is True
    assert float(rep["empirical_recoverability_deficit"]) > 1.0

    non_nested = compute_recoverability_deficit(["A", "A", "B"], ["X", "Y", "Y"], [1.0, 2.0, 3.0])
    assert non_nested["nested_information_verified"] is False
    assert non_nested["pythagorean_identity_holds"] is None
    assert non_nested["empirical_recoverability_deficit"] is None


def test_emrl_9_rung_resolution_ladder() -> None:
    assert len(EMRL_CANONICAL_RUNGS) == 9
    assert EMRL_CANONICAL_RUNGS[0][0] == "R0"
    assert EMRL_CANONICAL_RUNGS[-1][0] == "R8"
    rung_keys = {
        "R0": ["C8H10O", "C8H10O", "C8H10"],
        "R2": ["FP_OH", "FP_OH", "FP_ET"],
        "R3": ["R_OH", "S_OH", "FP_ET"],
    }
    costs = {"R0": 1.0, "R2": 2.0, "R3": 4.0}
    lad = evaluate_resolution_ladder(rung_keys, [8.4, 5.0, 4.9], cumulative_costs=costs)
    assert len(lad["steps"]) == 2
    assert float(lad["rung_risks"]["R3"]) == 0.0


def test_emab_tv_and_hellinger_minimax_bounds() -> None:
    same = discrete_tv_ambiguity_bound([0.5, 0.5], [0.5, 0.5], m_replicates=3)
    assert abs(float(same["single_observation_min_bayes_error"]) - 0.5) < 1e-9
    disjoint = discrete_tv_ambiguity_bound([1.0, 0.0], [0.0, 1.0], m_replicates=1)
    assert abs(float(disjoint["single_observation_min_bayes_error"]) - 0.0) < 1e-9
    emp = empirical_sample_ambiguity_bound([0.1, 0.2, 0.15, 0.3], [2.1, 2.3, 2.4, 2.2], n_bins=4)
    assert float(emp["estimated_tv"]) > 0.5
    assert emp["distribution_estimated"] is True


def test_emit_scalar_invariance_and_math01a_so3_force_separation() -> None:
    sc_ok = audit_scalar_invariance("desalt", ["CCO", "CCC"], lambda s: s + ".Cl", lambda s: float(len(s.split(".")[0])))
    assert sc_ok["invariant_verified"] is True
    sc_bad = audit_scalar_invariance("raw_len", ["CCO"], lambda s: s + ".Cl", lambda s: float(len(s)))
    assert sc_bad["invariant_verified"] is False

    theta = 0.9
    rot = np.array([[np.cos(theta), -np.sin(theta), 0.0], [np.sin(theta), np.cos(theta), 0.0], [0.0, 0.0, 1.0]])
    coords = [np.array([[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [-0.5, 1.1, 0.3]])]
    sep = audit_so3_force_equivariance(
        coords,
        rot,
        energy_fn=lambda x: float(np.sum((x - np.mean(x, axis=0)) ** 2)),
        force_fn=lambda x: np.ones_like(x),
    )
    assert sep["energy_invariant"] is True
    assert sep["force_equivariant"] is False
    assert sep["math01a_separation_demonstrated"] is True

    with pytest.raises(EpistemicInvariantError):
        audit_so3_force_equivariance(coords, np.diag([1.0, 1.0, -1.0]), lambda x: 0.0, lambda x: x)


def test_emna_operator_commutator_and_pipeline_noncommutativity() -> None:
    comm = evaluate_operator_commutator(
        "clamp_1",
        "shift_plus_2",
        op_a=lambda xs: [max(1.0, v) for v in xs],
        op_b=lambda xs: [v + 2.0 for v in xs],
        state=[-3.0, 0.5, 4.0],
        discrepancy_fn=lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)))),
    )
    assert comm["commutation_status"] == "NONCOMMUTING"

    recs = [
        MolecularIdentityRecord("A1", "CCO", 5.0),
        MolecularIdentityRecord("A2", "CCCO", 5.5),
        MolecularIdentityRecord("A3", "CCO.Cl", 5.1),
        MolecularIdentityRecord("A4", "CCCCO", 6.0),
    ]
    dedup = audit_deduplicate_vs_split_noncommutativity(recs, identity_policy="parent", train_fraction=0.5)
    assert dedup["commutation_status"] == "NONCOMMUTING"
    assert "SEP-079" in dedup["applicable_rules"]

    cens = audit_censor_clamp_vs_log_transform_noncommutativity([10.0, 100.0, 25000.0], assay_ceiling_nm=10000.0)
    assert cens["commutation_status"] == "NONCOMMUTING"


def test_emiba_bottleneck_and_emra_budget_allocation() -> None:
    stages = {
        "Z1_chiral": [float(i) for i in range(1, 15)],
        "Z2_achiral": [float(i // 2) for i in range(1, 15)],
        "Z3_coarse": [float(i // 5) for i in range(1, 15)],
    }
    ib = audit_information_bottleneck(stages, [5.0 + 0.3 * (i % 4) + 0.15 * i for i in range(14)], n_bins=4, seed=7)
    assert "transitions" in ib or "stages" in str(ib)

    tasks = [
        CandidateAnalysisTask("T-SHIFT-CAL", 2.0, 100.0, 0.40, frozenset({"calibration", "shift"}), 1.0),
        CandidateAnalysisTask("T-REDUNDANT-CAL", 2.0, 100.0, 0.38, frozenset({"calibration", "shift"}), 0.2),
        CandidateAnalysisTask("T-ORTHO-ASSAY", 2.5, 150.0, 0.36, frozenset({"assay_bridge"}), 1.0),
    ]
    alloc = allocate_scientific_resources(tasks, cpu_budget_hours=4.6, redundancy_discount=0.15)
    assert "T-SHIFT-CAL" in alloc["selected_task_ids"]
    assert "T-ORTHO-ASSAY" in alloc["selected_task_ids"]
    assert "T-REDUNDANT-CAL" not in alloc["selected_task_ids"]


@pytest.mark.parametrize("witness", list(BUILT_IN_COUNTEREXAMPLES), ids=[w.witness_id for w in BUILT_IN_COUNTEREXAMPLES])
def test_all_7_registered_counterexamples_refute_universal_claims(witness) -> None:
    assert witness.witness_id.startswith("CE-")
    assert witness.applicable_rule.startswith("SEP-")
    matched = challenge_universal_statement(witness.target_claim_pattern)
    assert any(m["witness_id"] == witness.witness_id for m in matched)


def test_emcd_strict_closure_vs_deficit_and_emce_delta_debugging() -> None:
    premises = [PremiseCheckItem(f"P{i}", "verified") for i in range(9)] + [
        PremiseCheckItem("P9", "missing", weight=0.1)
    ]
    rep = evaluate_closure_deficit("CLAIM-NEAR-COMPLETE", premises)
    assert rep["completion_fraction"] == 0.9
    assert rep["closed"] is False
    assert "SEP-080" in rep["applicable_rules"]

    found = find_counterexamples(
        [{"id": f"R{i}", "sim": 0.95, "dy": 0.2} for i in range(5)] + [{"id": "CLIFF-X", "sim": 0.96, "dy": 2.8}],
        in_domain_fn=lambda r: float(r["sim"]) >= 0.9,
        predicate_fn=lambda r: float(r["dy"]) <= 1.0,
    )
    assert found["counterexample_count"] == 1
    assert found["counterexamples"][0]["id"] == "CLIFF-X"

    minimal = minimize_counterexample(
        ["1", "2", "3", "4", "5", "99"],
        still_fails_fn=lambda subset: "99" in subset and "2" in subset,
    )
    assert set(minimal) == {"2", "99"}


def test_flagship_trace_fluent_pipeline_and_export(tmp_path: Path) -> None:
    obs = [
        {"id": "1", "smiles": "C[C@H](O)c1ccccc1", "rep_key": "ACHIRAL_1", "y": 8.4, "split": "train"},
        {"id": "2", "smiles": "C[C@@H](O)c1ccccc1", "rep_key": "ACHIRAL_1", "y": 5.0, "split": "test"},
        {"id": "3", "smiles": "CCc1ccccc1", "rep_key": "ACHIRAL_2", "y": 4.9, "split": "train"},
    ]
    out_file = tmp_path / "trace_certificate.json"
    report = (
        TRACE.problem(
            endpoint="pKi_CHEMBL204",
            host="HOST-BIOCHEM-HUMAN-PKI",
            observations=obs,
            representation="REP-R2",
            loss="squared_error",
            claim_id="CLAIM-TRACE-TEST",
            nominal_coverage=0.90,
            observed_coverage=0.7354,
        )
        .audit_identity()
        .audit_measurement()
        .audit_comparability()
        .identify_fibres()
        .estimate_recovery_bounds()
        .audit_distribution_shift()
        .evaluate_calibration()
        .find_counterexamples()
        .check_premises()
        .certificate()
    )
    report.export(out_file)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema"] == "enter-mol-trace/1.0"
    assert loaded["calibration"]["status"] == "FAILED"
    assert loaded["identifiability"]["population_guarantee"] is False
    assert loaded["verdict"]["clinical_use"] == "BLOCKED"
    assert loaded["verdict"]["automatic_resolution"] is False
    assert loaded["verdict"]["bar_increment"] == 0


@pytest.mark.parametrize(
    "emc_eq_id",
    [
        "EMC-SIE-002", "EMC-SIE-003", "EMC-SIE-004",
        "EMC-EMOC-001", "EMC-MRD-001", "EMC-EMRL-001",
        "EMC-EMAB-001", "EMC-EMIT-001", "EMC-EMNA-001",
        "EMC-EMCD-001", "EMC-MDC-001", "EMC-ASSAY-001",
        "EMC-TCR-001", "EMC-MSQ-001",
    ],
)
def test_each_executable_emc_formula_resolves_and_declares_limitations(emc_eq_id: str) -> None:
    reg = ScientificRegistry.load()
    eq = reg.equations[emc_eq_id]
    fn = resolve_executable_formula(eq)
    assert callable(fn)
    assert eq.changes_scientific_status is False
    assert len(eq.does_not_establish) >= 1


def test_executable_emc_sie_002_evaluation() -> None:
    reg = ScientificRegistry.load()
    summary = verify_all_executable_formulas(reg.equations)
    assert summary["all_verified"] is True
    assert summary["emc_executable_count"] == 14
    assert summary["executable_count"] >= 32

    r_l2 = evaluate_executable_formula(reg.equations, "EMC-SIE-002", [("Z1", 8.0), ("Z1", 6.0), ("Z2", 5.0)])
    assert r_l2["changes_scientific_status"] is False
    assert abs(float(r_l2["result"]["b2_squared"]) - (2.0 / 3.0)) < 1e-5
    assert empirical_squared_bound([("Z1", 8.0), ("Z1", 6.0)])["population_guarantee"] is False
    assert empirical_l1_bound([("Z1", 8.0), ("Z1", 6.0)])["population_guarantee"] is False
    assert empirical_binary_01_bound([("Z1", 1), ("Z1", 0)])["b01_error"] == 0.5
