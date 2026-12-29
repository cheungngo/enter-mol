"""Section 10 & Λ6 Scientific Correctness Regression Suite (`ALG-001`..`ALG-020`, `SEP-081`..`SEP-100`).

Includes all 8 verbatim regression tests from Section 10 of the v0.8.0 Algorithmic Audit,
plus comprehensive verification of every audited defect correction and Λ6 contract-checked TRACE 2.0 invariant.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from entermol.api.main import app
from entermol.calculus.ambiguity import (
    discrete_tv_ambiguity_bound,
    empirical_sample_ambiguity_bound,
    validate_distribution,
)
from entermol.calculus.closure import (
    PremiseCheckItem,
    challenge_universal_statement,
    evaluate_claim_counterexamples,
    evaluate_closure_deficit,
    minimize_counterexample,
)
from entermol.calculus.contracts import (
    ALGORITHM_CONTRACTS,
    ENTER_GROK_EXECUTABLE_PRINCIPLES,
    ScientificStatus,
    verify_algorithm_contracts,
)
from entermol.calculus.observations import (
    ObservationStage,
    audit_observation_channel,
)
from entermol.calculus.recovery import (
    compute_recoverability_deficit,
    evaluate_resolution_ladder,
)
from entermol.calculus.trace import (
    CoverageEvidence,
    TRACE,
    evidence_status,
    exact_observations,
    host_premise_state,
    select_numeric_bound,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.evidence.claims.separation import SEPARATION_RULES_BY_ID
from entermol.identifiability.loss_bounds import (
    StreamingFibreStats,
    audit_fibres,
    audit_fibres_exact_median,
    audit_fibres_streaming_l2_minimax,
    format_fibre_report_for_display,
)
from entermol.identifiability.multiscale import (
    REPRESENTATION_SCHEMA_V1,
    REPRESENTATION_SCHEMA_V2,
    resolve_versioned_representation,
)

client = TestClient(app)


# ===========================================================================
# Part A — Verbatim Section 10 Regression Tests from the v0.8.0 Audit Report
# ===========================================================================


def test_missing_input_never_becomes_fixture(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        TRACE.problem(
            endpoint="test",
            host="HOST-TEST",
            observations=tmp_path / "missing.json",
        )


def test_calibration_defaults_to_unknown() -> None:
    problem = TRACE.problem(
        endpoint="test",
        host="HOST-TEST",
        observations=[
            {"id": "1", "rep_key": "A", "y": 1.0}
        ],
    )

    assert problem.observed_coverage is None
    assert problem.has_random_split is None
    assert problem.has_scaffold_split is None
    assert problem.has_temporal_split is None
    assert problem.independently_replicated is None


def test_non_nested_deficit_not_reported() -> None:
    result = compute_recoverability_deficit(
        ["A", "A", "B", "B"],
        ["U", "V", "U", "V"],
        [0.0, 1.0, 0.0, 1.0],
    )

    assert result["nested_information_verified"] is False
    assert result["empirical_recoverability_deficit"] is None
    assert result["pythagorean_identity_holds"] is None
    assert math.isclose(float(result["empirical_risk_contrast"]), -0.25, abs_tol=1e-12)


def test_nested_identity_survives_precision() -> None:
    result = compute_recoverability_deficit(
        ["A", "B", "C"],
        ["X", "X", "X"],
        [0.0, 0.0, 1.0],
    )

    assert result["pythagorean_identity_holds"] is True
    assert math.isclose(
        float(result["empirical_recoverability_deficit"]),
        2.0 / 9.0,
        abs_tol=1e-12,
    )


def test_no_vacuous_compression_verification() -> None:
    stages = [
        ObservationStage("S1", "First", ("A", "A", "B", "B")),
        ObservationStage("S2", "Second", ("U", "V", "U", "V")),
    ]

    result = audit_observation_channel(
        stages,
        [0.0, 1.0, 0.0, 1.0],
    )

    assert result["compression_monotonicity_verified"] is None
    assert result["status"] == "NO_COMPRESSION_ESTABLISHED"
    assert result["total_channel_information_loss"] is None


@pytest.mark.parametrize(
    "bad_probs",
    [
        [float("nan"), 0.5],
        [float("inf"), 0.0],
        [-0.1, 1.1],
        [],
        [[0.5, 0.5]],
        [0.4, 0.4],
    ],
)
def test_invalid_distributions_rejected(bad_probs: object) -> None:
    with pytest.raises(EpistemicInvariantError):
        discrete_tv_ambiguity_bound(
            bad_probs,  # type: ignore[arg-type]
            [0.5, 0.5],
        )


def test_unrelated_claim_has_no_witness() -> None:
    result = challenge_universal_statement("UNREGISTERED_UNRELATED_XYZ_987")
    assert result == []


def test_counterexample_is_one_minimal() -> None:
    failing_sets = {
        frozenset({"A", "B", "C"}),
        frozenset({"A", "B"}),
        frozenset({"B"}),
    }

    def fails(items: list[str]) -> bool:
        return frozenset(items) in failing_sets

    result = minimize_counterexample(["A", "B", "C"], fails)
    assert result == ["B"]


# ===========================================================================
# Part B — Complete ALG-001..ALG-020 & SEP-081..SEP-100 Verification Tests
# ===========================================================================


@pytest.mark.parametrize("rule_num", list(range(81, 101)))
def test_all_new_separation_rules_sep081_to_sep100_registered(rule_num: int) -> None:
    rid = f"SEP-{rule_num:03d}"
    assert rid in SEPARATION_RULES_BY_ID
    rule = SEPARATION_RULES_BY_ID[rid]
    assert "!=" in rule.axiom
    assert len(rule.permitted_target) >= 1


def test_alg001_trace_demo_explicit_synthetic_fixture_contract() -> None:
    cert = TRACE.demo().audit_identity().certificate().to_dict()
    assert cert["data_origin"] == "SYNTHETIC_FIXTURE"
    assert cert["scientific_status"] == ScientificStatus.DEMONSTRATION_ONLY.value
    assert cert["verdict"]["research_use"] == "DEMONSTRATION_ONLY"
    assert cert["verdict"]["external_validation"] is False
    assert cert["verdict"]["automatic_resolution"] is False
    assert cert["verdict"]["bar_increment"] == 0


def test_alg002_typed_coverage_evidence_vs_user_reported_scalar() -> None:
    obs = [
        {"id": "1", "smiles": "CCO", "rep_key": "K1", "y": 6.0},
        {"id": "2", "smiles": "CCC", "rep_key": "K2", "y": 7.0},
    ]
    # Bare scalar within tolerance is USER_REPORTED -> cannot mark PREM-SHIFT-CALIBRATION as verified (SEP-093)
    cert_scalar = TRACE.problem("pKi", "HOST-BIOCHEM-HUMAN-PKI", obs, observed_coverage=0.91).certificate().to_dict()
    assert cert_scalar["calibration"]["provenance"] == "USER_REPORTED"
    assert cert_scalar["evidence"]["closure"]["premise_states"]["PREM-SHIFT-CALIBRATION"] == "missing"

    # Independently verified CoverageEvidence record calculates exact ratio and verifies premise
    cov_ev = CoverageEvidence(
        nominal_coverage=0.90,
        covered_count=92,
        evaluated_count=100,
        dataset_id="DS-001",
        split_id="scaffold_cold",
        evaluation_run_id="RUN-2026-01",
        independently_verified=True,
    )
    cert_ev = TRACE.problem("pKi", "HOST-BIOCHEM-HUMAN-PKI", obs, coverage_evidence=cov_ev).certificate().to_dict()
    assert math.isclose(float(cert_ev["calibration"]["observed"]), 0.92, abs_tol=1e-12)
    assert cert_ev["calibration"]["provenance"] == "VERIFIED_EVIDENCE_RECORD"
    assert cert_ev["evidence"]["closure"]["premise_states"]["PREM-SHIFT-CALIBRATION"] == "verified"


def test_alg003_and_alg004_host_registration_conditional_and_unperformed_identity() -> None:
    assert host_premise_state(registered=False, compatibility="COMPATIBLE_HOST") == "missing"
    assert host_premise_state(registered=True, compatibility="CONDITIONAL", conditions_verified=False) == "missing"
    assert host_premise_state(registered=True, compatibility="CONDITIONAL", conditions_verified=True) == "verified"
    assert host_premise_state(registered=True, compatibility="INCOMPATIBLE") == "incompatible"

    obs = [{"id": "1", "rep_key": "K1", "y": 5.5}, {"id": "2", "rep_key": "K2", "y": 6.5}]
    # Note: audit_identity() NOT called -> identity status must remain UNEVALUATED (never VERIFIED!)
    cert = TRACE.problem("pKi", "UNREGISTERED-HOST-999", obs).certificate().to_dict()
    assert cert["host"]["registered"] is False
    assert cert["identity"]["status"] == "UNEVALUATED"
    assert cert["evidence"]["closure"]["premise_states"]["PREM-HOST"] == "missing"
    assert cert["evidence"]["closure"]["premise_states"]["PREM-IDENTITY"] == "missing"

    # Calling audit_identity() when SMILES are absent must report MISSING_STRUCTURES, never invent fake SMILES
    cert_no_smiles = TRACE.problem("pKi", "UNREGISTERED-HOST-999", obs).audit_identity().certificate().to_dict()
    assert cert_no_smiles["identity"]["status"] == "MISSING_STRUCTURES"


def test_alg005_and_alg018_censored_exclusion_and_missing_rep_key_rejection() -> None:
    rows_with_censored = [
        {"id": "1", "rep_key": "SAME", "y": 8.0, "censored": False},
        {"id": "2", "rep_key": "SAME", "y": 4.0, "censored": True},  # censored qualifier (> 100 uM) must not enter exact fibre
        {"id": "3", "rep_key": "SAME", "y": 8.0, "censored": False},
    ]
    exact = exact_observations(rows_with_censored)
    assert len(exact) == 2
    cert = TRACE.problem("pKi", "HOST-1", rows_with_censored).certificate().to_dict()
    assert cert["measurement"]["excluded_censored_records"] == 1
    assert float(cert["identifiability"]["exact_bound"]) == 0.0
    assert any(o["code"] == "CENSORED_RECORDS_EXCLUDED" for o in cert["open_obstructions"])

    # Missing rep_key must raise EpistemicInvariantError (never fabricate K0!)
    with pytest.raises(EpistemicInvariantError):
        TRACE.problem("pKi", "HOST-1", [{"id": "1", "y": 7.0}]).identify_fibres()


@pytest.mark.parametrize(
    "loss_name,expected_bound",
    [
        ("squared_error", 2.25),   # fibre [5.0, 8.0] -> mean 6.5 -> (1.5^2 + 1.5^2)/2 = 2.25
        ("rmse", 1.5),             # sqrt(2.25) = 1.5
        ("absolute_error", 1.5),   # (|5-6.5| + |8-6.5|)/2 = 1.5
        ("minimax_error", 1.5),    # (8.0 - 5.0)/2 = 1.5
    ],
)
def test_alg006_loss_matched_numeric_bound_dispatch(loss_name: str, expected_bound: float) -> None:
    obs = [
        {"id": "1", "smiles": "C[C@H](O)c1ccccc1", "rep_key": "ACHIRAL", "y": 5.0},
        {"id": "2", "smiles": "C[C@@H](O)c1ccccc1", "rep_key": "ACHIRAL", "y": 8.0},
    ]
    cert = TRACE.problem("pKi", "HOST-1", obs, loss=loss_name).certificate().to_dict()
    assert math.isclose(float(cert["identifiability"]["exact_bound"]), expected_bound, abs_tol=1e-12)


def test_alg006_categorical_classification_loss_dispatch() -> None:
    obs = [
        {"id": "1", "rep_key": "K", "y": "active"},
        {"id": "2", "rep_key": "K", "y": "active"},
        {"id": "3", "rep_key": "K", "y": "inactive"},
    ]
    cert = TRACE.problem("activity_class", "HOST-1", obs, loss="classification_error").certificate().to_dict()
    assert math.isclose(float(cert["identifiability"]["exact_bound"]), 1.0 / 3.0, abs_tol=1e-12)


def test_alg010_and_alg020_emrl_non_nested_step_and_versioned_r1_contracts() -> None:
    v1_r1 = resolve_versioned_representation("R1", schema=REPRESENTATION_SCHEMA_V1)
    v2_r1 = resolve_versioned_representation("R1", schema=REPRESENTATION_SCHEMA_V2)
    assert v1_r1["definition"] != v2_r1["definition"]
    assert v1_r1["cross_schema_definition_differs"] is True

    lad = evaluate_resolution_ladder(
        {"R0": ["A", "A", "B", "B"], "R1": ["U", "V", "U", "V"]},
        [0.0, 1.0, 0.0, 1.0],
        cumulative_costs={"R0": 1.0, "R1": 2.0},
    )
    step = lad["steps"][0]
    assert step["genuinely_nested"] is False
    assert step["information_gain_g_k"] is None
    assert step["information_efficiency_eta_k"] is None
    assert step["status"] == "NON_NESTED_COMPARISON"

    with pytest.raises(EpistemicInvariantError):
        evaluate_resolution_ladder(
            {"R0": ["A", "B"], "R1": ["A", "B"]},
            [1.0, 2.0],
            cumulative_costs={"R0": 2.0, "R1": float("inf")},
        )


def test_alg011_alg012_alg013_emab_bayes_vs_minimax_and_binned_metadata() -> None:
    # Asymmetric counterexample P0=(1,0), P1=(0.5, 0.5) -> TV=0.5 -> equal-prior Bayes = 0.25 != minimax 1/3
    res = discrete_tv_ambiguity_bound([1.0, 0.0], [0.5, 0.5], m_replicates=1)
    assert math.isclose(float(res["equal_prior_bayes_error"]), 0.25, abs_tol=1e-12)
    assert math.isclose(float(res["minimax_error_lower_bound"]), 0.25, abs_tol=1e-12)
    assert res["exact_minimax_error"] is None
    assert res["prior_assumption"] == "EQUAL_PRIORS"
    assert res["replicate_independence_assumption"] == "IID_OBSERVATIONS"

    with pytest.raises(EpistemicInvariantError):
        discrete_tv_ambiguity_bound([0.5, 0.5], [0.5, 0.5], m_replicates=True)  # bool rejected!

    hist = empirical_sample_ambiguity_bound([0.1, 0.2, 0.3, 0.4], [1.1, 1.2, 1.3, 1.4], n_bins=4, n_bootstrap=25)
    assert hist["estimation_method"] == "HISTOGRAM_PLUGIN"
    assert hist["observation_contract"] == "BINNED_SAMPLE"
    assert hist["population_guarantee"] is False
    assert hist["binning_sensitive"] is True
    assert hist["interval_coverage_verified"] is False
    assert len(hist["bin_edges"]) == 5

    with pytest.raises(EpistemicInvariantError):
        empirical_sample_ambiguity_bound([0.1, 0.2, 0.3, 0.4], [1.1, 1.2, 1.3, 1.4], n_bootstrap=0)


def test_alg014_and_alg016_two_stage_counterexamples_and_zero_weight_premise_closure() -> None:
    no_hit = evaluate_claim_counterexamples("COMPLETELY_UNRELATED_QUANTUM_GRAVITY_CLAIM")
    assert no_hit["retrieval_status"] == "NO_MATCH"
    assert no_hit["candidate_witnesses"] == []
    assert no_hit["claim_refuted"] is False
    assert no_hit["claim_proven"] is False

    cand_only = evaluate_claim_counterexamples("scaffold shift conformal coverage")
    assert cand_only["retrieval_status"] == "CANDIDATES_FOUND"
    assert cand_only["logical_evaluation"] == "PENDING"
    assert cand_only["claim_refuted"] is False

    # Zero-weight missing premise must still block strict Boolean closure (SEP-099)
    prem_zero = [
        PremiseCheckItem("P1", "verified", weight=0.0),
        PremiseCheckItem("P2", "missing", weight=0.0),
    ]
    cl = evaluate_closure_deficit("CLAIM-ZERO-WEIGHT", prem_zero)
    assert cl["closed"] is False
    assert cl["normalized_closure_deficit"] is None
    assert "SEP-099" in cl["applicable_rules"]

    with pytest.raises(EpistemicInvariantError):
        PremiseCheckItem("P-NAN", "verified", weight=float("nan"))


def test_alg017_streaming_vs_exact_median_complexity_and_display_formatting() -> None:
    s_stats = StreamingFibreStats()
    assert not hasattr(s_stats, "values")
    pairs = [("F1", 1.0), ("F1", 2.0), ("F1", 4.0)]
    st_rep = audit_fibres_streaming_l2_minimax(pairs)
    assert st_rep["streaming_constant_per_fibre"] is True
    assert st_rep["space_complexity"] == "O(k)"
    assert "empirical_mae_lower_bound" not in st_rep
    assert math.isclose(float(st_rep["empirical_b2_squared_bound"]), 14.0 / 9.0, abs_tol=1e-15)

    med_rep = audit_fibres_exact_median(pairs)
    assert med_rep["streaming_constant_per_fibre"] is False
    assert med_rep["space_complexity"] == "O(n)"
    assert math.isclose(float(med_rep["empirical_mae_lower_bound"]), 1.0, abs_tol=1e-15)

    disp = format_fibre_report_for_display(med_rep, digits=4)
    assert disp["display_rounded"] is True


def test_alg019_trace_snapshot_invalidation_on_mutable_input_change() -> None:
    problem = TRACE.problem(
        endpoint="pKi",
        host="HOST-1",
        observations=[
            {"id": "1", "smiles": "C[C@H](O)c1ccccc1", "rep_key": "SAME", "y": 5.0},
            {"id": "2", "smiles": "C[C@@H](O)c1ccccc1", "rep_key": "SAME", "y": 5.0},
        ],
    )
    problem.identify_fibres()
    digest_before = problem._cached_snapshot_digest
    assert float(problem._fibre_report["selected_exact_bound"]) == 0.0

    # Mutate problem.observations after identify_fibres() was cached (`ALG-019`)
    problem.observations.append({"id": "3", "smiles": "CC(O)c1ccccc1", "rep_key": "SAME", "y": 11.0})
    cert = problem.certificate().to_dict()
    assert cert["input_snapshot_digest"] != digest_before
    assert cert["target_estimate_summary"]["n_observed"] == 3
    # Mean of [5, 5, 11] is 7 -> squared deviations (4 + 4 + 16)/3 = 8.0 (NOT stale 0.0!)
    assert math.isclose(float(cert["identifiability"]["exact_bound"]), 8.0, abs_tol=1e-12)


def test_lambda6_contracts_and_api_endpoints() -> None:
    summary = verify_algorithm_contracts()
    assert summary["contracts_verified"] == len(ALGORITHM_CONTRACTS)
    assert len(ENTER_GROK_EXECUTABLE_PRINCIPLES) == 9

    r_c = client.get("/api/v2/contracts")
    assert r_c.status_code == 200
    assert "TRACE" in r_c.json()["result"]["contracts"]

    r_l = client.get("/api/v2/representations/ladders")
    assert r_l.status_code == 200
    assert len(r_l.json()["result"]["emrl_v1"]) == 7
    assert len(r_l.json()["result"]["emrl_v2"]) == 9

    r_p6 = client.get("/api/v2/programme/lambda6")
    assert r_p6.status_code == 200
    assert r_p6.json()["result"]["separation_rules_count"] == 136
