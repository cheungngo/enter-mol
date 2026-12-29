"""Section 11.1 — EnterMol v1.0.0 (`ENTER-MOL-Λ7`) Identifiability, Noisy Recovery, Nuisance Projection,
Constructive Witnesses, Missing Supply, Bias–Noise Frontier, Ensemble Moments, & Censored Fibre Regression Suite.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from entermol.assays import (
    compute_assay_connectivity_certificate,
    design_minimal_assay_anchor_bridges,
)
from entermol.calculus.ambiguity import (
    assouad_hypercube_sar_lower_bound,
    audit_lineage_tree_broadcast_ambiguity,
    discrete_tv_ambiguity_bound,
    unbinned_empirical_ambiguity_audit,
)
from entermol.calculus.observations import (
    ObservationStage,
    audit_deletion_trace_conditioning,
    audit_observation_channel,
)
from entermol.calculus.recovery import (
    audit_linear_operator_recoverability,
    compute_recoverability_deficit,
    fannes_audenaert_petz_continuity_bounds,
)
from entermol.core.measurement import Observation, ObservationKind
from entermol.ensembles.moment_identification import identify_ensemble_moment_bounds
from entermol.evidence.joint_nullspace import audit_joint_evidence_nullspace
from entermol.evidence.minimum_supply import compute_minimum_missing_evidence_certificate
from entermol.identifiability.bias_noise_frontier import compute_linear_bias_noise_frontier
from entermol.identifiability.frechet_joint_fibre import audit_frechet_joint_selectivity
from entermol.identifiability.interval_bounds import (
    audit_interval_fibres,
    optimal_fibre_interval_sse_ologk,
)
from entermol.identifiability.lightcone_depth import (
    audit_boolean_walsh_noise_stability,
    audit_mpnn_lightcone_receptive_field,
)
from entermol.identifiability.noisy_recovery import audit_noisy_scalar_recovery
from entermol.identifiability.nuisance_projection import audit_nuisance_observability
from entermol.identifiability.witness_generator import generate_nonidentifiability_witness_pair
from entermol.pharmacology import audit_nonlinear_jacobian_rank, fit_hill_response_fibre
from entermol.statistics.censored import fit_turnbull_interval_npmle


def test_l7_001_and_analytical_fixture_noisy_scalar_recovery() -> None:
    # Analytical fixture from Section 10.1: observations [[0.0], [0.1], [1.0]], targets [2.0, 5.0, 8.0], delta=0.05
    rep = audit_noisy_scalar_recovery([[0.0], [0.1], [1.0]], [2.0, 5.0, 8.0], noise_radius=0.05)
    assert math.isclose(float(rep["worst_case_target_diameter"]), 3.0, abs_tol=1e-12)
    assert math.isclose(float(rep["minimax_recovery_radius"]), 1.5, abs_tol=1e-12)
    assert rep["witness_pair"] == [0, 1]
    assert rep["population_guarantee"] is False
    assert rep["bar_increment"] == 0

    # L7-001: Identical observations with different targets -> positive recovery radius even at delta = 0
    col = audit_noisy_scalar_recovery([[1.0, 2.0], [1.0, 2.0]], [4.0, 8.0], noise_radius=0.0)
    assert float(col["minimax_recovery_radius"]) == pytest.approx(2.0, abs=1e-12)


def test_l7_002_distinct_noisefree_observations_zero_finite_family_radius() -> None:
    rep = audit_noisy_scalar_recovery([[0.0], [0.5], [1.0]], [2.0, 5.0, 8.0], noise_radius=0.0)
    assert float(rep["minimax_recovery_radius"]) == 0.0
    assert rep["exact_identifiable_at_zero_noise"] is True


def test_section_3_2_identifiable_vs_stably_recoverable_linear_minimax() -> None:
    # O = diag(1, 1e-6), delta = 0.01 -> Q1 = (1, 0) has R1* = 0.01, Q2 = (0, 1) has R2* = 1e4
    o_mat = [[1.0, 0.0], [0.0, 1e-6]]
    r1 = audit_linear_operator_recoverability(o_mat, [1.0, 0.0], noise_radius=0.01, target_tolerance=0.1, rcond=1e-12)
    r2 = audit_linear_operator_recoverability(o_mat, [0.0, 1.0], noise_radius=0.01, target_tolerance=0.1, rcond=1e-12)
    assert r1["algebraic_identifiability"] is True
    assert r2["algebraic_identifiability"] is True
    assert float(r1["minimax_recovery_radius"]) == pytest.approx(0.01, rel=1e-9)
    assert float(r2["minimax_recovery_radius"]) == pytest.approx(1e4, rel=1e-9)
    assert r1["status"] == "STABLY_RECOVERABLE"
    assert r2["status"] == "IDENTIFIABLE_BUT_NOISE_UNSTABLE"


def test_l7_004_and_l7_005_nuisance_projection_confounding_and_complementarity() -> None:
    # L7-004: Full target-nuisance confounding y = x_t + x_n -> projected rank == 0
    conf = audit_nuisance_observability(
        target_operator=[[1.0], [2.0]],
        nuisance_operator=[[1.0], [2.0]],
        noise_radius=0.05,
    )
    assert conf["projected_numerical_rank"] == 0
    assert conf["identifiability_status"] == "NOT_IDENTIFIABLE"
    assert conf["conditional_recovery_radius"] is None

    # L7-005: Complementary observations y1 = theta + eta, y2 = theta - eta -> individual rank 0, joint rank 1!
    s1 = audit_nuisance_observability([[1.0]], [[1.0]], noise_radius=0.1)
    s2 = audit_nuisance_observability([[1.0]], [[-1.0]], noise_radius=0.1)
    joint = audit_nuisance_observability([[1.0], [1.0]], [[1.0], [-1.0]], noise_radius=0.1)
    assert s1["projected_numerical_rank"] == 0
    assert s2["projected_numerical_rank"] == 0
    assert joint["projected_numerical_rank"] == 1
    assert joint["full_numerical_rank"] is True
    assert float(joint["conditional_recovery_radius"]) == pytest.approx(0.1 / math.sqrt(2.0), rel=1e-9)


def test_l7_006_rank_deficient_cubic_jacobian_does_not_prove_structural_nonidentifiability() -> None:
    # F(x) = x^3 has F'(0) = 0 (rank 0 < 1 at x=0), yet F'(x != 0) = 3 x^2 > 0 (globally injective!)
    diag = audit_nonlinear_jacobian_rank(
        jacobian_fn=lambda th: np.array([[3.0 * (float(th[0]) ** 2)]], dtype=np.float64),
        theta=[0.0],
        neighborhood_radius=0.1,
    )
    assert diag["jacobian_rank_deficient"] is True
    assert diag["constant_rank_neighborhood_verified"] is False
    assert diag["structural_nonidentifiability_proved"] is False
    assert diag["local_linearization_ill_conditioned"] is True

    # Also verify updated 4PL Hill response fibre runs with analytical Jacobian diagnostics
    concs = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
    resps = [5.0, 14.0, 50.0, 86.0, 95.0]
    hill = fit_hill_response_fibre(concs, resps)
    assert "jacobian_diagnostics" in hill
    assert hill["jacobian_diagnostics"]["structural_nonidentifiability_proved"] is False


def test_l7_012_censored_singleton_zero_sse_and_ologk_sweep_equivalence() -> None:
    # L7-012: One-sided censored singleton has zero within-fibre fitted SSE and directional Manski bound
    obs = [("SINGLE_KEY", Observation(ObservationKind.RIGHT_CENSORED, 6.0, None, "pIC50", "pIC50", "H1", "C1"))]
    rep = audit_interval_fibres(obs)
    assert float(rep["within_fibre_fitted_sse_lower_bound"]) == 0.0
    assert float(rep["manski_mean_lower_bound"]) == pytest.approx(6.0, abs=1e-12)
    assert rep["manski_mean_upper_bound"] is None

    # Verify O(k log k) sweep-line against dense grid search across mixed interval/censored fibres
    rng = np.random.default_rng(123)
    for _ in range(15):
        ivs: list[tuple[float, float]] = []
        for _j in range(12):
            mode = int(rng.integers(0, 4))
            a = float(rng.normal(6.5, 1.2))
            w = float(rng.uniform(0.0, 1.0))
            if mode == 0:
                ivs.append((a, a))
            elif mode == 1:
                ivs.append((a, a + w))
            elif mode == 2:
                ivs.append((-math.inf, a))
            else:
                ivs.append((a, math.inf))
        sse_fast, mu_fast = optimal_fibre_interval_sse_ologk(ivs)
        grid = np.linspace(mu_fast - 3.0, mu_fast + 3.0, 4001)
        sse_grid = min(
            sum((lo - m) ** 2 if m < lo else ((m - hi) ** 2 if m > hi else 0.0) for lo, hi in ivs)
            for m in grid
        )
        assert sse_fast <= sse_grid + 1e-10

    # Turnbull NPMLE convergence check
    tb = fit_turnbull_interval_npmle([
        Observation(ObservationKind.EXACT, 5.0, 5.0, "pIC50", "pIC50", "H1", "1"),
        Observation(ObservationKind.INTERVAL, 5.5, 6.5, "pIC50", "pIC50", "H1", "2"),
        Observation(ObservationKind.RIGHT_CENSORED, 7.0, None, "pIC50", "pIC50", "H1", "3"),
    ])
    assert tb["converged"] is True
    assert tb["distribution_free"] is True


def test_l7_013_atomic_frechet_hoeffding_exceedance_bounds() -> None:
    # L7-013: Equal deterministic marginals A = B = 1 and delta = 0 -> P(A - B >= 0) == 1 identically!
    det = audit_frechet_joint_selectivity([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], selectivity_threshold_delta=0.0)
    assert float(det["exceedance_prob_lower_bound"]) == pytest.approx(1.0, abs=1e-12)
    assert float(det["exceedance_prob_upper_bound"]) == pytest.approx(1.0, abs=1e-12)
    assert float(det["covariance_lower_bound"]) == pytest.approx(0.0, abs=1e-12)
    assert float(det["covariance_upper_bound"]) == pytest.approx(0.0, abs=1e-12)

    # Strict inequality P(A - B > 0) for A = B = 1 must be 0.0!
    det_strict = audit_frechet_joint_selectivity(
        [1.0, 1.0], [1.0, 1.0], selectivity_threshold_delta=0.0, strict_inequality=True
    )
    assert float(det_strict["exceedance_prob_lower_bound"]) == pytest.approx(0.0, abs=1e-12)
    assert float(det_strict["exceedance_prob_upper_bound"]) == pytest.approx(0.0, abs=1e-12)


def test_l7_015_and_l7_016_ensemble_moments_and_joint_nullspace_duplication() -> None:
    # L7-015: Inconsistent ensemble moments -> CONTRADICTED infeasible identification set
    infeas = identify_ensemble_moment_bounds(
        target_state_values=[1.0, 2.0, 3.0],
        moment_operator=[[1.0, 1.0, 1.0]],
        moment_lower_bounds=[1.5],  # contradicts 1^T p = 1!
        moment_upper_bounds=[2.0],
    )
    assert infeas["feasible"] is False
    assert infeas["scientific_status"] == "CONTRADICTED"

    # Feasible partial identification retains minimizing and maximizing distribution witnesses
    feas = identify_ensemble_moment_bounds(
        target_state_values=[0.0, 1.0, 4.0],
        moment_operator=[[0.0, 1.0, 2.0]],
        moment_lower_bounds=[1.0],
        moment_upper_bounds=[1.0],
    )
    assert feas["feasible"] is True
    # p2 + 2*p3 = 1 -> target p2 + 4*p3 = 1 + 2*p3; p3 in [0, 0.5] -> target in [1.0, 2.0]
    assert float(feas["lower_bound"]) == pytest.approx(1.0, abs=1e-10)
    assert float(feas["upper_bound"]) == pytest.approx(2.0, abs=1e-10)

    # L7-016: Duplicate observation operator adds zero structural rank novelty while adding statistical Fisher trace
    jend = audit_joint_evidence_nullspace(
        existing_operators=[[[1.0, 0.0, 0.0]]],
        candidate_operators={
            "DUPLICATE_ASSAY": [[2.0, 0.0, 0.0]],
            "ORTHOGONAL_ASSAY": [[0.0, 1.0, 0.0]],
        },
        target_operator=[1.0, 1.0, 0.0],
    )
    dup_info = jend["candidates"]["DUPLICATE_ASSAY"]
    orth_info = jend["candidates"]["ORTHOGONAL_ASSAY"]
    assert dup_info["structural_rank_novelty"] == 0
    assert dup_info["adds_structural_dimensions"] is False
    assert dup_info["reduces_stochastic_uncertainty_under_iid"] is True
    assert orth_info["structural_rank_novelty"] == 1
    assert orth_info["adds_structural_dimensions"] is True


def test_new15_new16_new17_witnesses_minimum_supply_and_bias_noise_frontier() -> None:
    # NEW-15: Constructive non-identifiability witness pair O x_+ == O x_- while Q x_+ != Q x_-
    wit = generate_nonidentifiability_witness_pair(
        observation_operator=[[1.0, 1.0]],
        target_operator=[1.0, -1.0],
        reference_state=[0.5, 0.5],
        box_bounds=([0.0, 0.0], [1.0, 1.0]),
        step_scale=2.0,
    )
    assert wit["witness_found"] is True
    assert wit["scientific_status"] == "NOT_IDENTIFIABLE"
    assert float(wit["observation_discrepancy"]) < 1e-12
    assert float(wit["target_discrepancy"]) > 1.0
    assert wit["constraints_verified"] is True

    # NEW-16: Minimum missing-evidence supply picks cheapest separating subset & refuses when unseparable
    msec = compute_minimum_missing_evidence_certificate(
        target_values=[1.0, 2.0, 3.0],
        candidate_evidence_observations={
            "EXPENSIVE_FULL": [[0.0], [1.0], [2.0]],
            "CHEAP_A": [[0.0], [0.0], [1.0]],
            "CHEAP_B": [[0.0], [1.0], [1.0]],
        },
        candidate_costs={"EXPENSIVE_FULL": 10.0, "CHEAP_A": 2.0, "CHEAP_B": 3.0},
    )
    assert msec["selected_evidence_sources"] == ["CHEAP_A", "CHEAP_B"]
    assert float(msec["minimum_total_cost"]) == pytest.approx(5.0, abs=1e-12)

    refused = compute_minimum_missing_evidence_certificate(
        target_values=[1.0, 5.0],
        candidate_evidence_observations={"BLIND_ASSAY": [[3.0], [3.0]]},
    )
    assert refused["status"] == "NOT_IDENTIFIABLE"
    assert refused["obstruction"] == "AVAILABLE_EVIDENCE_CANNOT_SEPARATE_TARGET"

    # NEW-17: Approximate bias-noise frontier strictly beats exact pseudoinverse on ill-conditioned coordinate
    bnf = compute_linear_bias_noise_frontier(
        observation_operator=[[1.0, 0.0], [0.0, 1e-5]],
        target_vector=[1.0, 1.0],
        state_norm_bound_r=1.0,
        noise_radius_delta=0.1,
    )
    assert bnf["regularized_strictly_beats_pseudoinverse"] is True
    assert float(bnf["total_worst_case_error"]) < 2.0
    assert float(bnf["pseudoinverse_unregularized_error"]) > 1000.0


def test_upg02_upg03_upg04_upg08_upg08_and_new08_extensions() -> None:
    # UPG-02: Join-lattice bidirectional non-nested MRD & Fannes-Audenaert-Petz
    mrd = compute_recoverability_deficit(
        fine_keys_x=["A", "A", "B", "B"],
        reduced_keys_o=["U", "V", "U", "V"],
        targets_y=[1.0, 3.0, 2.0, 6.0],
    )
    assert mrd["empirical_recoverability_deficit"] is None
    jd = mrd["join_lattice_decomposition"]
    assert jd["bidirectional_pythagorean_verified"] is True
    fa = fannes_audenaert_petz_continuity_bounds([0.7, 0.2, 0.1], [0.5, 0.3, 0.2])
    assert fa["fannes_audenaert_satisfied"] is True

    # UPG-03: Stochastic EMOC & deletion conditioning
    emoc = audit_observation_channel(
        [ObservationStage("S0", "raw", ("A", "A", "B", "B")), ObservationStage("S1", "noisy", ("U", "V", "U", "V"))],
        [1.0, 2.0, 3.0, 4.0],
        bit_flip_rates=[0.1],
    )
    assert emoc["status"] == "STOCHASTIC_GARBLING_CERTIFIED"
    del_c = audit_deletion_trace_conditioning(sequence_length_n=6, dropout_rate_q=0.3)
    assert float(del_c["inverse_conditioning_amplification"]) > 1.0

    # UPG-04: Imbalanced-prior Helstrom, Assouad, lineage broadcast, unbinned KS/W1
    hel = discrete_tv_ambiguity_bound([0.9, 0.1], [0.2, 0.8], prior_p0=0.99)
    assert float(hel["prior_weighted_bayes_error"]) <= 0.01 + 1e-12
    assouad = assouad_hypercube_sar_lower_bound([0.8, 0.85, 0.9], dimension_d=3)
    assert float(assouad["minimax_expected_hamming_error_lower_bound"]) > 0.0
    tree = audit_lineage_tree_broadcast_ambiguity(branching_factor=3, step_correlation=0.7, root_assay_fidelity=0.8)
    assert tree["above_kesten_stigum_threshold"] is True
    assert float(tree["common_mode_ancestor_error_floor"]) == pytest.approx(0.1, abs=1e-12)
    unb = unbinned_empirical_ambiguity_audit([1.0, 1.1, 1.2, 1.3], [5.0, 5.1, 5.2, 5.3])
    assert float(unb["ks_distance"]) == pytest.approx(1.0, abs=1e-12)

    # UPG-08: Minimal hitting-set assay anchor bridges
    meas = [("C1", "A1", 7.0), ("C2", "A1", 6.5), ("C3", "A2", 8.0), ("C4", "A3", 5.5)]
    br = design_minimal_assay_anchor_bridges(
        meas,
        [("REF_ALL", {"A1", "A2", "A3"}, 5.0), ("REF_12", {"A1", "A2"}, 2.0), ("REF_23", {"A2", "A3"}, 2.0)],
    )
    assert br["selected_anchor_compounds"] == ["REF_12", "REF_23"]
    assert float(br["total_bridge_cost"]) == pytest.approx(4.0, abs=1e-12)
    conn = compute_assay_connectivity_certificate([("C1", "A1", 7.0), ("C1", "A2", 7.5), ("C2", "A2", 6.0)], noise_radius=0.1)
    assert "A1_minus_A2" in conn["contrast_target_conditioning"]

    # NEW-08: MPNN light-cone blindness on linear chain 0-1-2-3-4-5-6 (distance 6 -> needs L >= 3 under additive pooling)
    cone_blind = audit_mpnn_lightcone_receptive_field(
        n_atoms=7,
        bonds=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
        pharmacophore_a_atoms=[0],
        pharmacophore_b_atoms=[6],
        mpnn_layers_l=2,
        readout_mode="additive_atom_pooling",
    )
    assert cone_blind["cross_motif_interaction_blindness_certified"] is True
    cone_nl = audit_mpnn_lightcone_receptive_field(
        n_atoms=7,
        bonds=[(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)],
        pharmacophore_a_atoms=[0],
        pharmacophore_b_atoms=[6],
        mpnn_layers_l=2,
        readout_mode="nonlinear_global_readout",
    )
    assert cone_nl["cross_motif_interaction_blindness_certified"] is False

    walsh = audit_boolean_walsh_noise_stability(
        [[0, 0], [0, 1], [1, 0], [1, 1]],
        [1.0, -1.0, -1.0, 1.0],  # pure parity
        bit_flip_rate_p=0.25,
    )
    assert walsh["parity_interaction_dominated"] is True
    assert walsh["oai119a_exact_certificate_applies"] is True
