"""Section 11.1 — EnterMol v1.0.0 (`ENTER-MOL-Λ7`) Calibration, Pareto DAG, Hodge Cycle Closure,
Sequential E-Process, Drift Cancellation, Geometry, Pooling, Tensor Cancellation, & Temporal Aliasing Tests.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from entermol.assays.compressed_pooling import design_fractional_and_integer_assay_pools
from entermol.assays.drift_cancellation import evaluate_drift_cancelled_contrast
from entermol.benchmarks.exposure_graph import audit_benchmark_spoofing_exposure
from entermol.binding import (
    FreeEnergyEdge,
    audit_thermodynamic_cycle,
    compare_hodge_node_potentials,
    hodge_decompose_free_energy_network,
)
from entermol.calculus.information import allocate_scientific_resources, CandidateAnalysisTask, schedule_dag_makespan_audit
from entermol.calculus.invariance import audit_basis_truncation_tail, audit_o3_chirality_and_reflection
from entermol.calculus.quotient_lattice import audit_gauge_orbit_readout_closure
from entermol.calibration.group_conformal import audit_group_conformal_coverage
from entermol.calibration.selective_risk import conformal_risk_control_binomial
from entermol.calibration.split_conformal import conformal_quantile_certificate
from entermol.chemspace.dyadic_smoothing import audit_dyadic_multiscale_sar_smoothing
from entermol.chemspace.embeddability import audit_schoenberg_euclidean_embeddability
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.credibility.robust_pareto import (
    ParetoCandidate,
    evaluate_interval_pareto_frontier,
    propagate_three_axis_verification_dag,
)
from entermol.evidence.claim_robustness import compute_claim_robustness_frontier
from entermol.evidence.information_value import design_nuisance_projected_fisher_experiments
from entermol.exposure.hankel_kinetics import audit_hankel_multiexponential_kinetics
from entermol.medchem import evaluate_hypercube_sar_interactions
from entermol.network.pruning_fragility import (
    audit_discrete_visit_survival_observability,
    audit_pathway_knockdown_fragility_and_repair,
    audit_transcriptional_mechanism_equivalence,
)
from entermol.safety.cp_tensor_rank import audit_cp_tensor_cancellation
from entermol.statistics.eprocess import evaluate_sequential_eprocess
from entermol.statistics.temporal_aliasing import audit_temporal_aliasing_and_winding
from entermol.structure.procrustes_holonomy import (
    audit_closed_loop_procrustes_holonomy,
    audit_dihedral_trajectory_jumps,
)
from entermol.transport.transport_penalty import audit_disformal_host_transfer


def test_l7_007_and_l7_008_conformal_order_statistic_feasibility_and_mondrian_refusal() -> None:
    # L7-007: Nine conformal scores at 90% (alpha=0.10) -> required rank ceil(10 * 0.9) = 9 <= 9 -> finite quantile
    c9 = conformal_quantile_certificate([0.1 * i for i in range(1, 10)], alpha=0.10)
    assert c9["finite_quantile_available"] is True
    assert c9["required_rank"] == 9
    assert float(c9["quantile"]) == pytest.approx(0.9, abs=1e-12)

    # L7-008: Eight conformal scores at 90% (alpha=0.10) -> required rank ceil(9 * 0.9) = 9 > 8 -> UNINFORMATIVE!
    c8 = conformal_quantile_certificate([0.1 * i for i in range(1, 9)], alpha=0.10)
    assert c8["finite_quantile_available"] is False
    assert c8["quantile"] is None
    assert c8["prediction_set"] == "UNINFORMATIVE"

    # Oai265-B Mondrian group shot refusal: group with 5 < 9 calibration molecules is NOT silently given global_q!
    grp = audit_group_conformal_coverage(
        cal_residuals=[0.1] * 20 + [0.8] * 5,
        cal_groups=["RICH"] * 20 + ["RARE"] * 5,
        eval_residuals=[0.15, 0.25],
        eval_groups=["RICH", "RARE"],
        alpha=0.10,
        group_calibrated=True,
    )
    assert "RARE" in grp["underpowered_mondrian_groups"]
    assert grp["groups"]["RARE"]["group_status"] == "INSUFFICIENT_MONDRIAN_SHOTS"
    assert grp["groups"]["RARE"]["quantile_used"] is None
    assert grp["groups"]["RARE"]["global_fallback_substituted"] is False

    # Oai277-A Binomial Conformal Risk Control
    unc = np.linspace(0.01, 1.0, 80).tolist()
    losses = [0.0 if u <= 0.6 else 1.0 for u in unc]
    crc = conformal_risk_control_binomial(losses, unc, target_risk=0.15, delta=0.05)
    assert crc["risk_controlled"] is True
    assert float(crc["certified_risk_upper_bound"]) <= 0.15


def test_l7_009_and_l7_010_disconnected_hodge_and_open_chain_cycle_refusal() -> None:
    # L7-010: Open edge chain A->B->C->D must be REFUSED by audit_thermodynamic_cycle (B^T c != 0)
    open_chain = [
        FreeEnergyEdge("E1", "A", "B", -1.0, 0.2),
        FreeEnergyEdge("E2", "B", "C", -0.5, 0.2),
        FreeEnergyEdge("E3", "C", "D", 1.2, 0.2),
    ]
    with pytest.raises(EpistemicInvariantError):
        audit_thermodynamic_cycle(open_chain)

    # L7-009: Disconnected FEP network anchors each component separately and refuses cross-component comparisons
    disc_edges = [
        FreeEnergyEdge("E1", "A1", "A2", -1.5, 0.2),
        FreeEnergyEdge("E2", "B1", "B2", 2.0, 0.2),
    ]
    hdg = hodge_decompose_free_energy_network(disc_edges, method="huber")
    assert hdg["connected_component_count"] == 2
    assert hdg["cross_component_comparisons_identifiable"] is False
    within_b = compare_hodge_node_potentials(hdg, "B1", "B2")
    assert within_b["identifiable"] is True
    assert float(within_b["delta_g_kcal_mol"]) == pytest.approx(2.0, abs=1e-9)

    cross_ab = compare_hodge_node_potentials(hdg, "A1", "B2")
    assert cross_ab["identifiable"] is False
    assert cross_ab["scientific_status"] == "NOT_IDENTIFIABLE"


def test_l7_011_pareto_identical_uncertain_intervals_and_math08a_dag_propagation() -> None:
    # L7-011 (UPG-19): Axis B has identical uncertainty interval [0, 10] across X and Y.
    # X has [5, 5] on A and Y has [4, 4] on A. Because L_B(X)=0 < U_B(Y)=10, X does NOT certainly dominate Y!
    cands = [
        ParetoCandidate("X", {"A": (5.0, 5.0), "B": (0.0, 10.0)}),
        ParetoCandidate("Y", {"A": (4.0, 4.0), "B": (0.0, 10.0)}),
    ]
    res = evaluate_interval_pareto_frontier(cands)
    assert "B" in res["active_axes_used"]
    assert res["classifications"]["Y"] != "CERTAINLY_DOMINATED"

    # Math08-A-v3 3-axis ancestor-minimum DAG propagation & cycle rejection
    tiers = {"UPSTREAM": (1, 3, 3), "CAND_A": (3, 3, 3), "CAND_B": (2, 2, 2)}
    eff = propagate_three_axis_verification_dag(tiers, [("UPSTREAM", "CAND_A")])
    assert eff["CAND_A"] == (1, 3, 3)

    gated = evaluate_interval_pareto_frontier(
        [
            ParetoCandidate("CAND_A", {"A": (9.0, 9.5), "B": (9.0, 9.5)}),
            ParetoCandidate("CAND_B", {"A": (7.0, 7.5), "B": (7.0, 7.5)}),
        ],
        verification_tiers=tiers,
        parent_edges=[("UPSTREAM", "CAND_A")],
        required_min_tier=(2, 2, 2),
    )
    assert gated["classifications"]["CAND_A"] == "DISQUALIFIED_BY_HARD_GATE"
    assert gated["classifications"]["CAND_B"] == "CERTAINLY_NONDOMINATED"

    with pytest.raises(EpistemicInvariantError):
        propagate_three_axis_verification_dag({"U": (2, 2, 2), "V": (2, 2, 2)}, [("U", "V"), ("V", "U")])


def test_l7_014_eprocess_one_sided_null_bet_validation_and_anytime_rejection() -> None:
    # L7-014 (Section 6.1): Negative bet under one-sided null must be rejected!
    with pytest.raises(EpistemicInvariantError):
        evaluate_sequential_eprocess(
            increments=[-1.0, -1.0, -1.0],
            increment_bound_b=1.0,
            null_hypothesis="one_sided_nonpositive",
            predictable_bets=[-0.4, -0.4, -0.4],
        )

    # Under one-sided null with negative increments X_t = -0.8, default predictable bets stay >= 0 so E_t == 1.0!
    null_sat = evaluate_sequential_eprocess([-0.8] * 12, increment_bound_b=1.0, null_hypothesis="one_sided_nonpositive")
    assert float(null_sat["running_max_e_value"]) == pytest.approx(1.0, abs=1e-12)
    assert null_sat["rejected_at_alpha"] is False

    # Positive real signal crosses 1/alpha = 20 with mechanistic_detection_established == False
    pos_sig = evaluate_sequential_eprocess([0.75] * 25, increment_bound_b=1.0, alpha=0.05)
    assert pos_sig["rejected_at_alpha"] is True
    assert pos_sig["mechanistic_detection_established"] is False


def test_l7_020_temporal_aliasing_and_new03_through_new24_engines() -> None:
    # L7-020: Unbounded periodic frequency support cannot exclude aliasing even with tiny observed jumps!
    tawa = audit_temporal_aliasing_and_winding(sampling_dt=1.0, observed_phases_rad=[0.0, 0.05, 0.10, 0.15])
    assert tawa["large_observed_jump"] is False
    assert tawa["aliasing_excluded"] is False
    assert tawa["winding_identifiable"] is False

    # Two-rate coprime bounded-spectrum dealiasing uniquely identifies true frequency
    omega_true = 4.2  # > pi/1.0 Nyquist of rate 1, but inside B = 8.0
    p1 = [omega_true * 1.0 * k for k in range(6)]
    p2 = [omega_true * 0.7 * k for k in range(6)]
    tawa_2 = audit_temporal_aliasing_and_winding(
        sampling_dt=1.0,
        observed_phases_rad=p1,
        declared_frequency_bound_rad_s=8.0,
        secondary_sampling_dt=0.7,
        secondary_observed_phases_rad=p2,
    )
    assert tawa_2["aliasing_excluded"] is True
    assert float(tawa_2["candidate_alias_frequencies_rad_s"][0]) == pytest.approx(omega_true, abs=1e-3)

    # NEW-03: Schoenberg Euclidean embeddability (sqrt(1 - Tanimoto) is Euclidean PSD; non-triangle hollow matrix is not)
    fps = np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    dot = fps @ fps.T
    norms = np.sum(fps * fps, axis=1, keepdims=True)
    tanimoto = dot / (norms + norms.T - dot)
    d_sqrt = np.sqrt(np.maximum(0.0, 1.0 - tanimoto))
    assert audit_schoenberg_euclidean_embeddability(d_sqrt)["is_euclidean_embeddable"] is True
    bad_d = [[0.0, 1.0, 1.0], [1.0, 0.0, 3.0], [1.0, 3.0, 0.0]]  # violates triangle inequality 3 > 1 + 1
    bad_gram = audit_schoenberg_euclidean_embeddability(bad_d, embedding_dimension_n=3)
    assert bad_gram["is_euclidean_embeddable"] is False
    assert bad_gram["unknown_frame_symmetric_gauge_dof"] == 6

    # NEW-04: Hankel multi-exponential PK/SPR recovery
    t_grid = np.arange(16, dtype=np.float64) * 0.5
    trace = (2.0 * np.exp(-0.3 * t_grid) + 1.5 * np.exp(-1.4 * t_grid)).tolist()
    hk = audit_hankel_multiexponential_kinetics(trace, dt=0.5, n_modes_q=2, noise_radius=1e-5)
    assert hk["modes_resolved"] is True
    rates = sorted(hk["estimated_decay_rates"])
    assert rates[0] == pytest.approx(0.3, rel=1e-4)
    assert rates[1] == pytest.approx(1.4, rel=1e-4)

    # NEW-05: ABBA (linear drift) & Thue-Morse 8 (quadratic drift) exact cancellation & orientation
    t8 = np.arange(8, dtype=np.float64)
    b_ind = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0])
    quad_drift = 3.0 + 0.8 * t8 - 0.25 * (t8 ** 2)
    y_tm = (2.5 * b_ind + quad_drift).tolist()
    tm_b_minus_a = evaluate_drift_cancelled_contrast(y_tm, design="THUE_MORSE_8", contrast_direction="B_MINUS_A")
    tm_a_minus_b = evaluate_drift_cancelled_contrast(y_tm, design="THUE_MORSE_8", contrast_direction="A_MINUS_B")
    assert float(tm_b_minus_a["drift_cancelled_contrast"]) == pytest.approx(2.5, abs=1e-12)
    assert float(tm_a_minus_b["drift_cancelled_contrast"]) == pytest.approx(-2.5, abs=1e-12)

    # NEW-06: Closed-loop Procrustes holonomy & dihedral jumps
    p0 = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    hol_flat = audit_closed_loop_procrustes_holonomy([p0, p0 + 1.0, p0 - 2.0])
    assert hol_flat["holonomy_flat_consistent"] is True
    dih = audit_dihedral_trajectory_jumps([0.0, 0.1, 0.2, 0.3])
    assert dih["aliasing_excluded"] is False

    # NEW-07: Fractional-cover LP vs integer pool cover (d=5, k=2 -> LP = 2.5, MIP = 3)
    pool = design_fractional_and_integer_assay_pools(n_compounds_d=5, max_pool_capacity_k=2)
    assert float(pool["fractional_lp_optimum"]) == pytest.approx(2.5, abs=1e-9)
    assert pool["integer_mip_minimum_pools"] == 3
    assert float(pool["integrality_gap"]) == pytest.approx(0.5, abs=1e-9)

    # NEW-09, NEW-10, NEW-11, NEW-24, UPG-07, UPG-11, UPG-12, UPG-13, UPG-14
    d_sar = [[0.0, 0.04, 0.20, 0.50], [0.04, 0.0, 0.22, 0.48], [0.20, 0.22, 0.0, 0.30], [0.50, 0.48, 0.30, 0.0]]
    dyad = audit_dyadic_multiscale_sar_smoothing(d_sar, [7.0, 7.1, 6.2, 5.0])
    assert len(dyad["multiscale_l2_increments"]) == 4

    frag = audit_pathway_knockdown_fragility_and_repair(
        pathway_weight_matrix=[[2.0, 0.0], [0.0, 2.0]],
        knockdown_mask=[[0.1, 0.0], [0.0, 1.0]],
        therapeutic_cue=[1.0, 0.5],
        compensatory_resistance_cue=[0.0, 1.0],
    )
    assert frag["minimum_svd_combination_rescue_rank"] >= 1
    assert audit_discrete_visit_survival_observability([4.0, 8.0, 12.0], [2, 3, 1], 20)["continuous_instantaneous_hazard_identified"] is False
    assert audit_transcriptional_mechanism_equivalence({"CRISPR_A": [1.0, 2.0], "DRUG_B": [1.0, 2.0]})["unique_mechanism_identifiable_from_steady_state"] is False

    # Section 6.10: Orthogonal positive rank-2 tensor has norm ratio sqrt(2) WITHOUT destructive sign cancellation!
    a_orth = np.array([[1.0, 0.0], [0.0, 1.0]])
    cp_orth = audit_cp_tensor_cancellation(np.zeros((2, 2, 2)), rank=2, factor_matrices=(a_orth, a_orth, a_orth))
    assert float(cp_orth["sum_of_component_norms_ratio"]) == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert cp_orth["destructive_sign_cancellation_detected"] is False

    # Cancelling antiparallel factors DO trigger destructive_sign_cancellation_detected!
    a_canc = np.array([[1.0, 1.0], [1.0, 1.0]])
    c_canc = np.array([[1.0, -0.95], [1.0, -0.95]])
    cp_canc = audit_cp_tensor_cancellation(np.zeros((2, 2, 2)), rank=2, factor_matrices=(a_canc, a_canc, c_canc))
    assert cp_canc["destructive_sign_cancellation_detected"] is True

    # NEW-24: Dual-norm linear claim robustness
    scrf = compute_claim_robustness_frontier(point_x=[3.0, 4.0], linear_weights_a=[1.0, 0.0], linear_threshold_b=1.0, perturbation_norm="l2")
    assert float(scrf["perturbation_radius"]) == pytest.approx(2.0, abs=1e-12)

    # UPG-07 Section 6.3 complementarity witness + Math04-C 4-job makespan counterexample (opt=3 > LB=2)
    fim_des = design_nuisance_projected_fisher_experiments(
        candidate_target_jacobians=[[[1.0]], [[1.0]], [[0.0]]],
        candidate_nuisance_jacobians=[[[1.0]], [[-1.0]], [[1.0]]],
        batch_size=2,
    )
    assert fim_des["complementarity_synergy_detected"] is True
    assert fim_des["selected_experiment_indices"] == [0, 1]
    assert fim_des["submodularity_guaranteed"] is False

    # Math04-C classic 4-job makespan gap on width 2: A->B, A->C, A->D (crit path = 2, ceil(4/2) = 2, exact opt = 3!)
    dag_m = schedule_dag_makespan_audit(["A", "B", "C", "D"], [("A", "B"), ("A", "C"), ("A", "D")], max_parallel_width=2)
    assert dag_m["naive_max_lower_bound"] == 2
    assert dag_m["exact_optimal_makespan"] == 3
    assert dag_m["strict_gap_over_lower_bound"] is True

    # Dual-budget EMRA
    alloc = allocate_scientific_resources(
        [
            CandidateAnalysisTask("EXPENSIVE_WET", 1.0, 500.0, 0.9, frozenset({"wet"})),
            CandidateAnalysisTask("AFFORDABLE_WET", 1.0, 50.0, 0.6, frozenset({"wet2"})),
        ],
        cpu_budget_hours=5.0,
        acquisition_budget_cost=100.0,
    )
    assert alloc["selected_task_ids"] == ["AFFORDABLE_WET"]

    # UPG-11 incomplete 3-cube zero-imputation refusal
    cube = evaluate_hypercube_sar_interactions(
        {(0, 0, 0): 5.0, (1, 0, 0): 6.0, (0, 1, 0): 5.5, (1, 1, 0): 7.4},
        dimension_m=3,
    )
    assert cube["zero_imputation_performed"] is False
    assert cube["interactions"]["S_0_1"]["status"] == "EVALUATED"
    assert cube["interactions"]["S_0_1_2"]["status"] == "UNEVALUATED_MISSING_VERTEX"

    # UPG-12 chirality reflection + X-Enter gauge orbit + Math03-C basis tail
    chiral_coords = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]
    signed_vol = lambda x: float(np.linalg.det(x[1:] - x[0]))
    chir = audit_o3_chirality_and_reflection(chiral_coords, signed_vol)
    assert chir["so3_rotationally_invariant"] is True
    assert chir["chirality_sensitive_stereoselective"] is True
    orb = audit_gauge_orbit_readout_closure({"MOL_1": [7.00, 7.02], "MOL_2": [5.00, 5.01]})
    assert orb["gauge_orbit_closure_verified"] is True
    assert float(audit_basis_truncation_tail(1.0, 4)["geometric_truncation_tail_upper_bound"]) == pytest.approx(0.0625, abs=1e-12)

    # UPG-13 & UPG-14
    xb = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
    ht = audit_disformal_host_transfer(xb, xb[:, :1], coverage_train_to_test=0.8, bounded_loss_ceiling=2.0)
    assert ht["host_c_created"] is False
    assert ht["disformal_gram_cone_included"] is True
    spoof = audit_benchmark_spoofing_exposure(total_test_entities=100, known_exposed_overlap_count=10, declared_lookup_capacity=30)
    assert spoof["status"] == "STATIC_CHALLENGE_SPOOFABLE_OR_EXPOSED"
