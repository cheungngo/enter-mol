"""Metamorphic mathematical invariant tests for Enter Molecular Calculus (`EMC-I`..`EMC-XII`) & `TRACE`."""
from __future__ import annotations

import numpy as np
import pytest

from entermol.binding import FreeEnergyEdge, hodge_decompose_free_energy_network
from entermol.calculus import (
    ObservationStage,
    PremiseCheckItem,
    TRACE,
    audit_observation_channel,
    compute_recoverability_deficit,
    discrete_tv_ambiguity_bound,
    evaluate_closure_deficit,
)
from entermol.ensembles.state_quotient import audit_molecular_state_quotient
from entermol.therapeutics.selectivity import Observation, ObservationKind, compute_interval_selectivity


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.0, 3.5, 5.0])
def test_metamorphic_mrd_quadratic_scaling_under_target_rescaling(scale: float) -> None:
    fine = ["R", "S", "E1", "E2"]
    coarse = ["RS", "RS", "E1", "E2"]
    y_base = [8.0, 4.0, 5.0, 7.0]
    y_scaled = [scale * v for v in y_base]
    d1 = float(compute_recoverability_deficit(fine, coarse, y_base)["empirical_recoverability_deficit"])
    d_s = float(compute_recoverability_deficit(fine, coarse, y_scaled)["empirical_recoverability_deficit"])
    assert abs(d_s - (scale * scale * d1)) < 1e-4


@pytest.mark.parametrize("shift", [-10.0, -2.5, 0.0, 4.2, 19.0])
def test_metamorphic_mrd_translation_invariance(shift: float) -> None:
    fine = ["R", "S", "E1", "E2"]
    coarse = ["RS", "RS", "E1", "E2"]
    y0 = [8.4, 5.0, 4.8, 6.2]
    ys = [v + shift for v in y0]
    d0 = float(compute_recoverability_deficit(fine, coarse, y0)["empirical_recoverability_deficit"])
    ds = float(compute_recoverability_deficit(fine, coarse, ys)["empirical_recoverability_deficit"])
    assert abs(d0 - ds) < 1e-6


@pytest.mark.parametrize("m_rep", [1, 2, 3, 5, 8, 12])
def test_metamorphic_emab_replicate_bound_monotone_decreasing_with_m(m_rep: int) -> None:
    p0 = [0.7, 0.3]
    p1 = [0.3, 0.7]
    r_m = discrete_tv_ambiguity_bound(p0, p1, m_replicates=m_rep)
    r_next = discrete_tv_ambiguity_bound(p0, p1, m_replicates=m_rep + 1)
    assert float(r_next["m_replicate_min_bayes_error_lower_bound"]) <= float(r_m["m_replicate_min_bayes_error_lower_bound"]) + 1e-12


@pytest.mark.parametrize("curl_bias", [0.0, 0.3, 0.9, 1.8, -0.7])
def test_metamorphic_hodge_orthogonality_invariant_under_arbitrary_cycle_curl(curl_bias: float) -> None:
    edges = [
        FreeEnergyEdge("E1", "N1", "N2", -1.2 + curl_bias, 0.2),
        FreeEnergyEdge("E2", "N2", "N3", -0.8 + curl_bias, 0.25),
        FreeEnergyEdge("E3", "N3", "N1", 2.0 + curl_bias, 0.3),
    ]
    res = hodge_decompose_free_energy_network(edges)
    assert float(res["weighted_orthogonality_error"]) < 1e-10
    if abs(curl_bias) < 1e-12:
        assert float(res["max_abs_residual_kcal_mol"]) < 1e-8


@pytest.mark.parametrize("p_weight", [0.1, 0.25, 0.5, 0.75, 0.9])
def test_metamorphic_bhatia_davis_upper_bounds_true_variance(p_weight: float) -> None:
    res = audit_molecular_state_quotient([1.5, 9.5], weights=[p_weight, 1.0 - p_weight], physical_bounds=(0.0, 12.0))
    assert float(res["observed_ensemble_variance"]) <= float(res["bhatia_davis_variance_ambiguity_diameter"]) + 1e-9


@pytest.mark.parametrize("widen", [0.0, 0.5, 1.0, 2.0])
def test_metamorphic_posc_selectivity_interval_monotone_widening(widen: float) -> None:
    a_narrow = Observation(ObservationKind.INTERVAL, 8.0, 8.2, "pKi", "pKi", "S", "H")
    a_wide = Observation(ObservationKind.INTERVAL, 8.0 - widen, 8.2 + widen, "pKi", "pKi", "S", "H")
    b = Observation(ObservationKind.EXACT, 5.5, 5.5, "pKi", "pKi", "S", "H")
    s_n = compute_interval_selectivity(a_narrow, b)
    s_w = compute_interval_selectivity(a_wide, b)
    assert float(s_w["lower_delta_log"]) <= float(s_n["lower_delta_log"]) + 1e-9
    assert float(s_w["upper_delta_log"]) >= float(s_n["upper_delta_log"]) - 1e-9


@pytest.mark.parametrize("n_verified", list(range(1, 10)))
def test_metamorphic_emcd_never_closes_until_100_percent_verified(n_verified: int) -> None:
    items = [PremiseCheckItem(f"P{i}", "verified" if i < n_verified else "missing") for i in range(10)]
    rep = evaluate_closure_deficit("CLAIM-M", items)
    assert rep["closed"] is False


@pytest.mark.parametrize("obs_cov", [0.55, 0.65, 0.7354, 0.80, 0.91])
def test_metamorphic_trace_blocks_clinical_use_and_locks_bar_zero(obs_cov: float) -> None:
    cert = (
        TRACE.problem("pKi", "HOST-1", [{"id": "1", "smiles": "CCO", "rep_key": "K1", "y": 6.5}], observed_coverage=obs_cov)
        .audit_identity()
        .identify_fibres()
        .evaluate_calibration()
        .check_premises()
        .certificate()
        .to_dict()
    )
    assert cert["verdict"]["clinical_use"] == "BLOCKED"
    assert cert["verdict"]["bar_increment"] == 0
    assert cert["verdict"]["automatic_resolution"] is False


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_metamorphic_emoc_permutation_invariance_of_risk(seed: int) -> None:
    rng = np.random.default_rng(seed)
    keys_fine = ["A", "B", "C", "D", "E", "F"]
    keys_coarse = ["G1", "G1", "G2", "G2", "G3", "G3"]
    y = [8.1, 5.3, 7.2, 6.8, 4.5, 4.9]
    perm = rng.permutation(len(y))
    r1 = audit_observation_channel(
        [ObservationStage("f", "f", tuple(keys_fine)), ObservationStage("c", "c", tuple(keys_coarse))],
        y,
    )
    r2 = audit_observation_channel(
        [
            ObservationStage("f", "f", tuple(keys_fine[i] for i in perm)),
            ObservationStage("c", "c", tuple(keys_coarse[i] for i in perm)),
        ],
        [y[i] for i in perm],
    )
    assert abs(float(r1["stages"][1]["optimal_empirical_risk"]) - float(r2["stages"][1]["optimal_empirical_risk"])) < 1e-9
