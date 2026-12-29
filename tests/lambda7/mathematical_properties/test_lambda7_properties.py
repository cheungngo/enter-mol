"""Section 11.2 — EnterMol v1.0.0 (`ENTER-MOL-Λ7`) Mathematical Property Invariants,
Observation-Preserving Repair (`L7-017`, `L7-018`), Workflow Confluence (`L7-019`),
Resolution-Dependent Derivative Stability, & Physical Dimensional Consistency Tests.
"""
from __future__ import annotations

import math
import numpy as np
import pytest

from entermol.calculus.noncommutativity import audit_censor_clamp_vs_log_transform_noncommutativity
from entermol.calculus.observation_preserving_repair import compute_observation_preserving_repair
from entermol.calculus.recovery import audit_linear_operator_recoverability
from entermol.calculus.resolution_stability import audit_resolution_dependent_stability
from entermol.calculus.workflow_confluence import audit_workflow_confluence
from entermol.ensembles.moment_identification import identify_ensemble_moment_bounds
from entermol.identifiability.noisy_recovery import audit_noisy_scalar_recovery
from entermol.verification.dimensional_consistency import (
    audit_dimensional_comparison,
    audit_emc04a_thermal_variance_dimension,
)


@pytest.mark.parametrize("seed", [11, 22, 33])
def test_property_1_and_3_and_4_noisy_recovery_monotonicity_shift_and_scaling(seed: int) -> None:
    rng = np.random.default_rng(seed)
    obs = rng.normal(0.0, 1.0, size=(25, 3)).tolist()
    targets = rng.normal(6.5, 1.5, size=25)

    # Property 1: 0 <= delta_1 <= delta_2 ==> R*(delta_1) <= R*(delta_2) (L7-003)
    r_d0 = float(audit_noisy_scalar_recovery(obs, targets, noise_radius=0.0)["minimax_recovery_radius"])
    r_d1 = float(audit_noisy_scalar_recovery(obs, targets, noise_radius=0.25)["minimax_recovery_radius"])
    r_d2 = float(audit_noisy_scalar_recovery(obs, targets, noise_radius=0.80)["minimax_recovery_radius"])
    assert r_d0 <= r_d1 + 1e-12
    assert r_d1 <= r_d2 + 1e-12

    # Property 3: Additive target-shift invariance R*_{Q + c}(delta) == R*_Q(delta)
    r_shifted = float(audit_noisy_scalar_recovery(obs, targets + 17.3, noise_radius=0.25)["minimax_recovery_radius"])
    assert math.isclose(r_shifted, r_d1, rel_tol=1e-12, abs_tol=1e-12)

    # Property 4: Target-scaling consistency R*_{a Q}(delta) == |a| * R*_Q(delta)
    scale_a = -3.5
    r_scaled = float(audit_noisy_scalar_recovery(obs, scale_a * targets, noise_radius=0.25)["minimax_recovery_radius"])
    assert math.isclose(r_scaled, abs(scale_a) * r_d1, rel_tol=1e-12, abs_tol=1e-12)


def test_property_2_additional_exact_information_cannot_increase_nullspace_ambiguity() -> None:
    o_base = np.array([[1.0, 1.0, 0.0]], dtype=np.float64)
    o_add = np.array([[0.0, 1.0, 1.0]], dtype=np.float64)
    q_tgt = np.array([1.0, -1.0, 1.0], dtype=np.float64)

    d_base = float(audit_linear_operator_recoverability(o_base, q_tgt)["target_nullspace_defect"])
    d_joint = float(audit_linear_operator_recoverability(np.vstack([o_base, o_add]), q_tgt)["target_nullspace_defect"])
    assert d_joint <= d_base + 1e-12


def test_property_5_l7_017_and_l7_018_observation_preserving_repair() -> None:
    # O observes x1 + x2; constraint requires x1 - x2 = 2 and x3 = 1 (leaving 0 free nullspace dims when full, or 1 when x3 unconstrained!)
    o_mat = [[1.0, 1.0, 0.0]]
    x_init = [2.0, 2.0, 0.5]  # O x_init = 4.0, but x1 - x2 = 0 != 2

    # L7-017 & L7-018: Nonunique compatible repair preserves observation O(x + v*) == O(x) without promoting uniqueness/identification!
    rep = compute_observation_preserving_repair(
        observation_operator=o_mat,
        constraint_matrix=[[1.0, -1.0, 0.0]],
        constraint_rhs=[2.0],
        current_model_state=x_init,
    )
    assert rep["feasible"] is True
    assert rep["observations_preserved"] is True
    assert float(rep["observation_shift_norm"]) <= 1e-12
    assert float(rep["post_repair_constraint_residual_norm"]) <= 1e-12
    assert rep["repaired_model_unique"] is False  # x3 is in ker(O) cap ker(C)!
    assert rep["original_model_identified"] is False


def test_property_6_ensemble_identification_monotonicity() -> None:
    c_tgt = [0.0, 1.0, 3.0, 7.0]
    r0 = identify_ensemble_moment_bounds(c_tgt)
    r1 = identify_ensemble_moment_bounds(
        c_tgt,
        moment_operator=[[1.0, 1.0, 0.0, 0.0]],
        moment_lower_bounds=[0.5],
        moment_upper_bounds=[0.5],
    )
    r2 = identify_ensemble_moment_bounds(
        c_tgt,
        moment_operator=[[1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0]],
        moment_lower_bounds=[0.5, 0.4],
        moment_upper_bounds=[0.5, 0.6],
    )
    assert float(r0["lower_bound"]) <= float(r1["lower_bound"]) + 1e-12 <= float(r2["lower_bound"]) + 1e-12
    assert float(r2["upper_bound"]) <= float(r1["upper_bound"]) + 1e-12 <= float(r0["upper_bound"]) + 1e-12


def test_l7_019_workflow_confluence_and_resolution_derivative_separation_and_dimensions() -> None:
    # L7-019: Order-dependent workflow returns explicit counterexample topological orders
    wf = audit_workflow_confluence(
        operations={
            "PREP": lambda xs: [x + 1.0 for x in xs],
            "CLAMP": lambda xs: [min(x, 5.0) for x in xs],
            "SCALE": lambda xs: [2.0 * x for x in xs],
        },
        dependency_edges=[("PREP", "CLAMP"), ("PREP", "SCALE")],
        initial_state=[1.0, 3.0],
        discrepancy_fn=lambda a, b: float(np.max(np.abs(np.asarray(a) - np.asarray(b)))),
    )
    assert wf["admissible_orders"] == 2
    assert wf["pointwise_confluent_on_evaluated_orders"] is False
    assert len(wf["counterexample_orders"]) == 2

    # UPG-21: Uncensored values exhibit Jensen nonlinearity ONLY, not censoring threshold shift
    nc = audit_censor_clamp_vs_log_transform_noncommutativity([10.0, 100.0, 1000.0], assay_ceiling_nm=10000.0)
    assert nc["censoring_threshold_active"] is False
    assert nc["discrepancy_cause"] == "JENSEN_NONLINEARITY_ONLY"

    # NEW-20 (Em08-B): f_n(x) = n^{-3/2} sin(n x) at n = 100 -> value & 1st derivative small, 2nd derivative = 10.0 blows up!
    n = 100.0
    xs = np.linspace(0.0, math.pi, 50)
    val_err = (n ** (-1.5)) * np.sin(n * xs)
    grad_err = (n ** (-0.5)) * np.cos(n * xs)
    hess_err = -(n ** 0.5) * np.sin(n * xs)
    stab = audit_resolution_dependent_stability(
        value_errors=val_err,
        value_tolerance=0.2,
        first_derivative_errors=grad_err,
        first_derivative_tolerance=0.2,
        second_derivative_errors=hess_err,
        second_derivative_tolerance=0.2,
    )
    assert stab["stability_levels"]["scalar_value"] == "VERIFIED"
    assert stab["stability_levels"]["first_derivative"] == "VERIFIED"
    assert stab["stability_levels"]["second_derivative"] == "CONTRADICTED"
    assert stab["derivative_instability_despite_scalar_accuracy"] is True
    assert stab["evaluation_scope"] == "FINITE_EVALUATION_GRID_ONLY"

    # EMC04-A dimensional consistency gate
    assert audit_dimensional_comparison("(kcal/mol)^2", "k_B_T")["dimensionally_compatible"] is False
    dim_e = audit_emc04a_thermal_variance_dimension(0.04, observable_unit="kcal/mol", temperature_k=298.15)
    assert dim_e["raw_variance_vs_kbt_dimensionally_valid"] is False
    assert dim_e["below_thermal_energy_scale"] is True
    dim_x = audit_emc04a_thermal_variance_dimension(0.5, observable_unit="angstrom")
    assert dim_x["scientific_status"] == "INCOMPATIBLE"
