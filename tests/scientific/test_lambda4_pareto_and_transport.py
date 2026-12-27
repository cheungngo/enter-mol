from __future__ import annotations

import pytest

from entermol.core.execution_level import ExecutionLevel, ReproducibilityLevel
from entermol.credibility.axis_information import audit_pareto_axes_informativeness
from entermol.credibility.frontier_stability import estimate_frontier_stability
from entermol.credibility.readiness_v3 import evaluate_readiness_dossier_v3
from entermol.credibility.robust_pareto import (
    ParetoCandidate,
    certainly_dominates,
    evaluate_interval_pareto_frontier,
    potentially_dominates,
)
from entermol.registry.publications.loader import ScientificRegistry
from entermol.transport.domain_contract import (
    BiologicalDomainSpec,
    TransportabilityContract,
    evaluate_transportability_contract,
)
from entermol.transport.matched_cohorts import audit_matched_cohort_transfer
from entermol.transport.transport_penalty import (
    GENOMIC_BOUNDARY_REFUSALS,
    audit_genomic_and_faers_boundary,
    compute_transport_penalty,
)


def test_emol03vu_zero_variance_tractability_axis_quarantined() -> None:
    rep = audit_pareto_axes_informativeness(
        {
            "potency": [0.72, 0.85, 0.64, 0.91],
            "selectivity": [0.68, 0.77, 0.82, 0.59],
            "tractability": [1.0, 1.0, 1.0, 1.0],
        }
    )
    assert "tractability" in list(rep["non_discriminating_axes"])  # type: ignore[arg-type]
    assert rep["axes"]["tractability"]["status"] == "NON_DISCRIMINATING"  # type: ignore[index]
    assert rep["axes"]["tractability"]["included_in_effective_dimension"] is False  # type: ignore[index]


@pytest.mark.parametrize(
    "gate_kwargs",
    [
        {"scientific_compatible": False},
        {"required_evidence_available": False},
        {"safety_and_context_cleared": False},
        {"license_eligible": False},
        {"uncertainty_adequate": False},
    ],
)
def test_hard_gates_prevent_disqualified_super_scorer_from_dominating_valid_candidate(
    gate_kwargs: dict[str, bool],
) -> None:
    valid = ParetoCandidate("VALID-1", {"potency": (0.70, 0.75), "selectivity": (0.70, 0.75)})
    valid_2 = ParetoCandidate("VALID-2", {"potency": (0.50, 0.55), "selectivity": (0.50, 0.55)})
    bad_super = ParetoCandidate("DISQ-SUPER", {"potency": (0.98, 0.99), "selectivity": (0.98, 0.99)}, **gate_kwargs)

    out = evaluate_interval_pareto_frontier([valid, valid_2, bad_super])
    assert out["classifications"]["DISQ-SUPER"] == "DISQUALIFIED_BY_HARD_GATE"  # type: ignore[index]
    assert out["classifications"]["VALID-1"] == "CERTAINLY_NONDOMINATED"  # type: ignore[index]
    assert out["classifications"]["VALID-2"] == "CERTAINLY_DOMINATED"  # type: ignore[index]


def test_interval_dominance_three_states_and_frontier_stability() -> None:
    a = ParetoCandidate("A", {"ax1": (0.80, 0.90), "ax2": (0.80, 0.90)})
    b = ParetoCandidate("B", {"ax1": (0.75, 0.85), "ax2": (0.75, 0.85)})  # Overlaps A -> potentially nondominated
    c = ParetoCandidate("C", {"ax1": (0.50, 0.60), "ax2": (0.50, 0.60)})  # Strictly below A & B -> certainly dominated

    assert certainly_dominates(a, c, ["ax1", "ax2"]) is True
    assert certainly_dominates(a, b, ["ax1", "ax2"]) is False
    assert potentially_dominates(a, b, ["ax1", "ax2"]) is True

    front = evaluate_interval_pareto_frontier([a, b, c])
    assert front["classifications"]["B"] == "POTENTIALLY_NONDOMINATED"  # type: ignore[index]
    assert front["classifications"]["C"] == "CERTAINLY_DOMINATED"  # type: ignore[index]

    stab = estimate_frontier_stability([a, b, c], n_resamples=200, seed=42)
    assert stab["interpretable_as_biological_probability"] is False
    assert float(stab["membership_frequency"]["C"]) == pytest.approx(0.0)  # type: ignore[index]
    assert float(stab["membership_frequency"]["A"]) > float(stab["membership_frequency"]["B"])  # type: ignore[index]


@pytest.mark.parametrize(
    "obs_cov,expect_blocked",
    [(0.7354, True), (0.8950, False), (0.8100, True), (0.6500, True)],
)
def test_readiness_dossier_v3_blocks_under_calibration_deficit_and_never_claims_clinical_approval(
    obs_cov: float | None,
    expect_blocked: bool,
) -> None:
    reg = ScientificRegistry.load()
    cou = reg.contexts_of_use["COU-0001"]
    dos = evaluate_readiness_dossier_v3(
        cou,
        nominal_coverage=0.90,
        observed_coverage=obs_cov,
        execution_level=ExecutionLevel.H2_OUTPUTS_RECOMPUTED,
        reproducibility_level=ReproducibilityLevel.R4_STATISTICAL_RESULT_REPRODUCED,
    )
    assert dos["constitutes_regulatory_approval"] is False
    assert dos["bar_increment"] == 0
    if expect_blocked:
        assert dos["blocked_by_calibration_deficit"] is True
    else:
        assert dos["blocked_by_calibration_deficit"] is False


@pytest.mark.parametrize(
    "matched,scale_ok,pop_ok,cell_ok,indep_val,expected_status",
    [
        (95, True, True, True, True, "TRANSPORT_SUPPORTED"),
        (90, True, True, True, False, "TRANSPORT_PARTIALLY_SUPPORTED"),
        (90, False, True, True, True, "CONTEXT_MISMATCH"),
        (10, True, False, True, False, "INSUFFICIENT_OVERLAP"),
        (90, True, True, False, False, "CONTEXT_MISMATCH"),
    ],
)
def test_transportability_contract_outcomes(
    matched: int,
    scale_ok: bool,
    pop_ok: bool,
    cell_ok: bool,
    indep_val: bool,
    expected_status: str,
) -> None:
    src = BiologicalDomainSpec("GTEX-V8", "cortex", "bulk_rnaseq", "adult_postmortem")
    dst = BiologicalDomainSpec("SEA-AD", "cerebellum", "snrnaseq" if not cell_ok else "bulk_rnaseq", "adult_postmortem")
    contract = TransportabilityContract(
        contract_id="TC-01",
        source_domain=src,
        destination_domain=dst,
        matched_entity_count=matched,
        total_target_entities=100,
        compatible_measurement_scale=scale_ok,
        population_overlap_verified=pop_ok,
        cellular_composition_matched=cell_ok,
        independent_destination_validation=indep_val,
    )
    ev = evaluate_transportability_contract(contract)
    assert ev["decision"] == expected_status


def test_emol03vk_missing_crbn_caught_by_matched_cohort_transfer() -> None:
    rep = audit_matched_cohort_transfer(
        source_entities={"VHL"},
        destination_entities={"VHL", "CRBN"},
        missing_critical_targets={"CRBN"},
    )
    assert "CRBN" in list(rep["missing_critical_targets"])  # type: ignore[arg-type]
    assert rep["complete_critical_coverage"] is False


@pytest.mark.parametrize(
    "obs_layer,claimed",
    list(GENOMIC_BOUNDARY_REFUSALS.keys()),
)
def test_all_9_genomic_boundary_refusals_enforced(obs_layer: str, claimed: str) -> None:
    res = audit_genomic_and_faers_boundary(obs_layer, claimed)
    assert res["admitted"] is False
    assert str(res["rule"]).startswith("SEP-")


@pytest.mark.parametrize(
    "role_cod,expect_admitted",
    [("PS", True), ("SS", False), ("C", False), ("I", False), ("DN", False)],
)
def test_openfda_faers_role_cod_primary_suspect_enforcement(role_cod: str, expect_admitted: bool) -> None:
    res = audit_genomic_and_faers_boundary(
        "adverse_event_reports",
        "primary_suspect_attribution",
        faers_role_cod=role_cod,
    )
    assert bool(res["admitted"]) is expect_admitted


@pytest.mark.parametrize(
    "ab_losses,bb_losses,expect_degrades",
    [
        ([0.55, 0.60, 0.58], [0.30, 0.32, 0.31], True),
        ([0.25, 0.24, 0.26], [0.30, 0.32, 0.31], False),
        ([0.90, 0.85, 0.95], [0.40, 0.42, 0.38], True),
    ],
)
def test_compute_transport_penalty_sign_and_magnitude(
    ab_losses: list[float],
    bb_losses: list[float],
    expect_degrades: bool,
) -> None:
    out = compute_transport_penalty(ab_losses, bb_losses)
    assert bool(out["degrades_under_transport"]) is expect_degrades
