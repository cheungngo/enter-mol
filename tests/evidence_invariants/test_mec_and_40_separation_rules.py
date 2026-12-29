from __future__ import annotations

import pytest

from entermol.core import (
    ArtifactIdentity,
    BridgeRequirement,
    ConditionalBridgeContract,
    ConnectionEdge,
    EdgeKind,
    EpistemicInvariantError,
    EpistemicObjectRole,
    EvidenceClass,
    EvidenceVector,
    HostCompatibilityDecision,
    HostEvaluationSpec,
    HostObservationSpec,
    HostProvenanceSpec,
    HypothesisRecord,
    ScientificClaim,
    ScientificHost,
    ScientificHostCompatibilityEngine,
)
from entermol.evidence import (
    SEPARATION_RULES,
    PremiseClosureEngine,
    SeparationRuleEngine,
    evaluate_bridge,
    evaluate_pilot_formula,
    evaluate_witness_vs_reconstruction,
)


def test_all_40_separation_rules_registered() -> None:
    assert len(SEPARATION_RULES) == 136
    ids = [r.rule_id for r in SEPARATION_RULES]
    assert ids[0] == "SEP-001"
    assert ids[-1] == "SEP-136"
    assert len(set(ids)) == 136


def test_prediction_is_not_measurement() -> None:
    engine = SeparationRuleEngine()
    illegal = ScientificClaim(
        id="CLAIM-TEST-PRED",
        statement="Model predicted binding pose.",
        claim_type="model_prediction",
        paper_id="PAPER-0002",
        location="Test",
        evidence_class=EvidenceClass.MEASURED,
    )
    violations = engine.audit_claim(illegal)
    assert any(v.rule_id == "SEP-001" for v in violations)


def test_registered_paper_is_not_reproduction() -> None:
    engine = SeparationRuleEngine()
    illegal = ScientificClaim(
        id="CLAIM-TEST-REPRO",
        statement="Author reported benchmark metric.",
        claim_type="benchmark",
        paper_id="PAPER-0002",
        location="Table 1",
        evidence_class=EvidenceClass.REPRODUCED,
        independent_validation="pending",
    )
    violations = engine.audit_claim(illegal)
    assert any(v.rule_id == "SEP-008" for v in violations)


def test_source_dependency_is_not_premise_and_successor_does_not_inherit_claim() -> None:
    edges = [
        ConnectionEdge(
            edge_id="E-SRC",
            source_id="PAPER-B",
            target_id="PAPER-A",
            kind=EdgeKind.SOURCE_DEPENDENCY,
            rationale="Paper A cites Paper B.",
        ),
        ConnectionEdge(
            edge_id="E-SUP",
            source_id="MODEL-V2",
            target_id="MODEL-V1",
            kind=EdgeKind.SUPERSEDES,
            rationale="V2 supersedes V1.",
        ),
        ConnectionEdge(
            edge_id="E-PRE-NO-PASSAGE",
            source_id="PAPER-C",
            target_id="PAPER-A",
            kind=EdgeKind.DECLARED_PREREQUISITE,
            rationale="Missing verified passage.",
            verified_passage_id=None,
        ),
        ConnectionEdge(
            edge_id="E-PRE-OK",
            source_id="PAPER-D",
            target_id="PAPER-A",
            kind=EdgeKind.DECLARED_PREREQUISITE,
            rationale="Explicit prerequisite with passage.",
            verified_passage_id="PAPER-D-P1",
        ),
    ]
    closure = PremiseClosureEngine(edges)
    direct = closure.admitted_direct_premises("PAPER-A")
    assert direct["admitted"] == ["PAPER-D"]
    assert "PAPER-B" not in closure.admissible_premises("PAPER-A")
    assert "PAPER-C" not in closure.admissible_premises("PAPER-A")
    # Successor edge never becomes a premise
    assert closure.admissible_premises("MODEL-V1") == []
    assert closure.admissible_premises("MODEL-V2") == []


def test_bridge_requires_declared_evidence_and_proposal_cannot_increment_bar() -> None:
    br = ConditionalBridgeContract(
        id="BRIDGE-TEST-1",
        title="Pose to Clinical",
        source_claim_type="POSE_CONFIDENCE",
        destination_claim_type="CLINICAL_EFFICACY",
        host_id="HOST-0003",
        requirements=[
            BridgeRequirement(id="REQ-1", description="Wet-lab Kd", status="UNKNOWN"),
            BridgeRequirement(id="REQ-2", description="Phase III trial", status="UNKNOWN"),
        ],
        explicitly_refused=["Clinical effectiveness"],
    )
    res_unres = evaluate_bridge(br).value
    assert res_unres.status == "UNRESOLVED"
    assert res_unres.bar_increment == 0

    res_pending = evaluate_bridge(br, {"REQ-1": "SATISFIED", "REQ-2": "SATISFIED"}).value
    assert res_pending.status == "CONDITIONS_MET_PENDING_REVIEW"

    hyp = HypothesisRecord(
        id="HYP-TEST-0005",
        title="Ambiguity test",
        category="identifiability",
        held_fixed=["2D fingerprint"],
        asserted="Minimax floor",
        explicitly_refused=["Promotion"],
        pilot_formula_id="representation_ambiguity_minimax",
        pilot_default_params={"fibre_diameter": 4.0},
    )
    pilot = evaluate_pilot_formula(hyp, {"fibre_diameter": 6.0})
    assert pilot["calculated_value"] == 3.0
    assert pilot["bar_increment"] == 0
    assert pilot["promoted"] is False


def test_six_dimensional_evidence_vector_refuses_scalar_collapse() -> None:
    vec = EvidenceVector()
    with pytest.raises(EpistemicInvariantError):
        vec.scalar_confidence_score()


def test_scientific_host_compatibility_decisions() -> None:
    engine = ScientificHostCompatibilityEngine()
    h1 = ScientificHost(
        host_id="H1",
        entity_type="atomistic_benchmark",
        observation=HostObservationSpec(
            endpoint="relative_energy",
            unit="kJ/mol",
            reference_convention="anchor_0",
            level_of_theory="wB97M-V",
        ),
        evaluation=HostEvaluationSpec(dataset_version="1.0", split_id="s1", metric_version="m1"),
        provenance=HostProvenanceSpec(source_id="PAPER-0101"),
    )
    assert engine.compare(h1, h1).value.decision == HostCompatibilityDecision.IDENTICAL_HOST

    # Convertible unit -> COMPATIBLE_HOST with unit_conversion_required=True
    h_kcal = h1.model_copy(
        update={
            "id": "H2",
            "observation": h1.observation.model_copy(update={"unit": "kcal/mol"}),
        }
    )
    rep_conv = engine.compare(h1, h_kcal).value
    assert rep_conv.decision == HostCompatibilityDecision.COMPATIBLE_HOST
    assert rep_conv.unit_conversion_required is True

    # Different DFT level of theory -> INCOMPATIBLE_HOST
    h_pbe = h1.model_copy(
        update={
            "id": "H3",
            "observation": h1.observation.model_copy(update={"level_of_theory": "PBE-D3"}),
        }
    )
    assert engine.compare(h1, h_pbe).value.decision == HostCompatibilityDecision.INCOMPATIBLE_HOST

    # Missing metric_version -> INSUFFICIENT_METADATA
    h_inc = h1.model_copy(
        update={
            "id": "H4",
            "evaluation": h1.evaluation.model_copy(update={"metric_version": None}),
        }
    )
    assert engine.compare(h1, h_inc).value.decision == HostCompatibilityDecision.INSUFFICIENT_METADATA


def test_witness_vs_complete_reconstruction_and_interface_contract() -> None:
    contract_id = ArtifactIdentity.from_payload(
        "ART-CONTRACT",
        "host_interface",
        {"spec": "v2"},
        role=EpistemicObjectRole.INTERFACE_CONTRACT,
    )
    rep_contract = evaluate_witness_vs_reconstruction(contract_id)
    assert rep_contract.establishes_counterexample is False
    assert rep_contract.establishes_complete_characterization is False
    assert "EMPIRICAL_REALIZATION_SUPPLIED" in rep_contract.refused_identifications

    witness_id = ArtifactIdentity.from_payload(
        "ART-WITNESS",
        "clash_counterexample",
        {"pdb": "clash"},
        role=EpistemicObjectRole.PARTIAL_WITNESS,
        host_id="HOST-0003",
    )
    rep_wit = evaluate_witness_vs_reconstruction(witness_id)
    assert rep_wit.establishes_counterexample is True
    assert rep_wit.establishes_complete_characterization is False
    assert "COMPLETE_SYSTEM_RECONSTRUCTION" in rep_wit.refused_identifications
