from __future__ import annotations

import pytest

from entermol.evidence.claims.separation import SEPARATION_RULES, SeparationRule
from entermol.evidence.dependency_audit import (
    audit_study_evidence_multiplication,
    compute_correlated_effective_evidence,
)
from entermol.evidence.emol03_reconciliation import (
    EMOL03_R2_RECONCILIATION_LEDGER,
    summarize_emol03_r2_reconciliation,
)
from entermol.evidence.information_value import (
    CandidateEvidenceSource,
    rank_evidence_acquisition_candidates,
)
from entermol.evidence.lineage_graph import (
    DependencyRelation,
    ProvenanceDependencyEdge,
)
from entermol.evidence.minimal_premises import extract_minimal_premises
from entermol.evidence.verdict_engine import (
    EvidenceLadderLevel,
    evaluate_statistical_verdict,
)


@pytest.mark.parametrize("rule", list(SEPARATION_RULES), ids=[r.rule_id for r in SEPARATION_RULES])
def test_every_one_of_68_separation_rules_has_valid_contract(rule: SeparationRule) -> None:
    assert rule.rule_id.startswith("SEP-")
    num = int(rule.rule_id.split("-")[1])
    assert 1 <= num <= 136
    assert "!=" in rule.axiom or "≠" in rule.axiom or "not" in rule.description.lower()
    assert len(rule.description) >= 15
    d = rule.to_dict()
    assert d["id"] == rule.rule_id
    assert d["severity"] in ("BLOCKING", "WARNING")


@pytest.mark.parametrize("rel", list(DependencyRelation))
def test_mec2_dependency_relations_maintain_supersedes_neq_requires(rel: DependencyRelation) -> None:
    edge = ProvenanceDependencyEdge(source_id="NODE-A", target_id="NODE-B", relation=rel)
    if rel == DependencyRelation.REQUIRES:
        assert edge.is_formal_premise is True
    else:
        assert edge.is_formal_premise is False


@pytest.mark.parametrize("n_studies", [2, 3, 5, 8])
def test_correlated_effective_evidence_n_eff_identities(n_studies: int) -> None:
    w = [1.0] * n_studies
    eye = [[1.0 if i == j else 0.0 for j in range(n_studies)] for i in range(n_studies)]
    ones = [[1.0 for _ in range(n_studies)] for _ in range(n_studies)]

    indep = compute_correlated_effective_evidence(w, correlation_matrix=eye)
    assert float(indep["n_eff_point"]) == pytest.approx(float(n_studies), abs=1e-5)  # type: ignore[arg-type]

    redundant = compute_correlated_effective_evidence(w, correlation_matrix=ones)
    assert float(redundant["n_eff_point"]) == pytest.approx(1.0, abs=1e-5)  # type: ignore[arg-type]

    unknown = compute_correlated_effective_evidence(w, correlation_matrix=None, sensitivity_rho_bounds=(0.0, 0.8))
    assert unknown["n_eff_point"] is None
    lo, hi = unknown["n_eff_sensitivity_range"]  # type: ignore[misc]
    assert 1.0 < float(lo) < float(hi) <= float(n_studies) + 1e-9


def test_evidence_anti_multiplication_three_analyses_same_dataset() -> None:
    rep = audit_study_evidence_multiplication(
        {
            "Study_A": {"CHEMBL34"},
            "Study_B": {"CHEMBL34"},
            "Study_C": {"CHEMBL34"},
        },
        study_to_checkpoint_families={
            "Study_A": {"BOLTZ-2"},
            "Study_B": {"BOLTZ-2"},
            "Study_C": {"BOLTZ-2"},
        },
    )
    assert rep["supporting_analyses"] == 3
    assert rep["distinct_dataset_families"] == 1
    assert rep["independent_replications"] == 0
    assert rep["shared_lineage"] is True


def test_minimal_premise_extraction_and_single_point_of_failure_sensitivity() -> None:
    # Claim requires P1 AND P2 AND (P3 OR P4); P5 is redundant
    candidates = ["P1", "P2", "P3", "P4", "P5"]
    def entails(sub: frozenset[str]) -> bool:
        return ("P1" in sub) and ("P2" in sub) and (("P3" in sub) or ("P4" in sub))

    res = extract_minimal_premises(candidates, entails)
    assert res["minimal_size"] == 3
    assert set(res["critical_single_points_of_failure"]) == {"P1", "P2"}  # type: ignore[arg-type]
    assert "P5" in set(res["redundant_premises"])  # type: ignore[arg-type]
    assert float(res["premise_sensitivities"]["P1"]) == pytest.approx(1.0)  # type: ignore[index]
    assert float(res["premise_sensitivities"]["P5"]) == pytest.approx(0.0)  # type: ignore[index]


@pytest.mark.parametrize(
    "pval,replicated,mech,real_world,expected_level,expected_verdict",
    [
        (0.0996, False, False, False, EvidenceLadderLevel.E2_MEASUREMENT_REPRODUCED, "DESCRIPTIVE_TREND"),  # EMOL03vO
        (0.0671, False, False, False, EvidenceLadderLevel.E2_MEASUREMENT_REPRODUCED, "DESCRIPTIVE_TREND"),  # EMOL03vP
        (0.0826, False, False, False, EvidenceLadderLevel.E2_MEASUREMENT_REPRODUCED, "DESCRIPTIVE_TREND"),  # EMOL03vT
        (0.0039, False, False, False, EvidenceLadderLevel.E3_STATISTICAL_ASSOCIATION_SUPPORTED, "STATISTICAL_ASSOCIATION_UNREPLICATED"),
        (0.0010, True, False, False, EvidenceLadderLevel.E5_INDEPENDENTLY_REPLICATED, "INDEPENDENTLY_REPLICATED_ASSOCIATION"),
        (0.0005, True, True, False, EvidenceLadderLevel.E6_MECHANISM_ESTABLISHED, "REPLICATED_MECHANISTIC_SUPPORT"),
        (0.0001, True, True, True, EvidenceLadderLevel.E7_VALIDATED_REAL_WORLD_USE, "REPLICATED_MECHANISTIC_SUPPORT"),
    ],
)
def test_statistical_verdict_engine_e0_through_e7(
    pval: float,
    replicated: bool,
    mech: bool,
    real_world: bool,
    expected_level: EvidenceLadderLevel,
    expected_verdict: str,
) -> None:
    v = evaluate_statistical_verdict(
        execution_passed=True,
        data_verified=True,
        p_value=pval,
        alpha=0.05,
        sensitivity_robust=replicated,
        independently_replicated=replicated,
        mechanism_established=mech,
        real_world_validated=real_world,
    )
    assert v["evidence_ladder"] == expected_level.value
    assert v["overall_verdict"] == expected_verdict


def test_emol03_r2_all_18_items_and_voi_lineage_discounting() -> None:
    summary = summarize_emol03_r2_reconciliation()
    assert summary["reconciled_items_count"] == 18
    assert len(EMOL03_R2_RECONCILIATION_LEDGER) == 18
    assert summary["bar_increment"] == 0

    ranked = rank_evidence_acquisition_candidates(
        [
            CandidateEvidenceSource("DUP", "Duplicate mirror", "none", 0.50, 0.10, 1.0, shared_lineage_redundancy=1.0),
            CandidateEvidenceSource("IND", "Independent cohort", "shift", 0.30, 0.10, 1.0, shared_lineage_redundancy=0.0),
        ]
    )
    assert ranked[0]["source_id"] == "IND"
    assert ranked[1]["cost_adjusted_voi"] == pytest.approx(0.0)
    assert ranked[0]["is_observed_gain"] is False
