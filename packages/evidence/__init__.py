"""Molecular Evidence Calculus 2.0 (MEC 2.0): 68 separation rules, EMOL03_R2 reconciliation,
host compatibility, 15-relation dependency graphs, matrix n_eff, minimal-premise extraction,
verdict engine (E0..E7), information-value VOI_c, conditional bridges, and open problem ledgers."""

from entermol.evidence.bridge_contracts import BridgeEvaluationReport, evaluate_bridge
from entermol.evidence.claims.separation import (
    SEPARATION_RULES,
    SEPARATION_RULES_BY_ID,
    SeparationRule,
    SeparationRuleEngine,
    SeparationViolation,
)
from entermol.evidence.contradictions.detector import ContradictionDetector, ContradictionReport
from entermol.evidence.dependency_audit import (
    audit_study_evidence_multiplication,
    compute_correlated_effective_evidence,
)
from entermol.evidence.emol03_reconciliation import (
    EMOL03_R2_RECONCILIATION_LEDGER,
    MOLECULEACE_8_TARGET_EMOL03_BASELINE,
    Emol03ReconciliationItem,
    summarize_emol03_r2_reconciliation,
)
from entermol.evidence.host_compatibility import (
    HostCompatibilityDecision,
    HostCompatibilityReport,
    ScientificHost,
    ScientificHostCompatibilityEngine,
)
from entermol.evidence.information_value import (
    CandidateEvidenceSource,
    rank_evidence_acquisition_candidates,
)
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.evidence.lineage_graph import DependencyRelation, ProvenanceDependencyEdge
from entermol.evidence.minimal_premises import extract_minimal_premises
from entermol.evidence.verdict_engine import EvidenceLadderLevel, evaluate_statistical_verdict
from entermol.evidence.verification.problem_ledger import (
    MilestoneSpec,
    ProblemBarLedger,
    evaluate_pilot_formula,
    problem_progress,
)
from entermol.evidence.witness import SuppliedReportAssessment, evaluate_witness_vs_reconstruction

__all__ = [
    "BridgeEvaluationReport",
    "CandidateEvidenceSource",
    "ContradictionDetector",
    "ContradictionReport",
    "DependencyRelation",
    "EMOL03_R2_RECONCILIATION_LEDGER",
    "Emol03ReconciliationItem",
    "EvidenceLadderLevel",
    "HostCompatibilityDecision",
    "HostCompatibilityReport",
    "MOLECULEACE_8_TARGET_EMOL03_BASELINE",
    "MilestoneSpec",
    "PremiseClosureEngine",
    "ProblemBarLedger",
    "ProvenanceDependencyEdge",
    "SEPARATION_RULES",
    "SEPARATION_RULES_BY_ID",
    "ScientificHost",
    "ScientificHostCompatibilityEngine",
    "SeparationRule",
    "SeparationRuleEngine",
    "SeparationViolation",
    "SuppliedReportAssessment",
    "audit_study_evidence_multiplication",
    "compute_correlated_effective_evidence",
    "evaluate_bridge",
    "evaluate_pilot_formula",
    "evaluate_statistical_verdict",
    "evaluate_witness_vs_reconstruction",
    "extract_minimal_premises",
    "problem_progress",
    "rank_evidence_acquisition_candidates",
    "summarize_emol03_r2_reconciliation",
]
