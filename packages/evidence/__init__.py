"""Molecular Evidence Calculus (MEC): 40 separation rules, host compatibility, non-transitive premise closure,
conditional scientific bridge contracts, witness vs reconstruction, contradiction detection, and problem bars."""

from entermol.evidence.bridge_contracts import BridgeEvaluationReport, evaluate_bridge
from entermol.evidence.claims.separation import (
    SEPARATION_RULES,
    SEPARATION_RULES_BY_ID,
    SeparationRule,
    SeparationRuleEngine,
    SeparationViolation,
)
from entermol.evidence.contradictions.detector import ContradictionDetector, ContradictionReport
from entermol.evidence.host_compatibility import (
    HostCompatibilityDecision,
    HostCompatibilityReport,
    ScientificHost,
    ScientificHostCompatibilityEngine,
)
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.evidence.verification.problem_ledger import (
    MilestoneSpec,
    ProblemBarLedger,
    evaluate_pilot_formula,
    problem_progress,
)
from entermol.evidence.witness import SuppliedReportAssessment, evaluate_witness_vs_reconstruction

__all__ = [
    "BridgeEvaluationReport",
    "ContradictionDetector",
    "ContradictionReport",
    "HostCompatibilityDecision",
    "HostCompatibilityReport",
    "MilestoneSpec",
    "PremiseClosureEngine",
    "ProblemBarLedger",
    "SEPARATION_RULES",
    "SEPARATION_RULES_BY_ID",
    "ScientificHost",
    "ScientificHostCompatibilityEngine",
    "SeparationRule",
    "SeparationRuleEngine",
    "SeparationViolation",
    "SuppliedReportAssessment",
    "evaluate_bridge",
    "evaluate_pilot_formula",
    "evaluate_witness_vs_reconstruction",
    "problem_progress",
]
