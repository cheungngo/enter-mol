"""Scientific evidence system: 10 separation rules, contradiction detection, typed premise lineage, and problem bars."""

from entermol.evidence.claims.separation import (
    SEPARATION_RULES,
    SeparationRule,
    SeparationRuleEngine,
    SeparationViolation,
)
from entermol.evidence.contradictions.detector import ContradictionDetector, ContradictionReport
from entermol.evidence.lineage.graph import PremiseClosureEngine
from entermol.evidence.verification.problem_ledger import ProblemBarLedger, evaluate_pilot_formula

__all__ = [
    "ContradictionDetector",
    "ContradictionReport",
    "PremiseClosureEngine",
    "ProblemBarLedger",
    "SEPARATION_RULES",
    "SeparationRule",
    "SeparationRuleEngine",
    "SeparationViolation",
    "evaluate_pilot_formula",
]
