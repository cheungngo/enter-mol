"""Flat module alias for EnterMol's 40 executable separation rules (SEP-001..SEP-040)."""
from entermol.evidence.claims.separation import (
    SEPARATION_RULES,
    SEPARATION_RULES_BY_ID,
    SeparationRule,
    SeparationRuleEngine,
    SeparationViolation,
)

__all__ = [
    "SEPARATION_RULES",
    "SEPARATION_RULES_BY_ID",
    "SeparationRule",
    "SeparationRuleEngine",
    "SeparationViolation",
]
