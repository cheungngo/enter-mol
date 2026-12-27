"""Scientific Identifiability Engine (SIE): exact observational fibres, minimax lower bounds,
interval-certified separation, empirical moduli of continuity, and counterexample witnesses."""

from entermol.identifiability.ambiguity import evaluate_representation_identifiability
from entermol.identifiability.counterexamples import CounterexampleWitness, witness_from_fibre_collision
from entermol.identifiability.fibres import (
    ExactFibreAuditSummary,
    FibreRecord,
    FibreWitness,
    audit_exact_fibres,
    audit_exact_fibres_detailed,
)
from entermol.identifiability.lower_bounds import (
    compute_interval_certified_separation,
    compute_minimax_ambiguity_lower_bound,
)
from entermol.identifiability.modulus import (
    ModulusCertificateKind,
    ModulusCurvePoint,
    compute_empirical_modulus_curve,
)

__all__ = [
    "CounterexampleWitness",
    "ExactFibreAuditSummary",
    "FibreRecord",
    "FibreWitness",
    "ModulusCertificateKind",
    "ModulusCurvePoint",
    "audit_exact_fibres",
    "audit_exact_fibres_detailed",
    "compute_empirical_modulus_curve",
    "compute_interval_certified_separation",
    "compute_minimax_ambiguity_lower_bound",
    "evaluate_representation_identifiability",
    "witness_from_fibre_collision",
]
