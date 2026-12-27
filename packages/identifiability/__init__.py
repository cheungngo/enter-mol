"""Scientific Identifiability Engine 2.0 (SIE 2.0): exact observational fibres, loss-specific bounds
(B_inf, B_2/RMSE, B_1/MAE, B_01), interval/censored bounds, R0..R6 multiscale refinement & gain matrices,
collision taxonomy, quantile moduli of continuity, and counterexample witnesses."""

from entermol.identifiability.ambiguity import evaluate_representation_identifiability
from entermol.identifiability.collision_taxonomy import classify_collision_cause
from entermol.identifiability.counterexamples import CounterexampleWitness, witness_from_fibre_collision
from entermol.identifiability.fibres import (
    ExactFibreAuditSummary,
    FibreRecord,
    FibreWitness,
    audit_exact_fibres,
    audit_exact_fibres_detailed,
)
from entermol.identifiability.interval_bounds import audit_interval_fibres
from entermol.identifiability.loss_bounds import FibreStats, audit_categorical_fibres, audit_fibres
from entermol.identifiability.lower_bounds import (
    compute_interval_certified_separation,
    compute_minimax_ambiguity_lower_bound,
)
from entermol.identifiability.modulus import (
    ModulusCertificateKind,
    ModulusCurvePoint,
    compute_empirical_modulus_curve,
)
from entermol.identifiability.multiscale import (
    REPRESENTATION_HIERARCHY_SPECS,
    verify_partition_refinement,
)
from entermol.identifiability.representation_gain import compute_identifiability_gain_matrix
from entermol.identifiability.sensitivity import compute_quantile_modulus_curve

__all__ = [
    "CounterexampleWitness",
    "ExactFibreAuditSummary",
    "FibreRecord",
    "FibreStats",
    "FibreWitness",
    "ModulusCertificateKind",
    "ModulusCurvePoint",
    "REPRESENTATION_HIERARCHY_SPECS",
    "audit_categorical_fibres",
    "audit_exact_fibres",
    "audit_exact_fibres_detailed",
    "audit_fibres",
    "audit_interval_fibres",
    "classify_collision_cause",
    "compute_empirical_modulus_curve",
    "compute_identifiability_gain_matrix",
    "compute_interval_certified_separation",
    "compute_minimax_ambiguity_lower_bound",
    "compute_quantile_modulus_curve",
    "evaluate_representation_identifiability",
    "verify_partition_refinement",
    "witness_from_fibre_collision",
]
