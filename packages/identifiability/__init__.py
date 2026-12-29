"""Scientific Identifiability Engine (`ENTER-MOL-Λ7`): exact observational fibres, loss-specific bounds,
O(k log k) interval/censored bounds (`ALG-CENS-2`), exact noisy recovery radius (`ALG-NRR-1`),
nuisance-projected target observability (`ALG-NPTO-1`), constructive non-identifiability witnesses (`ALG-NIW-1`),
linear bias-noise frontier (`ALG-BNF-1`), Fréchet–Hoeffding joint selectivity (`ALG-FHJF-1`),
and MPNN light-cone / Boolean Walsh stability (`ALG-GNN-CONE-1`)."""

from entermol.identifiability.ambiguity import evaluate_representation_identifiability
from entermol.identifiability.bias_noise_frontier import compute_linear_bias_noise_frontier
from entermol.identifiability.collision_taxonomy import classify_collision_cause
from entermol.identifiability.counterexamples import CounterexampleWitness, witness_from_fibre_collision
from entermol.identifiability.fibres import (
    ExactFibreAuditSummary,
    FibreRecord,
    FibreWitness,
    audit_exact_fibres,
    audit_exact_fibres_detailed,
)
from entermol.identifiability.frechet_joint_fibre import audit_frechet_joint_selectivity
from entermol.identifiability.interval_bounds import (
    audit_interval_fibres,
    optimal_fibre_interval_sse_ologk,
)
from entermol.identifiability.lightcone_depth import (
    audit_boolean_walsh_noise_stability,
    audit_mpnn_lightcone_receptive_field,
)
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
from entermol.identifiability.noisy_recovery import audit_noisy_scalar_recovery
from entermol.identifiability.nuisance_projection import audit_nuisance_observability
from entermol.identifiability.representation_gain import compute_identifiability_gain_matrix
from entermol.identifiability.sensitivity import compute_quantile_modulus_curve
from entermol.identifiability.witness_generator import generate_nonidentifiability_witness_pair

__all__ = [
    "CounterexampleWitness",
    "ExactFibreAuditSummary",
    "FibreRecord",
    "FibreStats",
    "FibreWitness",
    "ModulusCertificateKind",
    "ModulusCurvePoint",
    "REPRESENTATION_HIERARCHY_SPECS",
    "audit_boolean_walsh_noise_stability",
    "audit_categorical_fibres",
    "audit_exact_fibres",
    "audit_exact_fibres_detailed",
    "audit_fibres",
    "audit_frechet_joint_selectivity",
    "audit_interval_fibres",
    "audit_mpnn_lightcone_receptive_field",
    "audit_noisy_scalar_recovery",
    "audit_nuisance_observability",
    "classify_collision_cause",
    "compute_empirical_modulus_curve",
    "compute_identifiability_gain_matrix",
    "compute_interval_certified_separation",
    "compute_linear_bias_noise_frontier",
    "compute_minimax_ambiguity_lower_bound",
    "compute_quantile_modulus_curve",
    "evaluate_representation_identifiability",
    "generate_nonidentifiability_witness_pair",
    "optimal_fibre_interval_sse_ologk",
    "verify_partition_refinement",
    "witness_from_fibre_collision",
]
