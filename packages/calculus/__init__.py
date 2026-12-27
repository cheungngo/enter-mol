"""Enter Molecular Evidence Calculus (`EMC-I`..`EMC-XII`, `ENTER-MOL-Λ6`) & Contract-Checked `TRACE` 2.0."""
from entermol.calculus.ambiguity import (
    discrete_tv_ambiguity_bound,
    empirical_sample_ambiguity_bound,
    validate_distribution,
)
from entermol.calculus.closure import (
    BUILT_IN_COUNTEREXAMPLES,
    PremiseCheckItem,
    RegisteredCounterexampleWitness,
    challenge_universal_statement,
    evaluate_claim_counterexamples,
    evaluate_closure_deficit,
    find_counterexamples,
    minimize_counterexample,
)
from entermol.calculus.contracts import (
    ALGORITHM_CONTRACTS,
    ENTER_GROK_EXECUTABLE_PRINCIPLES,
    AlgorithmContract,
    ScientificStatus,
    verify_algorithm_contracts,
)
from entermol.calculus.fibres import (
    empirical_binary_01_bound,
    empirical_l1_bound,
    empirical_squared_bound,
)
from entermol.calculus.formula_registry import (
    evaluate_executable_formula,
    resolve_executable_formula,
    verify_all_executable_formulas,
)
from entermol.calculus.information import (
    CandidateAnalysisTask,
    allocate_scientific_resources,
    audit_information_bottleneck,
)
from entermol.calculus.invariance import (
    audit_scalar_invariance,
    audit_so3_force_equivariance,
)
from entermol.calculus.noncommutativity import (
    audit_censor_clamp_vs_log_transform_noncommutativity,
    audit_deduplicate_vs_split_noncommutativity,
    evaluate_operator_commutator,
)
from entermol.calculus.observations import (
    ObservationStage,
    audit_observation_channel,
    optimal_empirical_recovery_risk,
)
from entermol.calculus.quotient_lattice import (
    MolecularIdentityRecord,
    build_molecular_quotient_lattice,
    compute_policy_key,
)
from entermol.calculus.recovery import (
    EMRL_CANONICAL_RUNGS,
    compute_recoverability_deficit,
    evaluate_resolution_ladder,
)
from entermol.calculus.trace import (
    CoverageEvidence,
    TRACE,
    TraceCertificateReport,
    TraceProblem,
    evidence_status,
    exact_categorical_observations,
    exact_observations,
    host_premise_state,
    load_trace_observations,
    select_numeric_bound,
)

ENTER_CALCULUS_PRINCIPLES_CROSSWALK: dict[str, dict[str, str]] = {
    "Math01-A": {"principle": "Invariance of one quantity need not preserve another constraint", "emc_algorithm": "EMIT (audit_so3_force_equivariance)"},
    "Math01-B": {"principle": "Lower bounds and explicit conditions under which they remain valid", "emc_algorithm": "EMOC & SIE 2.1 (population_guarantee=False)"},
    "Math02-A": {"principle": "Retained scalar observation need not recover complete underlying vector", "emc_algorithm": "EMOC & MSQ (Molecular State Quotient)"},
    "Math02-B": {"principle": "Distinguishability and information retention over repeated IID observations", "emc_algorithm": "EMAB (m_replicates Hellinger bound)"},
    "Math02-C": {"principle": "Equal-prior Bayes discrimination error and minimax lower bound", "emc_algorithm": "EMAB (e_Bayes = (1 - TV(P0, P1)) / 2)"},
    "Math03-A": {"principle": "Optimal allocation under a fixed information-transfer or compute budget", "emc_algorithm": "EMRA (submodular budget knapsack)"},
    "Math03-D": {"principle": "Competing recovery requirements and limitations of simultaneous recovery", "emc_algorithm": "EMIBA & Hard-Gated Interval Pareto 3.0"},
}

__all__ = [
    "ALGORITHM_CONTRACTS",
    "AlgorithmContract",
    "BUILT_IN_COUNTEREXAMPLES",
    "CandidateAnalysisTask",
    "CoverageEvidence",
    "EMRL_CANONICAL_RUNGS",
    "ENTER_CALCULUS_PRINCIPLES_CROSSWALK",
    "ENTER_GROK_EXECUTABLE_PRINCIPLES",
    "MolecularIdentityRecord",
    "ObservationStage",
    "PremiseCheckItem",
    "RegisteredCounterexampleWitness",
    "ScientificStatus",
    "TRACE",
    "TraceCertificateReport",
    "TraceProblem",
    "allocate_scientific_resources",
    "audit_censor_clamp_vs_log_transform_noncommutativity",
    "audit_deduplicate_vs_split_noncommutativity",
    "audit_information_bottleneck",
    "audit_observation_channel",
    "audit_scalar_invariance",
    "audit_so3_force_equivariance",
    "build_molecular_quotient_lattice",
    "challenge_universal_statement",
    "compute_policy_key",
    "compute_recoverability_deficit",
    "discrete_tv_ambiguity_bound",
    "empirical_binary_01_bound",
    "empirical_l1_bound",
    "empirical_sample_ambiguity_bound",
    "empirical_squared_bound",
    "evaluate_claim_counterexamples",
    "evaluate_closure_deficit",
    "evaluate_executable_formula",
    "evaluate_operator_commutator",
    "evaluate_resolution_ladder",
    "evidence_status",
    "exact_categorical_observations",
    "exact_observations",
    "find_counterexamples",
    "host_premise_state",
    "load_trace_observations",
    "minimize_counterexample",
    "optimal_empirical_recovery_risk",
    "resolve_executable_formula",
    "select_numeric_bound",
    "validate_distribution",
    "verify_algorithm_contracts",
    "verify_all_executable_formulas",
]
