"""Enter Molecular Evidence Calculus (`EMC-I`..`EMC-XII`, `ENTER-MOL-Λ7`) & Contract-Checked `TRACE` 3.0."""
from entermol.calculus.ambiguity import (
    assouad_hypercube_sar_lower_bound,
    audit_lineage_tree_broadcast_ambiguity,
    discrete_tv_ambiguity_bound,
    empirical_sample_ambiguity_bound,
    unbinned_empirical_ambiguity_audit,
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
    SOURCE_VERIFICATION_LEVELS,
    AlgorithmContract,
    ScientificStatus,
    SourceVerificationLevel,
    verify_algorithm_contracts,
)
from entermol.calculus.diagnostic_synthesis import (
    HolderStageSpec,
    audit_three_ledger_assay_accounting,
    propagate_compositional_holder_uncertainty,
    verify_trace_certificate_offline,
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
    schedule_dag_makespan_audit,
)
from entermol.calculus.invariance import (
    audit_basis_truncation_tail,
    audit_o3_chirality_and_reflection,
    audit_scalar_invariance,
    audit_so3_force_equivariance,
)
from entermol.calculus.noncommutativity import (
    audit_censor_clamp_vs_log_transform_noncommutativity,
    audit_deduplicate_vs_split_noncommutativity,
    evaluate_operator_commutator,
)
from entermol.calculus.observation_preserving_repair import compute_observation_preserving_repair
from entermol.calculus.observations import (
    ObservationStage,
    audit_deletion_trace_conditioning,
    audit_observation_channel,
    audit_stochastic_hellinger_cascade,
    optimal_empirical_recovery_risk,
)
from entermol.calculus.quotient_lattice import (
    MolecularIdentityRecord,
    audit_gauge_orbit_readout_closure,
    build_molecular_quotient_lattice,
    compute_policy_key,
)
from entermol.calculus.recovery import (
    EMRL_CANONICAL_RUNGS,
    audit_linear_operator_recoverability,
    compute_recoverability_deficit,
    evaluate_resolution_ladder,
    fannes_audenaert_petz_continuity_bounds,
)
from entermol.calculus.resolution_stability import audit_resolution_dependent_stability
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
from entermol.calculus.workflow_confluence import audit_workflow_confluence

ENTER_CALCULUS_PRINCIPLES_CROSSWALK: dict[str, dict[str, str]] = {
    "Math01-A": {"principle": "Invariance of one quantity need not preserve another constraint", "emc_algorithm": "EMIT 2.0 (audit_so3_force_equivariance & chirality)"},
    "Math01-B": {"principle": "Lower bounds and explicit conditions under which they remain valid", "emc_algorithm": "EMOC & SIE 2.1 (population_guarantee=False)"},
    "Math02-A": {"principle": "Retained scalar observation need not recover complete underlying vector", "emc_algorithm": "EMOC 2.1 & MSQ 2.0"},
    "Math02-B": {"principle": "Distinguishability and Kesten-Stigum tree broadcast retention", "emc_algorithm": "EMAB 2.1 (lineage & m_replicates Hellinger bound)"},
    "Math02-C": {"principle": "Bayes discrimination error and Assouad hypercube minimax lower bound", "emc_algorithm": "EMAB 2.1 (Helstrom & Assouad SAR bound)"},
    "Math03-A": {"principle": "Optimal allocation under fixed information-transfer or dual budgets", "emc_algorithm": "EMRA 2.1 (dual-budget submodular knapsack)"},
    "Math03-D": {"principle": "Competing recovery requirements and limitations of simultaneous recovery", "emc_algorithm": "EMIBA & Hard-Gated Interval Pareto 4.0"},
    "Em07-B": {"principle": "Exact identifiability does not imply stable noisy minimax recovery", "emc_algorithm": "ALG-NRR-1 & ALG-BNF-1 & MRD 2.1"},
    "Em13-A": {"principle": "Nuisance-projected target observability via orthogonal projection & Schur Fisher", "emc_algorithm": "ALG-NPTO-1 & ALG-VOI-2"},
    "Res-Supply-A": {"principle": "Minimum missing evidence supply vs adaptive reprocessing impossibility", "emc_algorithm": "ALG-MSEC-1"},
    "Math08-A": {"principle": "Three-axis ancestor-propagated verification lattice and claim robustness", "emc_algorithm": "ALG-PARETO-4 & ALG-SCRF-1"},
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
    "HolderStageSpec",
    "MolecularIdentityRecord",
    "ObservationStage",
    "PremiseCheckItem",
    "RegisteredCounterexampleWitness",
    "SOURCE_VERIFICATION_LEVELS",
    "ScientificStatus",
    "SourceVerificationLevel",
    "TRACE",
    "TraceCertificateReport",
    "TraceProblem",
    "allocate_scientific_resources",
    "assouad_hypercube_sar_lower_bound",
    "audit_basis_truncation_tail",
    "audit_censor_clamp_vs_log_transform_noncommutativity",
    "audit_deduplicate_vs_split_noncommutativity",
    "audit_deletion_trace_conditioning",
    "audit_gauge_orbit_readout_closure",
    "audit_information_bottleneck",
    "audit_lineage_tree_broadcast_ambiguity",
    "audit_linear_operator_recoverability",
    "audit_o3_chirality_and_reflection",
    "audit_observation_channel",
    "audit_resolution_dependent_stability",
    "audit_scalar_invariance",
    "audit_so3_force_equivariance",
    "audit_stochastic_hellinger_cascade",
    "audit_three_ledger_assay_accounting",
    "audit_workflow_confluence",
    "build_molecular_quotient_lattice",
    "challenge_universal_statement",
    "compute_observation_preserving_repair",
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
    "fannes_audenaert_petz_continuity_bounds",
    "find_counterexamples",
    "host_premise_state",
    "load_trace_observations",
    "minimize_counterexample",
    "optimal_empirical_recovery_risk",
    "propagate_compositional_holder_uncertainty",
    "resolve_executable_formula",
    "schedule_dag_makespan_audit",
    "select_numeric_bound",
    "unbinned_empirical_ambiguity_audit",
    "validate_distribution",
    "verify_algorithm_contracts",
    "verify_all_executable_formulas",
    "verify_trace_certificate_offline",
]
