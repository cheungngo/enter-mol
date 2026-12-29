"""Section 3, 9 & 11 — Enter Molecular Evidence Calculus (Λ6/Λ7) Typed Algorithm Contracts,
Source Verification Levels, and `ScientificStatus` (`ENTER-MOL-ALGORITHM-CONTRACT/3.0`).

Translates Enter Calculus Companion (`https://enter.grok.me/`) epistemic discipline into
executable preconditions, explicit mathematical assumptions, established quantities,
non-established boundaries (`does_not_establish`), source verification levels,
non-promotional analogy transfer rules (`transfer_status = "ANALOGY_DECLARED"`),
and typed failure/obstruction states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import StrEnum

from entermol.core.schemas.lifted import EpistemicInvariantError


class ScientificStatus(StrEnum):
    VERIFIED = "VERIFIED"
    CONDITIONAL = "CONDITIONAL"
    PARTIAL = "PARTIAL"
    UNEVALUATED = "UNEVALUATED"
    NOT_IDENTIFIABLE = "NOT_IDENTIFIABLE"
    INCOMPATIBLE = "INCOMPATIBLE"
    CONTRADICTED = "CONTRADICTED"
    INVALID_INPUT = "INVALID_INPUT"
    NUMERICAL_FAILURE = "NUMERICAL_FAILURE"
    DEMONSTRATION_ONLY = "DEMONSTRATION_ONLY"


class SourceVerificationLevel(StrEnum):
    """Non-total-order documentary & mathematical verification provenance levels (Λ7 Section 9.3)."""

    UNINSPECTED = "UNINSPECTED"
    CATALOGUE_METADATA_INSPECTED = "CATALOGUE_METADATA_INSPECTED"
    ABSTRACT_INSPECTED = "ABSTRACT_INSPECTED"
    THEOREM_TEXT_INSPECTED = "THEOREM_TEXT_INSPECTED"
    PROOF_INSPECTED = "PROOF_INSPECTED"
    INDEPENDENTLY_DERIVED = "INDEPENDENTLY_DERIVED"
    NUMERICALLY_REPRODUCED = "NUMERICALLY_REPRODUCED"
    FORMALLY_VERIFIED = "FORMALLY_VERIFIED"


SOURCE_VERIFICATION_LEVELS: tuple[str, ...] = tuple(lvl.value for lvl in SourceVerificationLevel)


@dataclass(frozen=True)
class AlgorithmContract:
    algorithm_id: str
    version: str
    required_inputs: tuple[str, ...]
    mathematical_assumptions: tuple[str, ...]
    required_premises: tuple[str, ...]
    established_quantities: tuple[str, ...]
    does_not_establish: tuple[str, ...]
    failure_states: tuple[str, ...]
    schema: str = "ENTER-MOL-ALGORITHM-CONTRACT/3.0"
    source_sheets: tuple[str, ...] = field(default_factory=tuple)
    source_verification_level: str = SourceVerificationLevel.INDEPENDENTLY_DERIVED.value
    transfer_status: str = "ANALOGY_DECLARED"
    is_premise: bool = False
    independent_derivation_required: bool = True
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise EpistemicInvariantError(f"AlgorithmContract {self.algorithm_id!r} violated bar_increment == 0.")
        if self.is_premise is not False:
            raise EpistemicInvariantError(f"AlgorithmContract {self.algorithm_id!r} cannot promote documentary sources to premises.")
        if self.source_verification_level not in SOURCE_VERIFICATION_LEVELS:
            raise EpistemicInvariantError(f"Unknown source_verification_level {self.source_verification_level!r}.")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


ENTER_GROK_EXECUTABLE_PRINCIPLES: tuple[dict[str, str], ...] = (
    {
        "principle": "Registered evidence only",
        "requirement": "Never substitute synthetic fixtures for missing or invalid observation files",
        "enforced_by": "TRACE.problem / load_trace_observations (SEP-081)",
    },
    {
        "principle": "Observation is not recovery",
        "requirement": "Distinguish empirical risk contrasts, curve fits, and algebraic identifiability from stable noisy recovery",
        "enforced_by": "compute_recoverability_deficit / audit_noisy_scalar_recovery / fit_hill_response_fibre (SEP-070, SEP-086, SEP-121)",
    },
    {
        "principle": "Convention is not a theorem",
        "requirement": "Representation rung ordering R0..R8 never implies sigma-algebra nesting without verification",
        "enforced_by": "evaluate_resolution_ladder / verify_partition_refinement (SEP-087, SEP-097, SEP-102)",
    },
    {
        "principle": "A cited record is not a premise",
        "requirement": "Documentary crosswalk sheets and shared-lineage mirrors remain ANALOGY_DECLARED (is_premise=False)",
        "enforced_by": "evaluate_closure_deficit / theorem_scope / MEC 2.0 (SEP-061, SEP-080, SEP-099, SEP-124)",
    },
    {
        "principle": "Distinct observation contracts",
        "requirement": "Named or conditional assay hosts require registry lookup, verified conditions, and no synthetic Host C",
        "enforced_by": "host_premise_state / align_assay_hosts / audit_disformal_host_transfer (SEP-082, SEP-083, SEP-119)",
    },
    {
        "principle": "Failed recovery is informative",
        "requirement": "Return constructive non-identifiability witnesses, missing-supply sets, and None deficits rather than clamped numbers",
        "enforced_by": "TRACE open_obstructions & witness_generator & minimum_supply (SEP-088, SEP-100, SEP-122)",
    },
    {
        "principle": "Unresolved remains unresolved",
        "requirement": "Missing, unperformed, censored, underpowered, or user-reported inputs remain UNEVALUATED/PARTIAL, never VERIFIED",
        "enforced_by": "TRACE multi-ledger & conformal_quantile_certificate (SEP-084, SEP-085, SEP-093, SEP-094, SEP-105)",
    },
    {
        "principle": "Counterexamples require witnesses",
        "requirement": "Unmatched claims return zero witnesses; candidate keyword hits are separated from verified refutations",
        "enforced_by": "challenge_universal_statement / evaluate_claim_counterexamples (SEP-091, SEP-092)",
    },
    {
        "principle": "Conjecture is non-promotional",
        "requirement": "Numerical recalculation and offline replay never increment problem bars or equate replay with formal Lean proof",
        "enforced_by": "BAR_INCREMENT_LOCK = 0 & certificate_replay (SEP-040, SEP-100, SEP-120, SEP-136)",
    },
)


ALGORITHM_CONTRACTS: dict[str, AlgorithmContract] = {
    "TRACE": AlgorithmContract(
        algorithm_id="TRACE",
        version="3.0.0",
        required_inputs=("endpoint", "host", "non_empty_observations_with_rep_key", "loss"),
        mathematical_assumptions=(
            "Exact non-censored measurements for point-valued fibre bounds; censored/interval measurements tracked in separate multi-ledger",
            "Immutable input snapshot digest across all audit stages",
        ),
        required_premises=(
            "PREM-HOST",
            "PREM-IDENTITY",
            "PREM-TEMPORAL-SPLIT",
            "PREM-SHIFT-CALIBRATION",
            "PREM-INDEPENDENT-REPLICATION",
        ),
        established_quantities=(
            "Loss-matched observed-sample fibre lower bound and separate interval/censored measurement ledgers",
            "Nested squared-loss recoverability deficit and join-lattice bidirectional decomposition",
            "Claim-specific verdicts and strict Boolean premise closure with open obstruction ledger",
        ),
        does_not_establish=(
            "Population Bayes error lower bound",
            "Clinical readiness or dosing safety",
            "Formal Lean 4 kernel theorem compilation",
        ),
        failure_states=(
            ScientificStatus.INVALID_INPUT.value,
            ScientificStatus.UNEVALUATED.value,
            ScientificStatus.PARTIAL.value,
            ScientificStatus.CONTRADICTED.value,
            ScientificStatus.INCOMPATIBLE.value,
            ScientificStatus.DEMONSTRATION_ONLY.value,
        ),
        source_sheets=("Em07-A", "Em07-B", "Em07-Em13-Unified-Synthesis", "Math08-A"),
    ),
    "EMOC": AlgorithmContract(
        algorithm_id="EMOC",
        version="2.1.0",
        required_inputs=("stages_ge_2", "targets", "loss"),
        mathematical_assumptions=(
            "Deterministic compression O_{k+1} = g(O_k) verified via partition refinement, or explicit stochastic channel transition matrices",
        ),
        required_premises=("Equal sample support across stages",),
        established_quantities=(
            "Full-precision empirical risk trajectory, verified compression monotonicity, and stochastic Hellinger cascade contraction",
        ),
        does_not_establish=("Compression monotonicity on non-nested transitions", "Polynomial finite-sample trace recovery from law identifiability"),
        failure_states=(ScientificStatus.UNEVALUATED.value, ScientificStatus.CONTRADICTED.value, ScientificStatus.CONDITIONAL.value),
        source_sheets=("Math02-A", "Math01-B", "Oai119-B", "Math00-A"),
    ),
    "MRD": AlgorithmContract(
        algorithm_id="MRD",
        version="2.1.0",
        required_inputs=("fine_keys_x", "reduced_keys_o", "targets_y"),
        mathematical_assumptions=(
            "sigma(O) subseteq sigma(X) verified by exact partition refinement for one-way deficit; join X vee O used for bidirectional decomposition",
            "Squared-error loss",
        ),
        required_premises=("Finite numeric targets of length >= 2",),
        established_quantities=(
            "Pythagorean empirical recoverability deficit E_hat[(E_hat[Y|X] - E_hat[Y|O])^2] when nested",
            "Join-lattice bidirectional non-nested deficit pair (Delta_rec(X vee O -> O), Delta_rec(X vee O -> X))",
            "Linear operator target nullspace defect D_Q and noise stability amplification K_Q when operator supplied",
        ),
        does_not_establish=("One-way recoverability deficit when partitions are non-nested", "Generalization gap of fitted models"),
        failure_states=(ScientificStatus.NOT_IDENTIFIABLE.value, ScientificStatus.NUMERICAL_FAILURE.value, ScientificStatus.PARTIAL.value),
        source_sheets=("Em07-A", "Em07-B", "Em12-B"),
    ),
    "EMRL": AlgorithmContract(
        algorithm_id="EMRL",
        version="2.1.0",
        required_inputs=("rung_keys", "targets_y", "cumulative_costs"),
        mathematical_assumptions=("Versioned representation contract EMRL/2.0", "Explicit per-edge refinement check and cost-risk Pareto partial order"),
        required_premises=("Finite cumulative costs per rung",),
        established_quantities=("Verified partial-order refinement gains, cost-risk Pareto frontier, and cost-adjusted information efficiency",),
        does_not_establish=("Automatic nesting from rung label order R0..R8",),
        failure_states=(ScientificStatus.PARTIAL.value, ScientificStatus.INVALID_INPUT.value),
        source_sheets=("Em07-A",),
    ),
    "EMAB": AlgorithmContract(
        algorithm_id="EMAB",
        version="2.1.0",
        required_inputs=("valid_1d_probability_distributions_or_samples", "positive_int_m_replicates"),
        mathematical_assumptions=(
            "Declared prior probabilities (pi_0, pi_1) for prior-weighted Helstrom Bayes risk",
            "IID replicates or explicit Kesten-Stigum lineage tree parameters (b, lambda, lambda_0)",
        ),
        required_premises=("Normalized finite non-negative probability vectors",),
        established_quantities=(
            "Equal-prior and prior-weighted Helstrom Bayes discrimination error",
            "Assouad d-hypercube minimax site-attribution lower bound and lineage common-mode ancestor error floor",
        ),
        does_not_establish=("Exact randomized minimax error under asymmetric distributions", "Unbinned population TV from histogram plugin"),
        failure_states=(ScientificStatus.INVALID_INPUT.value, ScientificStatus.PARTIAL.value),
        source_sheets=("Math02-B", "Math02-C", "Oai122-B", "Oai229-B"),
    ),
    "EMCE": AlgorithmContract(
        algorithm_id="EMCE",
        version="2.0.0",
        required_inputs=("query_or_domain_records", "predicate_fn"),
        mathematical_assumptions=("Deterministic failure predicate for 1-minimal delta-debugging reduction",),
        required_premises=("Domain membership D(x) verified prior to predicate negation not P(x)",),
        established_quantities=("1-minimal finite counterexample subsets and two-stage candidate vs verified refutation status",),
        does_not_establish=("Universal truth when zero counterexamples are found", "Global minimum-cardinality witness"),
        failure_states=(ScientificStatus.UNEVALUATED.value,),
    ),
    "EMCD": AlgorithmContract(
        algorithm_id="EMCD",
        version="2.0.0",
        required_inputs=("claim_id", "non_empty_premise_list_with_nonnegative_finite_weights"),
        mathematical_assumptions=("Strict Boolean conjunction over all required premises regardless of descriptive weight",),
        required_premises=("Every premise state in {verified, missing, contradicted, incompatible}",),
        established_quantities=("Strict closure predicate Closed(C) and descriptive prioritization deficit D(C)",),
        does_not_establish=("Optionality of zero-weight premises", "Closure from high completion fraction"),
        failure_states=(ScientificStatus.INVALID_INPUT.value,),
    ),
    "SIE-STREAMING": AlgorithmContract(
        algorithm_id="SIE-STREAMING",
        version="2.1.0",
        required_inputs=("non_empty_key_value_stream",),
        mathematical_assumptions=("Welford online mean/M2 and streaming extrema per fibre",),
        required_premises=("Exact non-censored finite measurements with non-null representation keys",),
        established_quantities=("O(n) time, O(k) memory squared-error (B2^2, RMSE) and minimax (B_inf) sample bounds",),
        does_not_establish=("Exact L1 median bound without O(n) value storage", "Out-of-sample population lower bound"),
        failure_states=(ScientificStatus.INVALID_INPUT.value,),
    ),
    "SIE-EXACT-MEDIAN": AlgorithmContract(
        algorithm_id="SIE-EXACT-MEDIAN",
        version="2.1.0",
        required_inputs=("non_empty_key_value_records",),
        mathematical_assumptions=("Per-fibre sorting for exact L1 median absolute deviation",),
        required_premises=("Exact non-censored finite measurements with non-null representation keys",),
        established_quantities=("O(n log n) worst-case time, O(n) space exact L1 MAE, L2 RMSE, and L_inf bounds",),
        does_not_establish=("Constant-memory streaming execution", "Out-of-sample population lower bound"),
        failure_states=(ScientificStatus.INVALID_INPUT.value,),
    ),
}


def verify_algorithm_contracts() -> dict[str, object]:
    """Validate structural completeness of all registered AlgorithmContracts."""
    for cid, contract in ALGORITHM_CONTRACTS.items():
        if contract.algorithm_id != cid:
            raise EpistemicInvariantError(f"AlgorithmContract key mismatch: {cid!r} != {contract.algorithm_id!r}")
        if not contract.required_inputs or not contract.does_not_establish or not contract.established_quantities:
            raise EpistemicInvariantError(f"AlgorithmContract {cid!r} is missing required contract clauses.")
        if contract.bar_increment != 0 or contract.is_premise is not False:
            raise EpistemicInvariantError(f"AlgorithmContract {cid!r} violated standing non-promotional lock.")
    return {
        "schema": "ENTER-MOL-ALGORITHM-CONTRACT/3.0",
        "contracts_verified": len(ALGORITHM_CONTRACTS),
        "algorithm_ids": sorted(ALGORITHM_CONTRACTS.keys()),
        "scientific_statuses": [s.value for s in ScientificStatus],
        "source_verification_levels": list(SOURCE_VERIFICATION_LEVELS),
        "enter_grok_principles_count": len(ENTER_GROK_EXECUTABLE_PRINCIPLES),
        "bar_increment": 0,
    }
