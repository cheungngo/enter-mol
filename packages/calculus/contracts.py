"""Section 3 & 11 — Enter Molecular Evidence Calculus (Λ6) Typed Algorithm Contracts & ScientificStatus.

Translates Enter Calculus Companion (`https://enter.grok.me/`) epistemic discipline into
executable preconditions, explicit mathematical assumptions, established quantities,
non-established boundaries (`does_not_establish`), and typed failure/obstruction states.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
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
        "requirement": "Distinguish empirical risk contrasts and curve fits from nested recoverability deficits",
        "enforced_by": "compute_recoverability_deficit / fit_hill_response_fibre (SEP-070, SEP-086)",
    },
    {
        "principle": "Convention is not a theorem",
        "requirement": "Representation rung ordering R0..R8 never implies sigma-algebra nesting without verification",
        "enforced_by": "evaluate_resolution_ladder / verify_partition_refinement (SEP-087, SEP-097)",
    },
    {
        "principle": "A cited record is not a premise",
        "requirement": "Related literature or shared-lineage mirrors do not establish independent premise closure",
        "enforced_by": "evaluate_closure_deficit / MEC 2.0 (SEP-061, SEP-080, SEP-099)",
    },
    {
        "principle": "Distinct observation contracts",
        "requirement": "Named or conditional assay hosts require registry lookup and verified compatibility conditions",
        "enforced_by": "host_premise_state / align_assay_hosts (SEP-082, SEP-083)",
    },
    {
        "principle": "Failed recovery is informative",
        "requirement": "Return structured mathematical obstructions and None deficits rather than clamped or rounded numbers",
        "enforced_by": "TRACE open_obstructions & full-precision IEEE-754 arithmetic (SEP-088, SEP-100)",
    },
    {
        "principle": "Unresolved remains unresolved",
        "requirement": "Missing, unperformed, censored, or user-reported inputs remain UNEVALUATED/PARTIAL, never VERIFIED",
        "enforced_by": "TRACE premise audit & CoverageEvidence (SEP-084, SEP-085, SEP-093, SEP-094)",
    },
    {
        "principle": "Counterexamples require witnesses",
        "requirement": "Unmatched claims return zero witnesses; candidate keyword hits are separated from verified refutations",
        "enforced_by": "challenge_universal_statement / evaluate_claim_counterexamples (SEP-091, SEP-092)",
    },
    {
        "principle": "Conjecture is non-promotional",
        "requirement": "Numerical recalculation never increments problem bars or auto-resolves contradictions",
        "enforced_by": "BAR_INCREMENT_LOCK = 0 & automatic_resolution = False (SEP-040, SEP-100)",
    },
)


ALGORITHM_CONTRACTS: dict[str, AlgorithmContract] = {
    "TRACE": AlgorithmContract(
        algorithm_id="TRACE",
        version="2.0.0",
        required_inputs=("endpoint", "host", "non_empty_observations_with_rep_key", "loss"),
        mathematical_assumptions=(
            "Exact non-censored measurements for point-valued fibre bounds",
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
            "Loss-matched observed-sample fibre lower bound",
            "Nested squared-loss recoverability deficit (when sigma(O) subseteq sigma(X))",
            "Strict Boolean premise closure and open obstruction ledger",
        ),
        does_not_establish=(
            "Population Bayes error lower bound",
            "Clinical readiness or dosing safety",
            "Compatibility of unregistered or unverified conditional hosts",
        ),
        failure_states=(
            ScientificStatus.INVALID_INPUT.value,
            ScientificStatus.UNEVALUATED.value,
            ScientificStatus.PARTIAL.value,
            ScientificStatus.CONTRADICTED.value,
            ScientificStatus.INCOMPATIBLE.value,
            ScientificStatus.DEMONSTRATION_ONLY.value,
        ),
    ),
    "EMOC": AlgorithmContract(
        algorithm_id="EMOC",
        version="2.0.0",
        required_inputs=("stages_ge_2", "targets", "loss"),
        mathematical_assumptions=("Deterministic compression O_{k+1} = g(O_k) verified via partition refinement",),
        required_premises=("Equal sample support across stages",),
        established_quantities=("Full-precision empirical risk trajectory and verified compression monotonicity",),
        does_not_establish=("Compression monotonicity on non-nested transitions", "Population risk monotonicity"),
        failure_states=(ScientificStatus.UNEVALUATED.value, ScientificStatus.CONTRADICTED.value),
    ),
    "MRD": AlgorithmContract(
        algorithm_id="MRD",
        version="2.0.0",
        required_inputs=("fine_keys_x", "reduced_keys_o", "targets_y"),
        mathematical_assumptions=("sigma(O) subseteq sigma(X) verified by exact partition refinement", "Squared-error loss"),
        required_premises=("Finite numeric targets of length >= 2",),
        established_quantities=("Pythagorean empirical recoverability deficit E_hat[(E_hat[Y|X] - E_hat[Y|O])^2]",),
        does_not_establish=("Recoverability deficit when partitions are non-nested", "Generalization gap of fitted models"),
        failure_states=(ScientificStatus.NOT_IDENTIFIABLE.value, ScientificStatus.NUMERICAL_FAILURE.value),
    ),
    "EMRL": AlgorithmContract(
        algorithm_id="EMRL",
        version="2.0.0",
        required_inputs=("rung_keys", "targets_y", "positive_incremental_costs"),
        mathematical_assumptions=("Versioned representation contract EMRL/2.0", "Explicit per-edge refinement check"),
        required_premises=("Strictly positive finite incremental costs",),
        established_quantities=("Verified partial-order refinement gains and cost-adjusted information efficiency",),
        does_not_establish=("Automatic nesting from rung label order R0..R8",),
        failure_states=(ScientificStatus.PARTIAL.value, ScientificStatus.INVALID_INPUT.value),
    ),
    "EMAB": AlgorithmContract(
        algorithm_id="EMAB",
        version="2.0.0",
        required_inputs=("valid_1d_probability_distributions_or_samples", "positive_int_m_replicates"),
        mathematical_assumptions=("Equal prior probabilities pi_0 = pi_1 = 0.5", "IID replicates for Hellinger power bound"),
        required_premises=("Normalized finite non-negative probability vectors",),
        established_quantities=("Equal-prior Bayes discrimination error and minimax error lower bound",),
        does_not_establish=("Exact randomized minimax error under asymmetric distributions", "Unbinned population TV from histogram plugin"),
        failure_states=(ScientificStatus.INVALID_INPUT.value, ScientificStatus.PARTIAL.value),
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
    """Validate structural completeness of all registered Λ6 AlgorithmContracts."""
    for cid, contract in ALGORITHM_CONTRACTS.items():
        if contract.algorithm_id != cid:
            raise EpistemicInvariantError(f"AlgorithmContract key mismatch: {cid!r} != {contract.algorithm_id!r}")
        if not contract.required_inputs or not contract.does_not_establish or not contract.established_quantities:
            raise EpistemicInvariantError(f"AlgorithmContract {cid!r} is missing required contract clauses.")
    return {
        "contracts_verified": len(ALGORITHM_CONTRACTS),
        "algorithm_ids": sorted(ALGORITHM_CONTRACTS.keys()),
        "scientific_statuses": [s.value for s in ScientificStatus],
        "enter_grok_principles_count": len(ENTER_GROK_EXECUTABLE_PRINCIPLES),
        "bar_increment": 0,
    }
