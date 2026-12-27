"""Hardware-Honest Execution Levels (H0..H5, Section 10.5) & Reproducibility Levels (R0..R6, Section 23.3)."""
from __future__ import annotations

from enum import Enum

from entermol.core.schemas.lifted import EpistemicInvariantError


class ExecutionLevel(str, Enum):
    H0_METADATA_VERIFIED = "H0"
    H1_ARTIFACT_PARSED = "H1"
    H2_OUTPUTS_RECOMPUTED = "H2"
    H3_ALGORITHM_EXECUTED = "H3"
    H4_INDEPENDENT_BENCHMARK_VALIDATED = "H4"
    H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED = "H5"


EXECUTION_LEVEL_DESCRIPTIONS: dict[ExecutionLevel, str] = {
    ExecutionLevel.H0_METADATA_VERIFIED: "Metadata verified (no artifact parsed or model executed)",
    ExecutionLevel.H1_ARTIFACT_PARSED: "Artifact retrieved and parsed on CPU",
    ExecutionLevel.H2_OUTPUTS_RECOMPUTED: "Existing scientific outputs & metrics recomputed deterministically",
    ExecutionLevel.H3_ALGORITHM_EXECUTED: "Underlying inference or simulation algorithm independently executed",
    ExecutionLevel.H4_INDEPENDENT_BENCHMARK_VALIDATED: "Validated on an independent leakage-audited benchmark",
    ExecutionLevel.H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED: "Confirmed by independent wet-lab experimental assay",
}


class ReproducibilityLevel(str, Enum):
    R0_ARTIFACT_EXISTS = "R0"
    R1_INTEGRITY_VERIFIED = "R1"
    R2_DATA_PARSING_REPRODUCED = "R2"
    R3_COMPUTATION_REPRODUCED = "R3"
    R4_STATISTICAL_RESULT_REPRODUCED = "R4"
    R5_INDEPENDENT_IMPLEMENTATION_AGREES = "R5"
    R6_INDEPENDENT_DATASET_REPLICATION = "R6"


REPRODUCIBILITY_LEVEL_DESCRIPTIONS: dict[ReproducibilityLevel, str] = {
    ReproducibilityLevel.R0_ARTIFACT_EXISTS: "Artifact exists",
    ReproducibilityLevel.R1_INTEGRITY_VERIFIED: "Cryptographic hash / schema integrity verified (SEP-066: != scientific reproducibility)",
    ReproducibilityLevel.R2_DATA_PARSING_REPRODUCED: "Data parsing reproduced without silent coercions",
    ReproducibilityLevel.R3_COMPUTATION_REPRODUCED: "Exact computational transformation reproduced",
    ReproducibilityLevel.R4_STATISTICAL_RESULT_REPRODUCED: "Statistical estimate and uncertainty intervals reproduced",
    ReproducibilityLevel.R5_INDEPENDENT_IMPLEMENTATION_AGREES: "Independent reference implementation agrees within tolerance",
    ReproducibilityLevel.R6_INDEPENDENT_DATASET_REPLICATION: "Replicated on an independent external dataset",
}


def verify_honest_execution_claim(
    claimed: ExecutionLevel,
    artifact_parsed: bool,
    outputs_recomputed: bool,
    model_executed: bool,
    independent_benchmark: bool = False,
    independent_wetlab: bool = False,
) -> ExecutionLevel:
    """SEP-043 / SEP-044 guard: prevent metadata checks (e.g. MISATO header checks) from claiming H3 execution."""
    max_achieved = ExecutionLevel.H0_METADATA_VERIFIED
    if artifact_parsed:
        max_achieved = ExecutionLevel.H1_ARTIFACT_PARSED
    if artifact_parsed and outputs_recomputed:
        max_achieved = ExecutionLevel.H2_OUTPUTS_RECOMPUTED
    if model_executed:
        max_achieved = ExecutionLevel.H3_ALGORITHM_EXECUTED
    if model_executed and independent_benchmark:
        max_achieved = ExecutionLevel.H4_INDEPENDENT_BENCHMARK_VALIDATED
    if independent_wetlab:
        max_achieved = ExecutionLevel.H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED

    order = list(ExecutionLevel)
    if order.index(claimed) > order.index(max_achieved):
        raise EpistemicInvariantError(
            f"SEP-043/SEP-044 violation: claimed execution level {claimed.value} exceeds achieved {max_achieved.value}."
        )
    return claimed
