"""Multi-Axis Statistical Verdict Engine & Typed Evidence Ladder E0..E7 (Algorithm 9, Section 13)."""
from __future__ import annotations

from enum import Enum

from entermol.core.schemas.lifted import EpistemicInvariantError


class EvidenceLadderLevel(str, Enum):
    E0_SOURCE_VERIFIED = "E0"
    E1_DATA_RETRIEVED = "E1"
    E2_MEASUREMENT_REPRODUCED = "E2"
    E3_STATISTICAL_ASSOCIATION_SUPPORTED = "E3"
    E4_SENSITIVITY_ROBUST = "E4"
    E5_INDEPENDENTLY_REPLICATED = "E5"
    E6_MECHANISM_ESTABLISHED = "E6"
    E7_VALIDATED_REAL_WORLD_USE = "E7"


def evaluate_statistical_verdict(
    execution_passed: bool,
    data_verified: bool,
    p_value: float | None,
    effect_estimated: bool = True,
    alpha: float = 0.05,
    sensitivity_robust: bool = False,
    independently_replicated: bool = False,
    mechanism_established: bool = False,
    real_world_validated: bool = False,
    practical_equivalence_only: bool = False,
) -> dict[str, object]:
    """Generate Section 13.1 structured verdict (e.g. EMOL03vO p=0.0996 at alpha=0.05 -> DESCRIPTIVE_TREND)."""
    if p_value is not None and not (0.0 <= p_value <= 1.0):
        raise EpistemicInvariantError(f"Invalid p_value: {p_value!r}")
    if not (0.0 < alpha < 0.5):
        raise EpistemicInvariantError(f"Invalid significance threshold alpha: {alpha!r}")

    if not execution_passed:
        return {
            "execution_status": "FAIL",
            "data_status": "VERIFIED" if data_verified else "UNVERIFIED",
            "evidence_ladder": EvidenceLadderLevel.E0_SOURCE_VERIFIED.value,
            "overall_verdict": "EXECUTION_FAILED",
            "applicable_rules": ["SEP-045"],
        }

    is_sig = (p_value is not None) and (p_value < alpha)

    # Determine highest achieved Evidence Ladder level (passing tests NEVER grants E5/E6/E7 automatically!)
    if not data_verified:
        ladder = EvidenceLadderLevel.E0_SOURCE_VERIFIED
    elif not effect_estimated:
        ladder = EvidenceLadderLevel.E1_DATA_RETRIEVED
    elif not is_sig:
        ladder = EvidenceLadderLevel.E2_MEASUREMENT_REPRODUCED
    elif not sensitivity_robust:
        ladder = EvidenceLadderLevel.E3_STATISTICAL_ASSOCIATION_SUPPORTED
    elif not independently_replicated:
        ladder = EvidenceLadderLevel.E4_SENSITIVITY_ROBUST
    elif not mechanism_established:
        ladder = EvidenceLadderLevel.E5_INDEPENDENTLY_REPLICATED
    elif not real_world_validated:
        ladder = EvidenceLadderLevel.E6_MECHANISM_ESTABLISHED
    else:
        ladder = EvidenceLadderLevel.E7_VALIDATED_REAL_WORLD_USE

    if practical_equivalence_only:
        overall = "PRACTICALLY_EQUIVALENT_OR_TRIVIAL_DELTA"
    elif not is_sig and p_value is not None and p_value < 0.10:
        overall = "DESCRIPTIVE_TREND"
    elif not is_sig:
        overall = "NULL_NOT_REJECTED"
    elif independently_replicated and mechanism_established:
        overall = "REPLICATED_MECHANISTIC_SUPPORT"
    elif independently_replicated:
        overall = "INDEPENDENTLY_REPLICATED_ASSOCIATION"
    else:
        overall = "STATISTICAL_ASSOCIATION_UNREPLICATED"

    return {
        "execution_status": "PASS",
        "data_status": "VERIFIED" if data_verified else "UNVERIFIED",
        "statistical_status": {
            "effect_estimated": effect_estimated,
            "significance_threshold": alpha,
            "p_value": p_value,
            "significant": is_sig,
        },
        "replication_status": "INDEPENDENTLY_REPLICATED" if independently_replicated else "NOT_INDEPENDENTLY_REPLICATED",
        "mechanism_status": "ESTABLISHED" if mechanism_established else "NOT_ESTABLISHED",
        "translation_status": "VALIDATED_IN_COU" if real_world_validated else "BLOCKED",
        "evidence_ladder": ladder.value,
        "overall_verdict": overall,
        "applicable_rules": ["SEP-045", "SEP-063", "SEP-064", "SEP-065"],
    }
