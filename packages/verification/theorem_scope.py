"""Theorem Transfer Scope & Non-Total-Order Source Verification Provenance Auditor
(`Gate0-Supply-A`, Section 9.2 & 9.3, `SEP-124`, `SEP-136`).
"""
from __future__ import annotations

from entermol.calculus.contracts import SOURCE_VERIFICATION_LEVELS, SourceVerificationLevel
from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_crosswalk_transfer_scope(
    sheet_id: str,
    verification_level: str,
    transfer_status: str = "ANALOGY_DECLARED",
    is_premise: bool = False,
    independent_target_derivation_supplied: bool = False,
    bar_increment: int = 0,
) -> dict[str, object]:
    """Enforce Enter Calculus Companion documentary non-promotion rules on algorithm crosswalk entries."""
    if not sheet_id or not sheet_id.strip():
        raise EpistemicInvariantError("sheet_id must be non-empty.")
    if verification_level not in SOURCE_VERIFICATION_LEVELS:
        raise EpistemicInvariantError(f"Invalid source verification level {verification_level!r}.")
    if bar_increment != 0:
        raise EpistemicInvariantError("bar_increment must be strictly 0 on crosswalk transfers.")
    if is_premise is not False:
        raise EpistemicInvariantError("Documentary Companion sheets cannot be promoted to target-domain premises (is_premise must be False).")
    if transfer_status != "ANALOGY_DECLARED" and not independent_target_derivation_supplied:
        raise EpistemicInvariantError(
            "Promoting transfer_status beyond ANALOGY_DECLARED requires independent_target_derivation_supplied=True."
        )

    return {
        "sheet_id": sheet_id.strip(),
        "verification_level": verification_level,
        "transfer_status": transfer_status,
        "is_premise": False,
        "independent_target_derivation_supplied": bool(independent_target_derivation_supplied),
        "target_guarantee_admissible": bool(independent_target_derivation_supplied),
        "formal_kernel_proof_established": verification_level == SourceVerificationLevel.FORMALLY_VERIFIED.value,
        "applicable_rules": ["SEP-040", "SEP-124", "SEP-136"],
        "bar_increment": 0,
    }


def compare_verification_provenance(level_a: str, level_b: str) -> dict[str, object]:
    """Section 9.3: Source verification levels are NOT a total order (e.g. numerical reproduction tests code
    on finite inputs without proving the general theorem, whereas proof inspection does not test float64 code).
    """
    if level_a not in SOURCE_VERIFICATION_LEVELS or level_b not in SOURCE_VERIFICATION_LEVELS:
        raise EpistemicInvariantError("Unknown verification level in compare_verification_provenance.")

    doc_chain = (
        SourceVerificationLevel.UNINSPECTED.value,
        SourceVerificationLevel.CATALOGUE_METADATA_INSPECTED.value,
        SourceVerificationLevel.ABSTRACT_INSPECTED.value,
        SourceVerificationLevel.THEOREM_TEXT_INSPECTED.value,
        SourceVerificationLevel.PROOF_INSPECTED.value,
    )
    if level_a == level_b:
        rel = "EQUIVALENT"
    elif level_a in doc_chain and level_b in doc_chain:
        rel = "A_STRONGER_DOCUMENTARY" if doc_chain.index(level_a) > doc_chain.index(level_b) else "B_STRONGER_DOCUMENTARY"
    elif {level_a, level_b} == {
        SourceVerificationLevel.NUMERICALLY_REPRODUCED.value,
        SourceVerificationLevel.PROOF_INSPECTED.value,
    } or {level_a, level_b} == {
        SourceVerificationLevel.NUMERICALLY_REPRODUCED.value,
        SourceVerificationLevel.INDEPENDENTLY_DERIVED.value,
    }:
        rel = "INCOMPARABLE_COMPLEMENTARY_AXES"
    elif SourceVerificationLevel.FORMALLY_VERIFIED.value in (level_a, level_b):
        rel = "INCOMPARABLE_UNLESS_CODE_EXTRACTED"
    else:
        rel = "PARTIAL_ORDER_DISTINCT"

    return {
        "level_a": level_a,
        "level_b": level_b,
        "relation": rel,
        "is_total_order": False,
        "applicable_rules": ["SEP-136"],
    }
