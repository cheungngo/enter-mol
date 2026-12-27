"""Sample-semantics eligibility engine enforcing SEP-011..SEP-015."""
from __future__ import annotations

from entermol.ensembles.records import EnsembleRecord


def classify_ensemble_claim(record: EnsembleRecord, requested_claim: str) -> str:
    """Section 11.3 ensemble claim classifier blocking uncalibrated, unordered, or unmeasured promotions."""
    req = requested_claim.upper()
    if req in record.prohibited_claims:
        return f"BLOCKED_EXPLICITLY_PROHIBITED:{req}"

    if req in ("TEMPORAL_DYNAMICS", "TIME_ORDERED_TRAJECTORY", "OBSERVED_KINETIC_RATE"):
        if record.semantics.temporal_order != "ESTABLISHED":
            return "BLOCKED_UNORDERED_SAMPLES"
        if req == "OBSERVED_KINETIC_RATE" and not record.experimental_evidence_ids:
            return "BLOCKED_NO_EXPERIMENTAL_EVIDENCE"

    if req in ("EQUILIBRIUM_POPULATION", "CALIBRATED_THERMODYNAMIC_PROBABILITY", "EXPERIMENTALLY_MEASURED_POPULATION"):
        if record.semantics.equilibrium_calibration != "VALIDATED":
            return "BLOCKED_UNCALIBRATED_POPULATION"
        if req == "EXPERIMENTALLY_MEASURED_POPULATION" and not record.experimental_evidence_ids:
            return "BLOCKED_NO_EXPERIMENTAL_EVIDENCE"

    if req in ("EXPERIMENTAL_CONFIRMATION", "EXPERIMENTAL_CONFORMATIONAL_DIVERSITY"):
        if not record.experimental_evidence_ids or record.semantics.experimental_support != "VALIDATED":
            return "BLOCKED_NO_EXPERIMENTAL_EVIDENCE"

    if req in ("ESTABLISHED_BIOLOGICAL_MECHANISM", "ALLOSTERIC_MECHANISM"):
        return "BLOCKED_MECHANISM_REQUIRES_CONDITIONAL_BRIDGE"

    return "ELIGIBLE_FOR_EVIDENCE_REVIEW"
