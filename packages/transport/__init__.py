"""Cross-Modal Transportability Auditor bridging `enter-mol` with `enter-genomics` (Algorithm 11, Section 15)."""

from entermol.transport.domain_contract import (
    BiologicalDomainSpec,
    TransportabilityContract,
    evaluate_transportability_contract,
)
from entermol.transport.matched_cohorts import audit_matched_cohort_transfer
from entermol.transport.transport_penalty import (
    GENOMIC_BOUNDARY_REFUSALS,
    audit_genomic_and_faers_boundary,
    compute_transport_penalty,
)

__all__ = [
    "BiologicalDomainSpec",
    "GENOMIC_BOUNDARY_REFUSALS",
    "TransportabilityContract",
    "audit_genomic_and_faers_boundary",
    "audit_matched_cohort_transfer",
    "compute_transport_penalty",
    "evaluate_transportability_contract",
]
