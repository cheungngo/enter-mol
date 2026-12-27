"""Cross-Modal Transportability Contract bridging `enter-mol` and `enter-genomics` (Algorithm 11, Section 15.1)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BiologicalDomainSpec:
    dataset_id: str
    tissue_or_context: str
    measurement_modality: str  # e.g. "bulk_rna_seq" | "snrna_seq" | "proteomics" | "clinical_trial"
    population_or_lineage: str


@dataclass(frozen=True)
class TransportabilityContract:
    contract_id: str
    source_domain: BiologicalDomainSpec
    destination_domain: BiologicalDomainSpec
    matched_entity_count: int
    total_target_entities: int
    compatible_measurement_scale: bool
    population_overlap_verified: bool
    cellular_composition_matched: bool
    independent_destination_validation: bool


def evaluate_transportability_contract(contract: TransportabilityContract) -> dict[str, object]:
    """Return one of Section 15.1's 6 transportability decisions."""
    if contract.total_target_entities <= 0:
        return {"contract_id": contract.contract_id, "decision": "NOT_EVALUATED", "overlap_fraction": 0.0}

    overlap = contract.matched_entity_count / float(contract.total_target_entities)
    if not contract.compatible_measurement_scale:
        decision = "CONTEXT_MISMATCH"
    elif overlap < 0.25 or contract.matched_entity_count < 5:
        decision = "INSUFFICIENT_OVERLAP"
    elif (
        contract.source_domain.measurement_modality != contract.destination_domain.measurement_modality
        and not contract.independent_destination_validation
    ):
        decision = "CONTEXT_MISMATCH"
    elif (
        contract.population_overlap_verified
        and contract.cellular_composition_matched
        and contract.independent_destination_validation
    ):
        decision = "TRANSPORT_SUPPORTED"
    elif contract.independent_destination_validation or contract.cellular_composition_matched:
        decision = "TRANSPORT_PARTIALLY_SUPPORTED"
    else:
        decision = "TRANSPORT_NOT_SUPPORTED"

    return {
        "contract_id": contract.contract_id,
        "source_modality": contract.source_domain.measurement_modality,
        "destination_modality": contract.destination_domain.measurement_modality,
        "overlap_fraction": round(overlap, 6),
        "decision": decision,
        "applicable_rules": ["SEP-028", "SEP-030", "SEP-032"],
    }
