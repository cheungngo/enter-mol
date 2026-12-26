"""6-line scientific separation card required by Module A of the EnterMol Proposal.

Never collapses continuous affinity, binary binding probability, structural confidence,
PoseBusters physical validity, and experimental measurement into a single universal score.
"""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus, Measurement, Prediction
from entermol.core.schemas.lifted import Lifted, MissingReason
from entermol.structure.validation.posebusters_like import PoseValidityReport


def build_structure_evidence_card(
    entity_id: str,
    experimental: Measurement | None,
    predictions: list[Prediction],
    validity: PoseValidityReport | None,
) -> dict[str, object]:
    exp_lifted = (
        Lifted.of({"value": experimental.value, "unit": experimental.unit, "endpoint": experimental.assay_endpoint})
        if experimental is not None
        else Lifted.missing(MissingReason.NOT_MEASURED, "No wet-lab Kd/IC50/crystal record attached.")
    )

    aff_pred = next(
        (p for p in predictions if p.endpoint in ("binding_affinity_log10_ic50_um", "binding_free_energy_kcal_mol")),
        None,
    )
    prob_pred = next((p for p in predictions if p.endpoint == "binding_probability_binary"), None)
    conf_pred = next(
        (p for p in predictions if p.endpoint in ("structural_confidence_iptm", "structural_confidence_plddt")),
        None,
    )

    domains = {p.applicability_domain for p in predictions if p.applicability_domain != ApplicabilityStatus.UNKNOWN}
    domain_status = sorted(d.value for d in domains)[0] if len(domains) == 1 else (
        "MIXED" if len(domains) > 1 else ApplicabilityStatus.UNKNOWN.value
    )

    return {
        "entity_id": entity_id,
        "experimental_measurement": exp_lifted.to_dict(),
        "predicted_affinity": (
            Lifted.of({"value": aff_pred.value, "unit": aff_pred.unit, "endpoint": aff_pred.endpoint, "model_id": aff_pred.model_id}).to_dict()
            if aff_pred is not None
            else Lifted.missing(MissingReason.NOT_MEASURED, "Model did not emit continuous affinity head.").to_dict()
        ),
        "binding_probability": (
            Lifted.of({"value": prob_pred.value, "unit": prob_pred.unit, "model_id": prob_pred.model_id}).to_dict()
            if prob_pred is not None
            else Lifted.missing(MissingReason.NOT_MEASURED, "Separate binary binder head not provided.").to_dict()
        ),
        "structural_confidence": (
            Lifted.of({"value": conf_pred.value, "endpoint": conf_pred.endpoint, "model_id": conf_pred.model_id}).to_dict()
            if conf_pred is not None
            else Lifted.missing(MissingReason.NOT_MEASURED, "No pLDDT/ipTM confidence record.").to_dict()
        ),
        "physical_validity": (
            {
                "evaluated": True,
                "pose_valid": validity.pose_valid,
                "clash_score_per_100_atoms": validity.clash_score_per_100_atoms,
                "failed_checks": list(validity.failed_checks),
            }
            if validity is not None
            else {"evaluated": False, "pose_valid": None}
        ),
        "applicability_domain": domain_status,
        "active_separations": ["SEP-001", "SEP-002", "SEP-003", "SEP-005"],
    }
