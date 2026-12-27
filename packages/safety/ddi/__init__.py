"""M19 (`enter_ddi`) — Drug-drug interaction role vs clinical phenoconversion guard (`SEP-073`)."""
from __future__ import annotations


def audit_cyp_interaction_evidence(
    enzyme: str,
    mention_only_in_label: bool,
    in_vitro_ki_um: float | None = None,
    clinical_auc_ratio: float | None = None,
) -> dict[str, object]:
    """Enforce SEP-073: A mere CYP name in text/label never establishes clinical phenoconversion."""
    if clinical_auc_ratio is not None and clinical_auc_ratio >= 5.0:
        role = "CLINICALLY_ESTABLISHED_STRONG_INHIBITOR"
        phenoconversion = True
    elif clinical_auc_ratio is not None and clinical_auc_ratio >= 2.0:
        role = "CLINICALLY_ESTABLISHED_MODERATE_INHIBITOR"
        phenoconversion = True
    elif in_vitro_ki_um is not None:
        role = "IN_VITRO_CANDIDATE_INTERACTOR"
        phenoconversion = False
    elif mention_only_in_label:
        role = "PATHWAY_TEXT_MENTION_ONLY"
        phenoconversion = False
    else:
        role = "UNESTABLISHED"
        phenoconversion = False

    return {
        "enzyme": enzyme,
        "classified_role": role,
        "clinical_phenoconversion_established": phenoconversion,
        "applicable_rules": [] if phenoconversion else ["SEP-073"],
    }
