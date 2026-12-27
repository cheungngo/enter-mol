"""Direct Transport Penalty Delta R_transport = R_{A -> B} - R_{B -> B} and 9 Genomic/FAERS Boundaries
(Sections 15.2 & 15.3, SEP-056..SEP-058)."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError

GENOMIC_BOUNDARY_REFUSALS: dict[tuple[str, str], tuple[str, str]] = {
    ("bulk_transcript_expression", "cell_specific_expression"): ("SEP-032", "Bulk RNA averages across cell types and cannot isolate cell-type-specific expression without single-cell validation."),
    ("rna_abundance", "protein_abundance"): ("SEP-029", "mRNA transcript abundance does not establish post-translational protein abundance."),
    ("protein_abundance", "functional_activity"): ("SEP-004", "Protein abundance does not establish catalytic, signaling, or conformational activity."),
    ("genetic_association", "causal_mechanism"): ("SEP-029", "GWAS/TWAS association does not isolate direct molecular mechanism amidst LD and pleiotropy."),
    ("colocalization", "therapeutic_efficacy"): ("SEP-030", "Genetic colocalization (PP.H4) does not establish pharmacological therapeutic efficacy."),
    ("cellular_response", "organ_level_response"): ("SEP-030", "In vitro cellular transcriptional shift does not establish organ-level physiology."),
    ("clinical_trial_count", "clinical_success"): ("SEP-058", "Registered clinical trial count does not establish Phase III efficacy or approval."),
    ("drug_label_mention", "patient_specific_risk"): ("SEP-038", "SPL drug-label warnings do not quantify individualized patient baseline risk."),
    ("adverse_event_reports", "incidence_or_causality"): ("SEP-057", "Spontaneous OpenFDA FAERS reports lack exposure denominators and cannot establish incidence or causality."),
}


def compute_transport_penalty(
    cross_domain_losses_a_to_b: list[float],
    in_domain_losses_b_to_b: list[float],
) -> dict[str, object]:
    """Compute Section 15.2 Delta R_transport = R_{A -> B} - R_{B -> B}."""
    ab = np.asarray(cross_domain_losses_a_to_b, dtype=float)
    bb = np.asarray(in_domain_losses_b_to_b, dtype=float)
    if ab.size < 2 or bb.size < 2 or not (np.isfinite(ab).all() and np.isfinite(bb).all()):
        raise EpistemicInvariantError("compute_transport_penalty requires >= 2 finite losses in each regime.")
    r_ab = float(np.mean(ab))
    r_bb = float(np.mean(bb))
    pen = r_ab - r_bb
    return {
        "risk_a_to_b": round(r_ab, 6),
        "risk_b_to_b": round(r_bb, 6),
        "transport_penalty": round(pen, 6),
        "relative_transport_inflation": round(pen / max(r_bb, 1e-9), 6),
        "degrades_under_transport": pen > 0.0,
    }


def audit_genomic_and_faers_boundary(
    observed_layer: str,
    claimed_conclusion: str,
    faers_role_cod: str | None = None,
) -> dict[str, object]:
    """Enforce Section 15.3 genomic/pharmacovigilance boundaries and OpenFDA FAERS role_cod == PS check."""
    if faers_role_cod is not None and faers_role_cod.upper() != "PS" and claimed_conclusion == "primary_suspect_attribution":
        return {
            "admitted": False,
            "rule": "SEP-056",
            "reason": f"FAERS role_cod={faers_role_cod!r} is not Primary Suspect ('PS'); co-listed concomitant/secondary drugs cannot be labelled True-PS.",
        }

    key = (observed_layer.lower(), claimed_conclusion.lower())
    if key in GENOMIC_BOUNDARY_REFUSALS:
        rule_id, msg = GENOMIC_BOUNDARY_REFUSALS[key]
        return {"admitted": False, "rule": rule_id, "reason": msg}

    return {"admitted": True, "rule": None, "reason": "Within declared observation layer."}
