"""Direct Transport Penalty, Disformal Gram-Cone Host Inclusion (`ALG-TRANS-2`, `UPG-13`),
and 9 Genomic/FAERS Boundaries (Sections 15.2 & 15.3, `SEP-056`..`SEP-058`, `SEP-119`).
"""
from __future__ import annotations

import math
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
    """Compute Section 15.2 Delta R_transport = R_{A -> B} - R_{B -> B} at full float64 precision."""
    ab = np.asarray(cross_domain_losses_a_to_b, dtype=np.float64)
    bb = np.asarray(in_domain_losses_b_to_b, dtype=np.float64)
    if ab.size < 2 or bb.size < 2 or not (np.isfinite(ab).all() and np.isfinite(bb).all()):
        raise EpistemicInvariantError("compute_transport_penalty requires >= 2 finite losses in each regime.")
    r_ab = float(np.mean(ab))
    r_bb = float(np.mean(bb))
    pen = r_ab - r_bb
    return {
        "risk_a_to_b": r_ab,
        "risk_b_to_b": r_bb,
        "transport_penalty": pen,
        "relative_transport_inflation": pen / max(r_bb, 1e-9),
        "degrades_under_transport": pen > 0.0,
    }


def audit_disformal_host_transfer(
    features_host_b: list[list[float]] | np.ndarray,
    features_host_a: list[list[float]] | np.ndarray,
    coverage_train_to_test: float | None = None,
    bounded_loss_ceiling: float | None = None,
    cone_tolerance: float = 1e-8,
) -> dict[str, object]:
    """`Dual-Ledger-Host-Transfer-A` (`ALG-TRANS-2`, `UPG-13`, `SEP-119`): Test one-way centered Gram-cone
    dominance Host B -> Host A on shared anchor molecules WITHOUT creating a synthetic pooled `Host C`!
    """
    xb = np.asarray(features_host_b, dtype=np.float64)
    xa = np.asarray(features_host_a, dtype=np.float64)
    if xb.ndim != 2 or xa.ndim != 2 or xb.shape[0] < 3 or xb.shape[0] != xa.shape[0]:
        raise EpistemicInvariantError("features_host_b and features_host_a must be 2D arrays sharing >= 3 anchor rows.")
    if not (np.isfinite(xb).all() and np.isfinite(xa).all()):
        raise EpistemicInvariantError("Host feature matrices must be finite.")

    xb_c = xb - np.mean(xb, axis=0, keepdims=True)
    xa_c = xa - np.mean(xa, axis=0, keepdims=True)
    kb = xb_c @ xb_c.T
    ka = xa_c @ xa_c.T
    nb = float(np.linalg.norm(kb, ord="fro"))
    na = float(np.linalg.norm(ka, ord="fro"))
    if nb > 0.0:
        kb = kb / nb
    if na > 0.0:
        ka = ka / na

    denom = float(np.sum(ka * ka))
    c_star = (float(np.sum(kb * ka)) / denom) if denom > 0.0 else 0.0
    diff_mat = 0.5 * ((kb - c_star * ka) + (kb - c_star * ka).T)
    min_eig = float(np.min(np.linalg.eigvalsh(diff_mat)))
    cone_included = min_eig >= -abs(cone_tolerance)

    unexplained_risk_envelope = None
    if coverage_train_to_test is not None and bounded_loss_ceiling is not None:
        cov = float(coverage_train_to_test)
        lmax = float(bounded_loss_ceiling)
        if not (0.0 <= cov <= 1.0) or lmax < 0.0 or not (math.isfinite(cov) and math.isfinite(lmax)):
            raise EpistemicInvariantError("coverage_train_to_test in [0, 1] and bounded_loss_ceiling >= 0 required.")
        unexplained_risk_envelope = (1.0 - cov) * lmax

    return {
        "algorithm_id": "ALG-TRANS-2",
        "n_shared_anchors": int(xb.shape[0]),
        "optimal_gram_scale_c_star": c_star,
        "cone_difference_min_eigenvalue": min_eig,
        "disformal_gram_cone_included": cone_included,
        "unexplained_uncovered_risk_upper_bound": unexplained_risk_envelope,
        "host_c_created": False,
        "independent_target_domain_validation_required": True,
        "scientific_status": "CONDITIONAL" if cone_included else "PARTIAL",
        "source_sheets": ["Dual-Ledger-Host-Transfer-A", "Dual-Ledger-Identifiability-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-119"],
        "bar_increment": 0,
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
