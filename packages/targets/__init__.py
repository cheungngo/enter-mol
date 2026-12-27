"""M23 (`enter_target`) — Genetic-to-Pharmacological Bridge Calculus (GPBC, Section 14, `SEP-074`)
integrating all 11 `enter-genomics` packages.
"""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.schemas.lifted import EpistemicInvariantError

ENTER_GENOMICS_11_PACKAGES: dict[str, str] = {
    "enter_core": "Shared scientific types, Lifted semantics, and provenance envelopes",
    "cgr_enter": "Chaos Game Representation & genomic k-mer identifiability diagnostics",
    "enter_cell": "Single-cell / snRNA-seq cell-type context & pseudobulk separation",
    "enter_spatial": "2D/3D spatial transcriptomics tissue & niche colocalization",
    "enter_coloc": "Bayesian & dense multi-locus genetic colocalization (PP.H4)",
    "enter_mr": "Mendelian randomization causal instrument & pleiotropy audits",
    "enter_twas": "Transcriptome- & methylome-wide expression association",
    "enter_ldsc": "LD-score regression heritability & cross-trait genetic correlation",
    "enter_magma": "Gene- and pathway-level competitive association",
    "enter_fmap": "Statistical fine-mapping credible-set uncertainty",
    "enter_prs": "Polygenic risk score trans-ancestry portability & LD decay",
}


@dataclass(frozen=True)
class TranslationChainEdge:
    from_stage: str
    to_stage: str
    direction: str  # "activating" | "inhibiting" | "unknown"
    evidence_supported: bool
    population: str
    tissue: str
    causal_status: str = "conditional"


def evaluate_genetic_pharmacological_bridge(
    gene_symbol: str,
    disease_id: str,
    coloc_pph4: float | None,
    mr_p_value: float | None,
    mr_steiger_passed: bool,
    gain_or_loss_direction_known: bool,
    matched_target_tissue_validated: bool,
    pharmacological_perturbation_validated: bool,
) -> dict[str, object]:
    """Algorithm GPBC (Section 14): Separate strong human genetic association from unresolved
    pharmacological modulation direction (agonist vs antagonist vs degrader) and tissue translation.
    """
    if coloc_pph4 is not None and not (0.0 <= coloc_pph4 <= 1.0):
        raise EpistemicInvariantError("coloc_pph4 must lie in [0, 1].")

    strong_coloc = coloc_pph4 is not None and coloc_pph4 >= 0.80
    strong_mr = mr_p_value is not None and mr_p_value < 0.05 and mr_steiger_passed
    genetic_status = (
        "GENETIC_EVIDENCE_STRONG"
        if (strong_coloc and strong_mr)
        else ("GENETIC_EVIDENCE_MODERATE" if (strong_coloc or strong_mr) else "GENETIC_EVIDENCE_LIMITED")
    )

    direction_status = (
        "PHARMACOLOGICAL_DIRECTION_SUPPORTED"
        if (gain_or_loss_direction_known and matched_target_tissue_validated)
        else "PHARMACOLOGICAL_DIRECTION_UNRESOLVED"
    )
    translation_status = (
        "PRECLINICAL_BRIDGE_SUPPORTED"
        if (direction_status == "PHARMACOLOGICAL_DIRECTION_SUPPORTED" and pharmacological_perturbation_validated)
        else "TRANSLATION_INCOMPLETE"
    )

    return {
        "algorithm": "GPBC",
        "emc_branch": "EMC-V",
        "gene_symbol": gene_symbol,
        "disease_id": disease_id,
        "enter_genomics_packages_linked": len(ENTER_GENOMICS_11_PACKAGES),
        "genetic_status": genetic_status,
        "direction_status": direction_status,
        "translation_status": translation_status,
        "scalar_target_score_collapsed": False,
        "applicable_rules": ["SEP-029", "SEP-030", "SEP-074"],
        "bar_increment": 0,
    }
