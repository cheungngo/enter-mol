"""M27 (`enter_modalities`) — 11 Therapeutic Modality Contracts & Modality-Conditioned Evidence Spaces (MCES, `SEP-076`)."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError

MODALITY_REQUIRED_AXES: dict[str, tuple[str, ...]] = {
    "small_molecule": ("target_potency", "lipophilic_efficiency", "unbound_clearance"),
    "covalent": ("kinact_over_ki", "warhead_intrinsic_reactivity", "proteome_selectivity"),
    "macrocycle": ("target_potency", "chameleonic_permeability", "proteolytic_stability"),
    "peptide": ("receptor_potency", "plasma_half_life", "immunogenicity_screen"),
    "antibody": ("antigen_kd", "viscosity_aggregation_profile", "fc_effector_characterization"),
    "biologic": ("functional_potency", "manufacturability_titer", "immunogenicity_screen"),
    "degrader": ("binary_warhead_affinity", "ternary_complex_cooperativity_alpha", "dc50_dmax_degradation"),
    "molecular_glue": ("neo_substrate_ternary_kd", "proteome_wide_degradation_selectivity"),
    "oligonucleotide": ("knockdown_ec50", "nuclease_stability", "innate_immune_tlr_screen"),
    "rna": ("translation_or_editing_efficiency", "lnp_tissue_biodistribution", "reactogenicity_screen"),
    "conjugate": ("payload_potency", "linker_plasma_stability", "drug_to_antibody_or_ligand_ratio"),
}


def validate_modality_profile(modality: str, measured_axes: dict[str, float]) -> dict[str, object]:
    if modality not in MODALITY_REQUIRED_AXES:
        raise EpistemicInvariantError(f"Unregistered therapeutic modality: {modality!r}")
    req = MODALITY_REQUIRED_AXES[modality]
    missing = [ax for ax in req if ax not in measured_axes]
    return {
        "modality": modality,
        "required_axes": list(req),
        "missing_axes": missing,
        "modality_contract_complete": len(missing) == 0,
    }


def compare_across_modalities(
    cand_a_id: str,
    modality_a: str,
    scores_a: dict[str, float],
    cand_b_id: str,
    modality_b: str,
    scores_b: dict[str, float],
    validated_common_projection_bridge_id: str | None = None,
) -> dict[str, object]:
    """Algorithm MCES (Section 16): Refuse cross-modality comparison without an explicit projection bridge pi_m."""
    if modality_a not in MODALITY_REQUIRED_AXES or modality_b not in MODALITY_REQUIRED_AXES:
        raise EpistemicInvariantError("Unknown modality in compare_across_modalities.")
    if modality_a != modality_b and not validated_common_projection_bridge_id:
        return {
            "algorithm": "MCES",
            "status": "INCOMPARABLE",
            "reason": f"Modalities {modality_a!r} and {modality_b!r} inhabit distinct feature spaces S_m without a registered projection bridge.",
            "applicable_rules": ["SEP-076"],
        }
    shared = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    return {
        "algorithm": "MCES",
        "status": "COMPARABLE_ON_PROJECTED_DIMENSIONS" if modality_a != modality_b else "WITHIN_MODALITY_COMPARABLE",
        "projection_bridge_id": validated_common_projection_bridge_id,
        "shared_dimensions": shared,
        "deltas_a_minus_b": {k: round(scores_a[k] - scores_b[k], 6) for k in shared},
    }
