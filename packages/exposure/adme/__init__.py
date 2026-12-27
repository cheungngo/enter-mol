"""M15 (`enter_adme`) — Species-specific clearance & unbound fraction f_u uncertainty magnification."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError


def estimate_free_fraction_uncertainty(fu_measured: float, assay_sd: float = 0.005) -> dict[str, object]:
    """Quantify relative error magnification sigma(f_u)/f_u when plasma protein binding exceeds 99%."""
    if not (0.0 < fu_measured <= 1.0) or assay_sd <= 0.0:
        raise EpistemicInvariantError("fu_measured must be in (0, 1] and assay_sd > 0.")
    lo = max(1e-5, fu_measured - 1.96 * assay_sd)
    hi = min(1.0, fu_measured + 1.96 * assay_sd)
    fold_span = hi / lo
    rel_cv = assay_sd / fu_measured
    return {
        "fu_point": round(fu_measured, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "relative_cv": round(rel_cv, 6),
        "unbound_exposure_fold_uncertainty": round(fold_span, 4),
        "high_binding_instability": fu_measured < 0.01 or rel_cv > 0.30,
    }


def compare_species_specific_clearance(species_a: str, cl_a_ml_min_kg: float, species_b: str, cl_b_ml_min_kg: float) -> dict[str, object]:
    if cl_a_ml_min_kg <= 0.0 or cl_b_ml_min_kg <= 0.0:
        raise EpistemicInvariantError("Clearance values must be positive.")
    return {
        "species_a": species_a,
        "species_b": species_b,
        "ratio_a_over_b": round(cl_a_ml_min_kg / cl_b_ml_min_kg, 6),
        "establishes_human_clinical_clearance": False,
    }
