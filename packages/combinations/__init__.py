"""M26 (`enter_combination`) — Bliss, HSA & Loewe Additivity Synergy Comparator."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_combination_point(
    effect_a: float,
    effect_b: float,
    effect_ab: float,
    dose_a: float,
    dose_b: float,
    iso_dose_a_at_effect_ab: float | None = None,
    iso_dose_b_at_effect_ab: float | None = None,
) -> dict[str, object]:
    """Compare Bliss, HSA, and Loewe synergy simultaneously and flag definition disagreement."""
    for v in (effect_a, effect_b, effect_ab):
        if not (0.0 <= v <= 1.0):
            raise EpistemicInvariantError("Fractional inhibition effects must lie in [0, 1].")
    if dose_a <= 0.0 or dose_b <= 0.0:
        raise EpistemicInvariantError("Combination doses must be > 0.")

    bliss_ref = effect_a + effect_b - (effect_a * effect_b)
    hsa_ref = max(effect_a, effect_b)
    bliss_excess = effect_ab - bliss_ref
    hsa_excess = effect_ab - hsa_ref

    loewe_ci = None
    loewe_synergy = None
    if iso_dose_a_at_effect_ab is not None and iso_dose_b_at_effect_ab is not None:
        if iso_dose_a_at_effect_ab <= 0.0 or iso_dose_b_at_effect_ab <= 0.0:
            raise EpistemicInvariantError("Iso-effective monotherapy doses must be > 0.")
        loewe_ci = (dose_a / iso_dose_a_at_effect_ab) + (dose_b / iso_dose_b_at_effect_ab)
        loewe_synergy = loewe_ci < 0.90

    calls = [bliss_excess > 0.05, hsa_excess > 0.05]
    if loewe_synergy is not None:
        calls.append(loewe_synergy)
    disagrees = (True in calls) and (False in calls)

    return {
        "bliss_reference": round(bliss_ref, 6),
        "bliss_synergy_excess": round(bliss_excess, 6),
        "hsa_reference": round(hsa_ref, 6),
        "hsa_synergy_excess": round(hsa_excess, 6),
        "loewe_combination_index": round(loewe_ci, 6) if loewe_ci is not None else None,
        "synergy_definitions_disagree": disagrees,
    }
