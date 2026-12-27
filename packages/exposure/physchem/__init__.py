"""M14 (`enter_physchem`) — LogP vs LogD ionization shift & thermodynamic vs kinetic solubility audit."""
from __future__ import annotations

import math

from entermol.core.schemas.lifted import EpistemicInvariantError


def compare_logp_logd(logp_neutral: float, pka: float, ph: float = 7.4, ion_class: str = "acid") -> dict[str, object]:
    """Henderson-Hasselbalch ionization shift between neutral logP and pH-conditioned logD."""
    if ion_class == "neutral":
        shift = 0.0
    elif ion_class == "acid":
        shift = math.log10(1.0 + (10.0 ** (ph - pka)))
    elif ion_class == "base":
        shift = math.log10(1.0 + (10.0 ** (pka - ph)))
    else:
        raise EpistemicInvariantError(f"Unsupported ion_class {ion_class!r}; expected 'acid', 'base', or 'neutral'.")
    logd = logp_neutral - shift
    return {
        "logp_neutral": round(logp_neutral, 6),
        "ph": ph,
        "pka": pka,
        "ion_class": ion_class,
        "estimated_logd": round(logd, 6),
        "ionization_log_shift": round(shift, 6),
        "directly_interchangeable_with_logp": shift < 0.10,
    }


def classify_solubility_measurement(assay_protocol: str, equilibration_hours: float, dmso_stock_pct: float) -> dict[str, object]:
    """Separate kinetic turbidimetric DMSO-dilution assays from thermodynamic solid-state equilibrium solubility."""
    is_kinetic = dmso_stock_pct > 0.1 or equilibration_hours < 12.0 or "kinetic" in assay_protocol.lower()
    return {
        "solubility_class": "KINETIC_SOLUBILITY" if is_kinetic else "THERMODYNAMIC_EQUILIBRIUM_SOLUBILITY",
        "poolable_with_thermodynamic_crystal_solubility": not is_kinetic,
    }
