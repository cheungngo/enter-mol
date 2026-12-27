"""Strict physical & biochemical unit conversion engine with dimensionality guards.

Prevents silent unit changes and forbids collapsing dimensionless scores (`ipTM`,
`pLDDT`, binary probabilities) into thermodynamic energies or affinities.
"""
from __future__ import annotations

import math

R_KCAL_MOL_K = 1.98720425864083e-3  # kcal / (mol * K)

_ENERGY_TO_KCAL_MOL: dict[str, float] = {
    "kcal/mol": 1.0,
    "kJ/mol": 1.0 / 4.184,
    "eV": 23.06054783061903,
    "Ha": 627.5094740631,
}

_LENGTH_TO_ANGSTROM: dict[str, float] = {
    "A": 1.0,
    "angstrom": 1.0,
    "Angstrom": 1.0,
    "nm": 10.0,
    "pm": 0.01,
}

_FORBIDDEN_PSEUDO_UNITS = frozenset({"iptm", "plddt", "probability", "dockq", "tm_score"})


class UnitDimensionalityError(ValueError):
    """Raised on incompatible or dimensionally invalid scientific unit conversions."""


def convert_energy(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit.lower() in _FORBIDDEN_PSEUDO_UNITS or to_unit.lower() in _FORBIDDEN_PSEUDO_UNITS:
        raise UnitDimensionalityError(
            f"SEP-002/003 violation: dimensionless confidence/probability ({from_unit!r} -> {to_unit!r}) "
            "cannot be converted into physical energy."
        )
    if from_unit not in _ENERGY_TO_KCAL_MOL or to_unit not in _ENERGY_TO_KCAL_MOL:
        raise UnitDimensionalityError(f"Unsupported energy conversion: {from_unit!r} -> {to_unit!r}")
    in_kcal = value * _ENERGY_TO_KCAL_MOL[from_unit]
    return in_kcal / _ENERGY_TO_KCAL_MOL[to_unit]


def convert_length(value: float, from_unit: str, to_unit: str) -> float:
    if from_unit not in _LENGTH_TO_ANGSTROM or to_unit not in _LENGTH_TO_ANGSTROM:
        raise UnitDimensionalityError(f"Unsupported length conversion: {from_unit!r} -> {to_unit!r}")
    return value * _LENGTH_TO_ANGSTROM[from_unit] / _LENGTH_TO_ANGSTROM[to_unit]


def convert_affinity(value: float, from_unit: str, to_unit: str, temperature_k: float = 298.15) -> float:
    """Convert between molar affinity scales (`M`, `uM`, `nM`), `pKd`/`pChEMBL`, `log10_uM`, and `kcal/mol`.

    Note: IC50 -> dG uses the dilute-substrate Cheng-Prusoff limiting approximation (Ki ~ IC50)
    ONLY when explicitly requested across potency scales; callers should preserve native endpoint labels.
    """
    if from_unit.lower() in _FORBIDDEN_PSEUDO_UNITS or to_unit.lower() in _FORBIDDEN_PSEUDO_UNITS:
        raise UnitDimensionalityError(
            f"SEP-003 violation: cannot convert {from_unit!r} <-> {to_unit!r} across probability/confidence."
        )
    # First normalize to Molar concentration Kd_M (strictly > 0)
    if from_unit == "M":
        if value <= 0:
            raise UnitDimensionalityError("Molar concentration must be positive.")
        kd_m = value
    elif from_unit == "mM":
        if value <= 0:
            raise UnitDimensionalityError("Millimolar concentration must be positive.")
        kd_m = value * 1e-3
    elif from_unit == "uM":
        if value <= 0:
            raise UnitDimensionalityError("Micromolar concentration must be positive.")
        kd_m = value * 1e-6
    elif from_unit == "nM":
        if value <= 0:
            raise UnitDimensionalityError("Nanomolar concentration must be positive.")
        kd_m = value * 1e-9
    elif from_unit == "pM":
        if value <= 0:
            raise UnitDimensionalityError("Picomolar concentration must be positive.")
        kd_m = value * 1e-12
    elif from_unit in ("pKd", "pIC50", "pChEMBL"):
        kd_m = 10.0 ** (-value)
    elif from_unit == "log10_uM":
        # Boltz-2 continuous head convention: log10(IC50 in uM)
        kd_m = (10.0 ** value) * 1e-6
    elif from_unit == "kcal/mol":
        kd_m = math.exp(value / (R_KCAL_MOL_K * temperature_k))
    else:
        raise UnitDimensionalityError(f"Unsupported source affinity unit: {from_unit!r}")

    if to_unit == "M":
        return kd_m
    if to_unit == "mM":
        return kd_m * 1e3
    if to_unit == "uM":
        return kd_m * 1e6
    if to_unit == "pM":
        return kd_m * 1e12
    if to_unit == "nM":
        return kd_m * 1e9
    if to_unit in ("pKd", "pIC50", "pChEMBL"):
        return -math.log10(kd_m)
    if to_unit == "log10_uM":
        return math.log10(kd_m * 1e6)
    if to_unit == "kcal/mol":
        return R_KCAL_MOL_K * temperature_k * math.log(kd_m)
    raise UnitDimensionalityError(f"Unsupported target affinity unit: {to_unit!r}")


def boltz_log10_ic50_um_to_delta_g_kcal_mol(log10_ic50_um: float, temperature_k: float = 298.15) -> float:
    """Convert Boltz-2 continuous `affinity_pred_value` (log10(IC50 / 1 uM)) to proxy dG (kcal/mol)."""
    return convert_affinity(log10_ic50_um, "log10_uM", "kcal/mol", temperature_k=temperature_k)
