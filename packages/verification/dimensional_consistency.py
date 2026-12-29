"""Physical Dimensional-Consistency Auditor (`Section 7` `EMC04-A` reassessment & `Section 9.1`).

Prevents dimensionally incompatible scientific comparisons — such as comparing raw energy variance
`Var(E)` (`kcal^2/mol^2`) or spatial coordinate variance `Var(x)` (`angstrom^2`) directly against
thermal energy `k_B T` (`kcal/mol`) without square-rooting or an explicit harmonic stiffness constant!
"""
from __future__ import annotations

import math

from entermol.core.schemas.lifted import EpistemicInvariantError

# Exponent tuple: (energy_kcal_mol, length_angstrom, time_s, molar_concentration)
UNIT_DIMENSION_VECTORS: dict[str, tuple[int, int, int, int]] = {
    "dimensionless": (0, 0, 0, 0),
    "pKd": (0, 0, 0, 0),
    "pIC50": (0, 0, 0, 0),
    "kcal/mol": (1, 0, 0, 0),
    "kJ/mol": (1, 0, 0, 0),
    "k_B_T": (1, 0, 0, 0),
    "(kcal/mol)^2": (2, 0, 0, 0),
    "(k_B_T)^2": (2, 0, 0, 0),
    "angstrom": (0, 1, 0, 0),
    "angstrom^2": (0, 2, 0, 0),
    "kcal/(mol*angstrom^2)": (1, -2, 0, 0),
    "s": (0, 0, 1, 0),
    "1/s": (0, 0, -1, 0),
    "M": (0, 0, 0, 1),
    "nM": (0, 0, 0, 1),
    "uM": (0, 0, 0, 1),
}


def audit_dimensional_comparison(lhs_unit: str, rhs_unit: str) -> dict[str, object]:
    """Verify whether two physical units carry identical dimensional exponent vectors."""
    if lhs_unit not in UNIT_DIMENSION_VECTORS or rhs_unit not in UNIT_DIMENSION_VECTORS:
        raise EpistemicInvariantError(f"Unregistered unit in dimensional audit: {lhs_unit!r} or {rhs_unit!r}.")
    d_lhs = UNIT_DIMENSION_VECTORS[lhs_unit]
    d_rhs = UNIT_DIMENSION_VECTORS[rhs_unit]
    compatible = d_lhs == d_rhs
    return {
        "lhs_unit": lhs_unit,
        "rhs_unit": rhs_unit,
        "lhs_dimension_exponents": list(d_lhs),
        "rhs_dimension_exponents": list(d_rhs),
        "dimensionally_compatible": compatible,
        "status": "COMPATIBLE" if compatible else "DIMENSIONAL_MISMATCH_BLOCKED",
    }


def audit_emc04a_thermal_variance_dimension(
    observable_variance: float,
    observable_unit: str,
    temperature_k: float = 298.15,
    effective_stiffness_kcal_mol_a2: float | None = None,
) -> dict[str, object]:
    """`EMC04-A` Dimensional Consistency Gate (Section 7):
    - If observable is energy (`kcal/mol`), `Var(E)` has unit `(kcal/mol)^2`, so compare `sqrt(Var(E)) < k_B T`
      (equivalently `Var(E) < (k_B T)^2`), NEVER `Var(E) < k_B T`!
    - If observable is spatial coordinate (`angstrom`), comparing `Var(x)` (`angstrom^2`) to `k_B T` requires an
      explicit physical stiffness bridge `0.5 * k_eff * Var(x) < k_B T`; otherwise returns `INCOMPATIBLE`.
    """
    if not math.isfinite(observable_variance) or observable_variance < 0.0:
        raise EpistemicInvariantError("observable_variance must be finite and >= 0.")
    if not math.isfinite(temperature_k) or temperature_k <= 0.0:
        raise EpistemicInvariantError("temperature_k must be finite and > 0.")

    kbt_kcal_mol = 1.98720425864083e-3 * float(temperature_k)

    if observable_unit == "kcal/mol":
        std_e = math.sqrt(observable_variance)
        return {
            "observable_unit": observable_unit,
            "variance_unit": "(kcal/mol)^2",
            "thermal_energy_kbt_kcal_mol": kbt_kcal_mol,
            "raw_variance_vs_kbt_dimensionally_valid": False,
            "dimensionally_consistent_std_kcal_mol": std_e,
            "below_thermal_energy_scale": std_e < kbt_kcal_mol,
            "comparison_formula": "sqrt(Var(E)) < k_B * T",
            "scientific_status": "VERIFIED",
        }

    if observable_unit == "angstrom":
        if effective_stiffness_kcal_mol_a2 is None:
            return {
                "observable_unit": observable_unit,
                "variance_unit": "angstrom^2",
                "thermal_energy_kbt_kcal_mol": kbt_kcal_mol,
                "raw_variance_vs_kbt_dimensionally_valid": False,
                "below_thermal_energy_scale": None,
                "obstruction": "MISSING_PHYSICAL_STIFFNESS_BRIDGE_FOR_COORDINATE_VARIANCE",
                "scientific_status": "INCOMPATIBLE",
            }
        k_eff = float(effective_stiffness_kcal_mol_a2)
        if not math.isfinite(k_eff) or k_eff <= 0.0:
            raise EpistemicInvariantError("effective_stiffness_kcal_mol_a2 must be finite and > 0.")
        thermal_pot = 0.5 * k_eff * observable_variance
        return {
            "observable_unit": observable_unit,
            "variance_unit": "angstrom^2",
            "thermal_energy_kbt_kcal_mol": kbt_kcal_mol,
            "raw_variance_vs_kbt_dimensionally_valid": False,
            "mapped_harmonic_energy_kcal_mol": thermal_pot,
            "below_thermal_energy_scale": thermal_pot < kbt_kcal_mol,
            "comparison_formula": "0.5 * k_eff * Var(x) < k_B * T",
            "scientific_status": "CONDITIONAL",
        }

    raise EpistemicInvariantError(f"Unsupported observable_unit {observable_unit!r}; expected 'kcal/mol' or 'angstrom'.")
