"""Shift-invariant relative-energy evaluation (EQ-0107) with Lifted missingness safety."""
from __future__ import annotations

import math

from entermol.core.schemas.lifted import EpistemicInvariantError, Lifted, MissingReason
from entermol.core.units.conversions import convert_energy


def compute_relative_energy_errors(
    predicted_energies: list[float | None],
    reference_energies: list[float | None],
    pred_unit: str = "kJ/mol",
    ref_unit: str = "kJ/mol",
    target_unit: str = "kJ/mol",
    anchor_index: int = 0,
) -> dict[str, Lifted[float] | int]:
    """Compute EQ-0107 MAE_{Delta E} = (1/N) sum_i |Delta E_i^pred - Delta E_i^ref|."""
    if len(predicted_energies) != len(reference_energies):
        raise EpistemicInvariantError("Mismatched predicted and reference energy list lengths.")
    if not predicted_energies:
        return {
            "n_compared": 0,
            "n_missing": 0,
            "mae_delta_e": Lifted.missing(MissingReason.NOT_MEASURED, "Empty energy list."),
            "rmse_delta_e": Lifted.missing(MissingReason.NOT_MEASURED, "Empty energy list."),
        }
    if not (0 <= anchor_index < len(predicted_energies)):
        raise EpistemicInvariantError(f"Invalid anchor_index {anchor_index}.")

    p_anchor_raw = predicted_energies[anchor_index]
    r_anchor_raw = reference_energies[anchor_index]
    if (
        p_anchor_raw is None
        or r_anchor_raw is None
        or not (math.isfinite(p_anchor_raw) and math.isfinite(r_anchor_raw))
    ):
        miss = Lifted.missing(MissingReason.NOT_MEASURED, "Reference anchor energy is missing or non-finite.")
        return {
            "n_compared": 0,
            "n_missing": len(predicted_energies),
            "mae_delta_e": miss,
            "rmse_delta_e": miss,
        }

    p_anchor = convert_energy(float(p_anchor_raw), pred_unit, target_unit)
    r_anchor = convert_energy(float(r_anchor_raw), ref_unit, target_unit)

    abs_errs: list[float] = []
    sq_errs: list[float] = []
    n_missing = 0

    for p_val, r_val in zip(predicted_energies, reference_energies):
        if p_val is None or r_val is None or not (math.isfinite(p_val) and math.isfinite(r_val)):
            n_missing += 1
            continue
        dp = convert_energy(float(p_val), pred_unit, target_unit) - p_anchor
        dr = convert_energy(float(r_val), ref_unit, target_unit) - r_anchor
        diff = abs(dp - dr)
        abs_errs.append(diff)
        sq_errs.append(diff * diff)

    if not abs_errs:
        miss = Lifted.missing(MissingReason.NOT_MEASURED, "No complete paired energy observations.")
        return {
            "n_compared": 0,
            "n_missing": n_missing,
            "mae_delta_e": miss,
            "rmse_delta_e": miss,
        }

    mae = sum(abs_errs) / len(abs_errs)
    rmse = math.sqrt(sum(sq_errs) / len(sq_errs))
    return {
        "n_compared": len(abs_errs),
        "n_missing": n_missing,
        "mae_delta_e": Lifted.of(round(mae, 6)),
        "rmse_delta_e": Lifted.of(round(rmse, 6)),
    }
