"""Quantum reference vs machine-learned interatomic potential (MLIP) error and rank-ordering evaluation."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_potential_against_reference(
    predicted_kcal_mol: list[float],
    reference_dft_kcal_mol: list[float],
    center_relative: bool = True,
) -> dict[str, object]:
    if len(predicted_kcal_mol) != len(reference_dft_kcal_mol) or len(predicted_kcal_mol) < 2:
        raise EpistemicInvariantError("Need >= 2 paired conformer energies for MLIP evaluation.")
    p = np.asarray(predicted_kcal_mol, dtype=float)
    r = np.asarray(reference_dft_kcal_mol, dtype=float)
    if center_relative:
        p = p - p.min()
        r = r - r.min()
    err = p - r
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    rho_res = spearmanr(p, r)
    rho = float(rho_res.statistic) if np.isfinite(rho_res.statistic) else 0.0
    exact_rank_match = bool(np.array_equal(np.argsort(p), np.argsort(r)))
    chemical_accuracy_1kcal = bool(mae <= 1.0)
    return {
        "n_structures": int(len(p)),
        "mae_kcal_mol": round(mae, 4),
        "rmse_kcal_mol": round(rmse, 4),
        "max_abs_error_kcal_mol": round(float(np.max(np.abs(err))), 4),
        "spearman_rho": round(rho, 4),
        "exact_rank_order_preserved": exact_rank_match,
        "within_1kcal_chemical_accuracy": chemical_accuracy_1kcal,
    }
