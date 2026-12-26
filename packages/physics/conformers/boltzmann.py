"""Boltzmann conformer ensemble populations, conformational entropy, and bioactive strain."""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from entermol.core.provenance.envelope import Provenance, Result, compute_sha256
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.core.units.conversions import R_KCAL_MOL_K


def analyze_conformer_ensemble(
    energies_kcal_mol: list[float],
    temperature_k: float = 298.15,
    bioactive_index: int | None = None,
) -> Result[dict[str, object]]:
    if not energies_kcal_mol:
        raise EpistemicInvariantError("Conformer energy list cannot be empty.")
    arr = np.asarray(energies_kcal_mol, dtype=float)
    if not np.isfinite(arr).all():
        raise EpistemicInvariantError("Conformer energies contain NaN/Inf.")
    if temperature_k <= 0.0:
        raise EpistemicInvariantError("Temperature must be positive Kelvin.")

    kbt = R_KCAL_MOL_K * temperature_k
    rel = arr - arr.min()
    log_z = float(logsumexp(-rel / kbt))
    log_p = (-rel / kbt) - log_z
    weights = np.exp(log_p)

    # Conformational free energy G_conf = E_min - k_B T ln Z; conformational entropy -R sum p_i ln p_i
    entropy_kcal_mol_k = float(-R_KCAL_MOL_K * np.sum(weights * log_p))
    strain_penalty: float | None = None
    if bioactive_index is not None:
        if not (0 <= bioactive_index < len(arr)):
            raise EpistemicInvariantError("bioactive_index out of bounds.")
        # Free-energy penalty to restrict ensemble to bioactive conformer: -k_B T ln p_bioactive
        strain_penalty = round(float(-kbt * log_p[bioactive_index]), 4)

    payload: dict[str, object] = {
        "n_conformers": int(len(arr)),
        "temperature_k": temperature_k,
        "relative_energies_kcal_mol": np.round(rel, 4).tolist(),
        "boltzmann_weights": np.round(weights, 6).tolist(),
        "global_min_index": int(np.argmin(arr)),
        "conformational_entropy_kcal_mol_k": round(entropy_kcal_mol_k, 6),
        "tds_conformational_kcal_mol": round(temperature_k * entropy_kcal_mol_k, 4),
        "bioactive_strain_free_energy_kcal_mol": strain_penalty,
    }
    return Result(
        value=payload,
        provenance=Provenance(
            engine="entermol.physics.conformers",
            input_sha256=compute_sha256({"energies": energies_kcal_mol, "T": temperature_k}),
        ),
    )
