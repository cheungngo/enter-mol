"""M10 (`enter_conformer`) — Conformational state clustering, population entropy & uncertainty."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.ensembles.state_quotient import audit_molecular_state_quotient


def summarize_conformational_states(
    energies_kcal_mol: list[float],
    rmsd_to_lowest_angstrom: list[float],
    temperature_k: float = 298.15,
) -> dict[str, object]:
    e = np.asarray(energies_kcal_mol, dtype=float)
    r = np.asarray(rmsd_to_lowest_angstrom, dtype=float)
    if e.size < 2 or e.size != r.size or temperature_k <= 0.0:
        raise EpistemicInvariantError("summarize_conformational_states requires >= 2 matched conformers.")
    kt = 1.98720425864083e-3 * temperature_k
    rel_e = e - float(np.min(e))
    boltz = np.exp(-rel_e / kt)
    w = boltz / float(np.sum(boltz))
    msq = audit_molecular_state_quotient(r.tolist(), weights=w.tolist())
    return {
        "n_conformers": int(e.size),
        "boltzmann_weights": [round(float(x), 6) for x in w],
        "state_quotient": msq,
    }
