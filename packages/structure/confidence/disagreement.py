"""Cross-model structural disagreement matrix across co-folding predictions."""
from __future__ import annotations

import numpy as np

from entermol.structure.alignment.kabsch import kabsch_rmsd


def ensemble_pairwise_rmsd(coord_list: list[np.ndarray]) -> dict[str, object]:
    n = len(coord_list)
    mat = np.zeros((n, n), dtype=float)
    off_diag: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            r = kabsch_rmsd(coord_list[i], coord_list[j])
            mat[i, j] = r
            mat[j, i] = r
            off_diag.append(r)
    return {
        "n_models": n,
        "pairwise_rmsd_matrix": np.round(mat, 4).tolist(),
        "mean_disagreement_angstrom": round(float(np.mean(off_diag)), 4) if off_diag else 0.0,
        "max_disagreement_angstrom": round(float(np.max(off_diag)), 4) if off_diag else 0.0,
    }
