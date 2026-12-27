"""M11 (`enter_pocket`) — Binding-site internal distance-matrix error & contact-map agreement."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def compare_pocket_geometries(
    pocket_coords_a: np.ndarray,
    pocket_coords_b: np.ndarray,
    contact_cutoff_angstrom: float = 6.0,
) -> dict[str, object]:
    """Rotation/translation-invariant internal distance-matrix RMSE and contact-map Jaccard agreement."""
    ca = np.asarray(pocket_coords_a, dtype=float)
    cb = np.asarray(pocket_coords_b, dtype=float)
    if ca.ndim != 2 or ca.shape != cb.shape or ca.shape[1] != 3 or ca.shape[0] < 3:
        raise EpistemicInvariantError("compare_pocket_geometries requires matched (N>=3, 3) coordinate arrays.")
    da = np.sqrt(np.sum((ca[:, None, :] - ca[None, :, :]) ** 2, axis=2))
    db = np.sqrt(np.sum((cb[:, None, :] - cb[None, :, :]) ** 2, axis=2))
    tri = np.triu_indices(ca.shape[0], k=1)
    d_rmse = float(np.sqrt(np.mean((da[tri] - db[tri]) ** 2)))
    contacts_a = da[tri] <= contact_cutoff_angstrom
    contacts_b = db[tri] <= contact_cutoff_angstrom
    union = int(np.sum(contacts_a | contacts_b))
    inter = int(np.sum(contacts_a & contacts_b))
    jaccard = 1.0 if union == 0 else inter / float(union)
    return {
        "n_pocket_residues": int(ca.shape[0]),
        "distance_matrix_rmse_angstrom": round(d_rmse, 6),
        "contact_map_jaccard": round(jaccard, 6),
    }
