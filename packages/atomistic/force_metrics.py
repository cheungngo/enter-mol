"""Force RMSE evaluation (EQ-0108) with explicit per-component (3N) vs per-atom vector conventions."""
from __future__ import annotations

import math
from typing import Literal
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError, Lifted, MissingReason


def compute_force_rmse(
    predicted_forces: list[list[float]] | None,
    reference_forces: list[list[float]] | None,
    reduction: Literal["PER_COMPONENT_3N", "PER_ATOM_VECTOR_NORM"] = "PER_COMPONENT_3N",
) -> dict[str, object]:
    """Compute EQ-0108 RMSE_F = sqrt( (1 / (3N)) sum_{i=1}^N ||F_i^pred - F_i^ref||^2 )."""
    if predicted_forces is None or reference_forces is None:
        return {
            "reduction_convention": reduction,
            "n_atoms": 0,
            "rmse_force": Lifted.missing(MissingReason.NOT_MEASURED, "Missing predicted or reference forces."),
        }

    p = np.asarray(predicted_forces, dtype=float)
    r = np.asarray(reference_forces, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or p.shape != r.shape or p.shape[0] == 0:
        raise EpistemicInvariantError("Forces must be non-empty matched (N, 3) arrays.")
    if not (np.isfinite(p).all() and np.isfinite(r).all()):
        return {
            "reduction_convention": reduction,
            "n_atoms": int(p.shape[0]),
            "rmse_force": Lifted.missing(MissingReason.DEGENERATE_SAMPLE, "Non-finite force components."),
        }

    diff = p - r
    sq_atom_norms = np.sum(diff * diff, axis=1)
    n_atoms = int(p.shape[0])

    if reduction == "PER_COMPONENT_3N":
        rmse = math.sqrt(float(np.sum(sq_atom_norms)) / (3.0 * n_atoms))
    elif reduction == "PER_ATOM_VECTOR_NORM":
        rmse = math.sqrt(float(np.sum(sq_atom_norms)) / float(n_atoms))
    else:
        raise EpistemicInvariantError(f"Unsupported force reduction convention: {reduction!r}")

    return {
        "reduction_convention": reduction,
        "n_atoms": n_atoms,
        "rmse_force": Lifted.of(round(rmse, 6)),
    }
