"""EMC-IV / Algorithm E — Enter Molecular Invariance & Equivariance Testing (EMIT, `Math01-A`).

Tests scalar/conclusion invariance f(Tx) = f(x) and SO(3) vector equivariance f(Tx) = rho(T) f(x),
explicitly enforcing `Math01-A`: invariance of one quantity (e.g. scalar energy under rotation)
need not preserve another constraint (e.g. 3D force vector equivariance or chirality sensitivity).
"""
from __future__ import annotations

from typing import Callable, TypeVar
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError

X = TypeVar("X")


def audit_scalar_invariance(
    family_name: str,
    inputs: list[X],
    transform_fn: Callable[[X], X],
    predictor_fn: Callable[[X], float],
    tolerance: float = 1e-6,
) -> dict[str, object]:
    """Evaluate D_T(x) = |f(Tx) - f(x)| across a list of test witnesses."""
    if not inputs or tolerance < 0.0:
        raise EpistemicInvariantError("audit_scalar_invariance requires non-empty inputs and tolerance >= 0.")
    discrepancies: list[float] = []
    violating_indices: list[int] = []
    for idx, x in enumerate(inputs):
        y_orig = float(predictor_fn(x))
        y_trans = float(predictor_fn(transform_fn(x)))
        d_val = abs(y_trans - y_orig)
        discrepancies.append(d_val)
        if d_val > tolerance:
            violating_indices.append(idx)

    arr = np.asarray(discrepancies, dtype=float)
    return {
        "algorithm": "EMIT",
        "emc_branch": "EMC-IV",
        "enter_principle": "Math01-A",
        "mode": "SCALAR_INVARIANCE",
        "transformation_family": family_name,
        "n_tested": len(inputs),
        "tolerance": tolerance,
        "max_discrepancy": round(float(np.max(arr)), 8),
        "mean_discrepancy": round(float(np.mean(arr)), 8),
        "violation_count": len(violating_indices),
        "violating_indices": violating_indices,
        "invariant_verified": len(violating_indices) == 0,
    }


def audit_so3_force_equivariance(
    coordinates_list: list[np.ndarray],
    rotation_matrix: np.ndarray,
    energy_fn: Callable[[np.ndarray], float],
    force_fn: Callable[[np.ndarray], np.ndarray],
    tolerance: float = 1e-5,
) -> dict[str, object]:
    """Test scalar energy invariance E(R X) == E(X) SEPARATELY from vector force equivariance F(R X) == R F(X)."""
    rot = np.asarray(rotation_matrix, dtype=float)
    if rot.shape != (3, 3) or np.linalg.norm(rot.T @ rot - np.eye(3)) > 1e-5 or abs(np.linalg.det(rot) - 1.0) > 1e-5:
        raise EpistemicInvariantError("rotation_matrix must be a valid 3x3 proper rotation in SO(3).")
    if not coordinates_list:
        raise EpistemicInvariantError("coordinates_list must be non-empty.")

    e_diffs: list[float] = []
    f_diffs: list[float] = []
    for coords in coordinates_list:
        x = np.asarray(coords, dtype=float)
        if x.ndim != 2 or x.shape[1] != 3:
            raise EpistemicInvariantError("Each coordinate array must have shape (N, 3).")
        x_rot = x @ rot.T
        e_diffs.append(abs(float(energy_fn(x_rot)) - float(energy_fn(x))))
        f_orig = np.asarray(force_fn(x), dtype=float)
        f_rot = np.asarray(force_fn(x_rot), dtype=float)
        f_expected = f_orig @ rot.T
        f_diffs.append(float(np.max(np.linalg.norm(f_rot - f_expected, axis=1))))

    e_ok = max(e_diffs) <= tolerance
    f_ok = max(f_diffs) <= tolerance
    return {
        "algorithm": "EMIT",
        "enter_principle": "Math01-A",
        "mode": "SO3_ENERGY_INVARIANCE_VS_FORCE_EQUIVARIANCE",
        "energy_max_discrepancy": round(max(e_diffs), 8),
        "force_equivariance_max_discrepancy": round(max(f_diffs), 8),
        "energy_invariant": e_ok,
        "force_equivariant": f_ok,
        "math01a_separation_demonstrated": e_ok and (not f_ok),
    }
