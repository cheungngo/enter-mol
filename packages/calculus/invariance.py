"""EMC-IV / Algorithm E — Enter Molecular Invariance, Chirality Reflection & Basis Truncation Testing
(`ALG-EMIT-2`, `UPG-12`, `Math01-A`, `Math03-C`, `I-B-VP-0`, `SEP-088`).

Retains strict symmetry & chirality tests at full IEEE-754 float64 precision while marking any
quantum-channel / Fock cutoff formulas explicitly as `transfer_status = "ANALOGY_DECLARED"`.
"""
from __future__ import annotations

import math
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
    """Evaluate D_T(x) = |f(Tx) - f(x)| across a list of test witnesses at full float64 precision."""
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

    arr = np.asarray(discrepancies, dtype=np.float64)
    return {
        "algorithm": "EMIT",
        "emc_branch": "EMC-IV",
        "enter_principle": "Math01-A",
        "mode": "SCALAR_INVARIANCE",
        "transformation_family": family_name,
        "n_tested": len(inputs),
        "tolerance": tolerance,
        "max_discrepancy": float(np.max(arr)),
        "mean_discrepancy": float(np.mean(arr)),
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
    rot = np.asarray(rotation_matrix, dtype=np.float64)
    if rot.shape != (3, 3) or np.linalg.norm(rot.T @ rot - np.eye(3)) > 1e-5 or abs(np.linalg.det(rot) - 1.0) > 1e-5:
        raise EpistemicInvariantError("rotation_matrix must be a valid 3x3 proper rotation in SO(3).")
    if not coordinates_list:
        raise EpistemicInvariantError("coordinates_list must be non-empty.")

    e_diffs: list[float] = []
    f_diffs: list[float] = []
    for coords in coordinates_list:
        x = np.asarray(coords, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3:
            raise EpistemicInvariantError("Each coordinate array must have shape (N, 3).")
        x_rot = x @ rot.T
        e_diffs.append(abs(float(energy_fn(x_rot)) - float(energy_fn(x))))
        f_orig = np.asarray(force_fn(x), dtype=np.float64)
        f_rot = np.asarray(force_fn(x_rot), dtype=np.float64)
        f_expected = f_orig @ rot.T
        f_diffs.append(float(np.max(np.linalg.norm(f_rot - f_expected, axis=1))))

    e_ok = max(e_diffs) <= tolerance
    f_ok = max(f_diffs) <= tolerance
    return {
        "algorithm": "EMIT",
        "enter_principle": "Math01-A",
        "mode": "SO3_ENERGY_INVARIANCE_VS_FORCE_EQUIVARIANCE",
        "energy_max_discrepancy": max(e_diffs),
        "force_equivariance_max_discrepancy": max(f_diffs),
        "energy_invariant": e_ok,
        "force_equivariant": f_ok,
        "math01a_separation_demonstrated": e_ok and (not f_ok),
    }


def _haar_random_so3(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
    d = np.diag(r)
    ph = np.where(d >= 0.0, 1.0, -1.0)
    q = q * ph[None, :]
    if float(np.linalg.det(q)) < 0.0:
        q[:, 0] = -q[:, 0]
    return q


def audit_o3_chirality_and_reflection(
    chiral_coordinates_list: list[np.ndarray],
    predictor_fn: Callable[[np.ndarray], float],
    n_haar_rotations: int = 8,
    tolerance: float = 1e-5,
    seed: int = 42,
) -> dict[str, object]:
    """`UPG-12` / `I-B-VP-0`: Separate proper SO(3) rotational invariance from improper O(3) \\ SO(3) reflection
    sensitivity (testing whether a predictor is achiral O(3)-blind vs stereoselective SO(3)-invariant/chirality-sensitive).
    """
    if not chiral_coordinates_list or n_haar_rotations < 1 or tolerance < 0.0:
        raise EpistemicInvariantError("Requires non-empty chiral_coordinates_list and n_haar_rotations >= 1.")

    rng = np.random.default_rng(seed)
    refl = np.diag([-1.0, 1.0, 1.0])
    rot_diffs: list[float] = []
    refl_diffs: list[float] = []

    for coords in chiral_coordinates_list:
        x = np.asarray(coords, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 3:
            raise EpistemicInvariantError("Coordinates must have shape (N, 3).")
        y0 = float(predictor_fn(x))
        refl_diffs.append(abs(float(predictor_fn(x @ refl.T)) - y0))
        for _ in range(n_haar_rotations):
            rot = _haar_random_so3(rng)
            rot_diffs.append(abs(float(predictor_fn(x @ rot.T)) - y0))

    max_rot = max(rot_diffs)
    max_refl = max(refl_diffs)
    so3_inv = max_rot <= tolerance
    refl_inv = max_refl <= tolerance

    return {
        "algorithm_id": "ALG-EMIT-2",
        "mode": "SO3_ROTATION_VS_IMPROPER_REFLECTION_CHIRALITY",
        "so3_max_discrepancy": max_rot,
        "reflection_max_discrepancy": max_refl,
        "so3_rotationally_invariant": so3_inv,
        "reflection_invariant_achiral": refl_inv,
        "chirality_sensitive_stereoselective": so3_inv and (not refl_inv),
        "source_sheets": ["Math01-A", "I-B-VP-0"],
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }


def audit_basis_truncation_tail(
    mean_occupation_n: float,
    cutoff_modes_m: int,
) -> dict[str, object]:
    """`Math03-C` Geometric / thermal occupation basis truncation tail (N / (N + 1))^M (analogy-scoped)."""
    if not math.isfinite(mean_occupation_n) or mean_occupation_n < 0.0:
        raise EpistemicInvariantError("mean_occupation_n must be finite and >= 0.")
    if isinstance(cutoff_modes_m, bool) or cutoff_modes_m < 1:
        raise EpistemicInvariantError("cutoff_modes_m must be an integer >= 1.")
    tail = (mean_occupation_n / (mean_occupation_n + 1.0)) ** cutoff_modes_m if mean_occupation_n > 0.0 else 0.0
    return {
        "algorithm_id": "ALG-EMIT-2",
        "mean_occupation_n": mean_occupation_n,
        "cutoff_modes_m": cutoff_modes_m,
        "geometric_truncation_tail_upper_bound": tail,
        "mathematical_assumption": "GEOMETRIC_OCCUPATION_ENVELOPE",
        "source_sheet": "Math03-C",
        "transfer_status": "ANALOGY_DECLARED",
        "is_premise": False,
        "bar_increment": 0,
    }
