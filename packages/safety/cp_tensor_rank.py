"""`NEW-11` (`ALG-CP-TENSOR-1`) — Nonnegative / Completely-Positive Tensor Factorization vs
Destructive Border-Rank Sign Cancellation Auditor (`Math04-A`, `Oai379-A`, `Oai379-E`, Section 6.10 correction).

Enforces Section 6.10 mathematical correction:
- A norm sum ratio sum_l ||T_l||_F / ||sum_l T_l||_F = sqrt(r) occurs naturally for r mutually orthogonal
  NONNEGATIVE components with zero sign cancellation!
- True destructive sign cancellation is therefore diagnosed directly via negative pairwise inner products
  2 * sum_{i < j} <T_i, T_j> < 0 and sum_{i < j} min(0, <T_i, T_j>) < 0, alongside the reconstruction gap
  between unconstrained CP/SVD factors and nonnegative CP ALS (`Math04-A`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def _reconstruct_cp3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    rank = a.shape[1]
    comps: list[np.ndarray] = []
    total = np.zeros((a.shape[0], b.shape[0], c.shape[0]), dtype=np.float64)
    for l_idx in range(rank):
        comp = np.einsum("i,j,k->ijk", a[:, l_idx], b[:, l_idx], c[:, l_idx])
        comps.append(comp)
        total += comp
    return total, comps


def _fit_nonnegative_cp3_als(
    tensor: np.ndarray,
    rank: int,
    n_iter: int = 80,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    d1, d2, d3 = tensor.shape
    scale = max(float(np.mean(np.abs(tensor))), 1e-6) ** (1.0 / 3.0)
    a = np.abs(rng.normal(scale, 0.25 * scale, size=(d1, rank))) + 1e-6
    b = np.abs(rng.normal(scale, 0.25 * scale, size=(d2, rank))) + 1e-6
    c = np.abs(rng.normal(scale, 0.25 * scale, size=(d3, rank))) + 1e-6

    t1 = tensor.reshape(d1, d2 * d3)
    t2 = np.transpose(tensor, (1, 0, 2)).reshape(d2, d1 * d3)
    t3 = np.transpose(tensor, (2, 0, 1)).reshape(d3, d1 * d2)

    eps = 1e-12
    for _ in range(n_iter):
        # Multiplicative nonnegative Lee-Seung / MU updates on Khatri-Rao matricizations
        kr_bc = np.einsum("jr,kr->jkr", b, c).reshape(d2 * d3, rank)
        num_a = np.maximum(0.0, t1 @ kr_bc)
        den_a = np.maximum(eps, a @ ((b.T @ b) * (c.T @ c)))
        a = np.maximum(1e-12, a * (num_a / den_a))

        kr_ac = np.einsum("ir,kr->ikr", a, c).reshape(d1 * d3, rank)
        num_b = np.maximum(0.0, t2 @ kr_ac)
        den_b = np.maximum(eps, b @ ((a.T @ a) * (c.T @ c)))
        b = np.maximum(1e-12, b * (num_b / den_b))

        kr_ab = np.einsum("ir,jr->ijr", a, b).reshape(d1 * d2, rank)
        num_c = np.maximum(0.0, t3 @ kr_ab)
        den_c = np.maximum(eps, c @ ((a.T @ a) * (b.T @ b)))
        c = np.maximum(1e-12, c * (num_c / den_c))

    rec, _ = _reconstruct_cp3(a, b, c)
    rel_err = float(np.linalg.norm(tensor - rec)) / max(float(np.linalg.norm(tensor)), 1e-15)
    return a, b, c, rel_err


def audit_cp_tensor_cancellation(
    tensor: list[list[list[float]]] | np.ndarray,
    rank: int = 2,
    factor_matrices: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    n_als_iter: int = 80,
) -> dict[str, object]:
    """Audit rank-r 3-way tensor factorization for negative cross-term sign cancellation vs nonnegative CP error."""
    t_arr = np.asarray(tensor, dtype=np.float64)
    if t_arr.ndim != 3 or min(t_arr.shape) < 2 or not np.isfinite(t_arr).all():
        raise EpistemicInvariantError("tensor must be a finite 3D array with all dimensions >= 2.")
    if isinstance(rank, bool) or rank < 1:
        raise EpistemicInvariantError("rank must be an integer >= 1.")

    if factor_matrices is not None:
        fa, fb, fc = (np.asarray(m, dtype=np.float64) for m in factor_matrices)
        if fa.shape != (t_arr.shape[0], rank) or fb.shape != (t_arr.shape[1], rank) or fc.shape != (t_arr.shape[2], rank):
            raise EpistemicInvariantError("factor_matrices shapes must match (D_k, rank).")
        rec_signed, comps = _reconstruct_cp3(fa, fb, fc)
    else:
        # Unconstrained alternating least squares initialization via mode-1 SVD
        d1, d2, d3 = t_arr.shape
        rng = np.random.default_rng(17)
        fa = rng.normal(0.0, 1.0, size=(d1, rank))
        fb = rng.normal(0.0, 1.0, size=(d2, rank))
        fc = rng.normal(0.0, 1.0, size=(d3, rank))
        t1 = t_arr.reshape(d1, d2 * d3)
        t2 = np.transpose(t_arr, (1, 0, 2)).reshape(d2, d1 * d3)
        t3 = np.transpose(t_arr, (2, 0, 1)).reshape(d3, d1 * d2)
        reg = 1e-10 * np.eye(rank, dtype=np.float64)
        for _ in range(n_als_iter):
            kr_bc = np.einsum("jr,kr->jkr", fb, fc).reshape(d2 * d3, rank)
            fa = (t1 @ kr_bc) @ np.linalg.pinv((fb.T @ fb) * (fc.T @ fc) + reg)
            kr_ac = np.einsum("ir,kr->ikr", fa, fc).reshape(d1 * d3, rank)
            fb = (t2 @ kr_ac) @ np.linalg.pinv((fa.T @ fa) * (fc.T @ fc) + reg)
            kr_ab = np.einsum("ir,jr->ijr", fa, fb).reshape(d1 * d2, rank)
            fc = (t3 @ kr_ab) @ np.linalg.pinv((fa.T @ fa) * (fb.T @ fb) + reg)
        rec_signed, comps = _reconstruct_cp3(fa, fb, fc)

    comp_norms = [float(np.linalg.norm(cp)) for cp in comps]
    sum_norm = float(np.linalg.norm(rec_signed))
    sum_sq_norms = sum(nrm * nrm for nrm in comp_norms)
    norm_ratio = (sum(comp_norms) / sum_norm) if sum_norm > 1e-15 else math.inf

    # Section 6.10 exact inner-product cancellation decomposition:
    # ||sum_l T_l||_F^2 = sum_l ||T_l||_F^2 + 2 * sum_{i < j} <T_i, T_j>
    negative_cross_sum = 0.0
    total_cross_sum = 0.0
    for i in range(rank):
        for j in range(i + 1, rank):
            ip = float(np.sum(comps[i] * comps[j]))
            total_cross_sum += 2.0 * ip
            if ip < 0.0:
                negative_cross_sum += 2.0 * ip

    destructive_cancellation = (negative_cross_sum < -1e-9 * max(sum_sq_norms, 1.0)) and (sum_norm * sum_norm < sum_sq_norms - 1e-9)
    signed_rel_err = float(np.linalg.norm(t_arr - rec_signed)) / max(float(np.linalg.norm(t_arr)), 1e-15)

    nonneg_rel_err: float | None = None
    if np.all(t_arr >= -1e-12):
        _, _, _, nonneg_rel_err = _fit_nonnegative_cp3_als(np.maximum(0.0, t_arr), rank=rank, n_iter=n_als_iter)

    return {
        "algorithm_id": "ALG-CP-TENSOR-1",
        "tensor_shape": list(t_arr.shape),
        "rank": rank,
        "component_frobenius_norms": comp_norms,
        "sum_of_component_norms_ratio": norm_ratio,
        "orthogonal_reference_ratio_sqrt_r": math.sqrt(float(rank)),
        "sum_component_squared_norms": sum_sq_norms,
        "total_cross_inner_product_contribution": total_cross_sum,
        "negative_cross_inner_product_contribution": negative_cross_sum,
        "destructive_sign_cancellation_detected": destructive_cancellation,
        "unconstrained_relative_error": signed_rel_err,
        "nonnegative_cp_relative_error": nonneg_rel_err,
        "cp_vs_signed_error_gap": (nonneg_rel_err - signed_rel_err) if nonneg_rel_err is not None else None,
        "source_sheets": ["Math04-A", "Oai379-A", "Oai379-E"],
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }
