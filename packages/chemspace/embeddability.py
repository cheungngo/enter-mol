"""`NEW-03` (`ALG-GRAM-1`) — Schoenberg Euclidean Gram Embeddability & Frame Gauge Null Auditor
(`Math06-B`, `Em08-C`, `Math06-A`, Section 6.6 correction, `SEP-114`).

Tests Euclidean isometric embeddability via the double-centered Schoenberg Gram matrix
    G = -1/2 H (D o D) H >= 0
using scale-aware tolerances, without requiring D itself to be PSD or assuming that every
non-Euclidean finite distance matrix possesses a 3- or 4-point witness (`Section 6.6`).
"""
from __future__ import annotations

import itertools
import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_schoenberg_euclidean_embeddability(
    distance_matrix: list[list[float]] | np.ndarray,
    embedding_dimension_n: int | None = None,
    rel_tol: float = 1e-10,
    abs_tol: float = 1e-12,
    search_small_submatrix_witness: bool = True,
) -> dict[str, object]:
    """Audit whether a hollow symmetric dissimilarity matrix D embeds isometrically into Euclidean space."""
    d_mat = np.asarray(distance_matrix, dtype=np.float64)
    if d_mat.ndim != 2 or d_mat.shape[0] != d_mat.shape[1] or d_mat.shape[0] < 2:
        raise EpistemicInvariantError("distance_matrix must be a square (m, m) array with m >= 2.")
    if not np.isfinite(d_mat).all() or np.any(d_mat < 0.0):
        raise EpistemicInvariantError("distance_matrix must be finite and non-negative.")
    if float(np.max(np.abs(d_mat - d_mat.T))) > 1e-8:
        raise EpistemicInvariantError("distance_matrix must be symmetric.")
    if float(np.max(np.abs(np.diag(d_mat)))) > 1e-9:
        raise EpistemicInvariantError("distance_matrix must be hollow (zero diagonal).")
    if not (0.0 < rel_tol < 1.0) or abs_tol < 0.0:
        raise EpistemicInvariantError("Invalid tolerance parameters.")

    m = int(d_mat.shape[0])
    h_mat = np.eye(m, dtype=np.float64) - (1.0 / float(m)) * np.ones((m, m), dtype=np.float64)
    d_sq = d_mat * d_mat
    gram = -0.5 * (h_mat @ d_sq @ h_mat)
    gram = 0.5 * (gram + gram.T)

    eigvals, eigvecs = np.linalg.eigh(gram)
    g_scale = float(np.linalg.norm(gram, ord="fro"))
    tol = max(abs_tol, rel_tol * g_scale)

    min_eig = float(eigvals[0])
    psd = min_eig >= -tol
    total_spec = float(np.sum(np.abs(eigvals)))
    neg_spec = float(np.sum(np.abs(eigvals[eigvals < -tol])))
    neg_fraction = (neg_spec / total_spec) if total_spec > 0.0 else 0.0
    pos_rank = int(np.sum(eigvals > tol))

    witness: dict[str, object] | None = None
    if not psd:
        # Search 3- or 4-point submatrices if m <= 25, falling back to full negative-eigenvector witness (Section 6.6)
        found_sub: list[int] | None = None
        if search_small_submatrix_witness and m <= 25:
            for k_sub in (3, 4):
                if k_sub > m:
                    continue
                hk = np.eye(k_sub, dtype=np.float64) - (1.0 / float(k_sub)) * np.ones((k_sub, k_sub), dtype=np.float64)
                for comb in itertools.combinations(range(m), k_sub):
                    idx_arr = np.array(comb, dtype=int)
                    sub_d2 = d_sq[np.ix_(idx_arr, idx_arr)]
                    sub_g = -0.5 * (hk @ sub_d2 @ hk)
                    sub_g = 0.5 * (sub_g + sub_g.T)
                    if float(np.min(np.linalg.eigvalsh(sub_g))) < -tol:
                        found_sub = list(comb)
                        break
                if found_sub is not None:
                    break
        if found_sub is not None:
            witness = {
                "witness_type": f"{len(found_sub)}_POINT_SUBMATRIX",
                "indices": found_sub,
            }
        else:
            witness = {
                "witness_type": "NEGATIVE_GRAM_EIGENVECTOR",
                "quadratic_form_value": min_eig,
                "eigenvector": eigvecs[:, 0].tolist(),
            }

    frame_gauge_null_count: int | None = None
    if embedding_dimension_n is not None:
        if isinstance(embedding_dimension_n, bool) or embedding_dimension_n < 1:
            raise EpistemicInvariantError("embedding_dimension_n must be a positive integer.")
        # Em08-C: Unknown rigid-frame / inner-product gauge freedom dimension n(n+1)/2 (or SO(n) rotation n(n-1)/2)
        frame_gauge_null_count = (embedding_dimension_n * (embedding_dimension_n + 1)) // 2

    return {
        "algorithm_id": "ALG-GRAM-1",
        "n_points": m,
        "schoenberg_gram_min_eigenvalue": min_eig,
        "numerical_psd_tolerance": tol,
        "is_euclidean_embeddable": psd,
        "negative_spectral_mass_fraction": neg_fraction,
        "positive_euclidean_dimension": pos_rank,
        "unknown_frame_symmetric_gauge_dof": frame_gauge_null_count,
        "non_euclidean_witness": witness,
        "scientific_status": "VERIFIED" if psd else "INCOMPATIBLE",
        "source_sheets": ["Math06-B", "Em08-C", "Math06-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-114"],
        "bar_increment": 0,
    }
