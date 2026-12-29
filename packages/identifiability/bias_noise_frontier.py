"""`NEW-17` (`ALG-BNF-1`) — Approximate Linear Recovery Bias–Noise Frontier (`Em07-B`, `SEP-121`).

For ||x||_2 <= R, ||e||_2 <= delta, y = O x + e, and scalar target q = c^T x, any linear estimator
q_hat = a^T y incurs exact worst-case error:
    E(a) = R * ||c - O^T a||_2 + delta * ||a||_2.
By Euler-Lagrange collinearity, every interior global minimizer lies on the exact 1-D SVD ridge family
a(gamma) = O (O^T O + gamma I)^{-1} c (gamma > 0), supplemented by endpoints a = 0 and a_unbiased = (O^+)^T c.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.optimize import minimize_scalar

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_linear_bias_noise_frontier(
    observation_operator: list[list[float]] | np.ndarray,
    target_vector: list[float] | np.ndarray,
    state_norm_bound_r: float,
    noise_radius_delta: float,
    n_frontier_points: int = 15,
    rcond: float = 1e-12,
) -> dict[str, object]:
    """Solve min_a [R ||c - O^T a||_2 + delta ||a||_2] and trace the bias-vs-noise Pareto frontier."""
    o_mat = np.asarray(observation_operator, dtype=np.float64)
    c_vec = np.asarray(target_vector, dtype=np.float64)

    if o_mat.ndim != 2 or c_vec.ndim != 1 or o_mat.shape[0] == 0 or o_mat.shape[1] == 0 or o_mat.shape[1] != c_vec.size:
        raise EpistemicInvariantError("observation_operator (m, p) and target_vector (p,) dimensions incompatible.")
    if not (np.isfinite(o_mat).all() and np.isfinite(c_vec).all()):
        raise EpistemicInvariantError("Inputs must be finite.")
    if not math.isfinite(state_norm_bound_r) or state_norm_bound_r <= 0.0:
        raise EpistemicInvariantError("state_norm_bound_r must be finite and > 0.")
    if not math.isfinite(noise_radius_delta) or noise_radius_delta < 0.0:
        raise EpistemicInvariantError("noise_radius_delta must be finite and >= 0.")
    if isinstance(n_frontier_points, bool) or n_frontier_points < 3:
        raise EpistemicInvariantError("n_frontier_points must be an integer >= 3.")

    r_val = float(state_norm_bound_r)
    d_val = float(noise_radius_delta)

    u, svals, vt = np.linalg.svd(o_mat, full_matrices=False)
    tol = rcond * float(svals[0]) if float(svals[0]) > 0.0 else rcond
    pos = svals > tol
    u_r = u[:, pos]
    s_r = svals[pos]
    v_r = vt[pos, :].T  # shape (p, rank)

    c_proj = v_r.T @ c_vec  # coordinates in rowspace of O
    c_null = c_vec - (v_r @ c_proj)
    null_sq = float(np.sum(c_null * c_null))

    def _eval_vec(a_vec: np.ndarray) -> tuple[float, float, float]:
        bias_err = r_val * float(np.linalg.norm(c_vec - (o_mat.T @ a_vec)))
        noise_err = d_val * float(np.linalg.norm(a_vec))
        return bias_err + noise_err, bias_err, noise_err

    def _a_from_gamma(gamma: float) -> np.ndarray:
        if s_r.size == 0:
            return np.zeros(o_mat.shape[0], dtype=np.float64)
        weights = (s_r * c_proj) / (s_r * s_r + gamma)
        return u_r @ weights

    # Candidate 1: zero estimator a = 0
    a_zero = np.zeros(o_mat.shape[0], dtype=np.float64)
    best_total, best_bias, best_noise = _eval_vec(a_zero)
    best_a = a_zero

    # Candidate 2: minimum-norm least-squares / pseudoinverse estimator (gamma -> 0^+)
    a_pinv = (u_r @ (c_proj / s_r)) if s_r.size > 0 else a_zero
    tot_p, b_p, n_p = _eval_vec(a_pinv)
    if tot_p < best_total:
        best_total, best_bias, best_noise, best_a = tot_p, b_p, n_p, a_pinv

    # Candidate 3: 1-D convex optimization over log_gamma in [-36, +36] using closed-form SVD norms
    if s_r.size > 0 and d_val > 0.0:
        def _svd_obj(log_g: float) -> float:
            g = math.exp(log_g)
            denom = s_r * s_r + g
            # c - O^T a(g) has rowspace components (g / (s_k^2 + g)) c_proj_k and orthogonal component c_null
            rem_sq = null_sq + float(np.sum(((g / denom) * c_proj) ** 2))
            a_sq = float(np.sum(((s_r * c_proj) / denom) ** 2))
            return r_val * math.sqrt(max(0.0, rem_sq)) + d_val * math.sqrt(max(0.0, a_sq))

        # Coarse grid + Brent polish guarantees global optimum
        grid_logs = np.linspace(-34.0, 34.0, 137)
        grid_vals = [_svd_obj(float(lg)) for lg in grid_logs]
        idx_min = int(np.argmin(grid_vals))
        lo_b = float(grid_logs[max(0, idx_min - 2)])
        hi_b = float(grid_logs[min(len(grid_logs) - 1, idx_min + 2)])
        opt = minimize_scalar(_svd_obj, bounds=(lo_b, hi_b), method="bounded")
        a_opt = _a_from_gamma(math.exp(float(opt.x)))
        tot_o, b_o, n_o = _eval_vec(a_opt)
        if tot_o < best_total:
            best_total, best_bias, best_noise, best_a = tot_o, b_o, n_o, a_opt

    # Trace frontier across log-spaced regularization weights
    frontier: list[dict[str, float]] = []
    for lg in np.linspace(-16.0, 16.0, n_frontier_points):
        af = _a_from_gamma(math.exp(float(lg)))
        tf, bf, nf = _eval_vec(af)
        frontier.append(
            {
                "regularization_gamma": math.exp(float(lg)),
                "representation_bias": bf,
                "noise_amplification_error": nf,
                "total_worst_case_error": tf,
            }
        )

    exact_unbiased_possible = math.sqrt(max(0.0, null_sq)) <= (10.0 * rcond * max(float(np.linalg.norm(c_vec)), 1.0))
    beats_exact_inversion = best_total < (tot_p - 1e-12)

    return {
        "algorithm_id": "ALG-BNF-1",
        "estimator_class": "LINEAR",
        "state_norm_bound_r": r_val,
        "noise_radius_delta": d_val,
        "optimal_estimator_weights": best_a.tolist(),
        "representation_bias": best_bias,
        "noise_amplification_error": best_noise,
        "total_worst_case_error": best_total,
        "pseudoinverse_unregularized_error": tot_p,
        "regularized_strictly_beats_pseudoinverse": beats_exact_inversion,
        "exact_unbiased_reconstruction_feasible": exact_unbiased_possible,
        "exact_reconstruction_required": False,
        "frontier": frontier,
        "source_sheet": "Em07-B",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-121"],
        "bar_increment": 0,
    }
