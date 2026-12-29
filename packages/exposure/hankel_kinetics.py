"""`NEW-04` (`ALG-HANKEL-PK-1`) — Multi-Mode Hankel Matrix-Pencil PK / SPR Kinetics & Perturbation
Resolution Auditor (`Em08-A`, Section 6.7 correction, `SEP-115`).

Extracts multi-exponential decay/oscillation poles via SVD-truncated Hankel shift pencils on uniform
time grids (N >= 2q + 1) and evaluates direct perturbation pole sensitivity rather than asserting an
unproved universal cubic-root law (`Section 6.7`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def _extract_hankel_poles(y: np.ndarray, n_modes_q: int) -> tuple[np.ndarray, np.ndarray]:
    n = int(y.size)
    l_win = n // 2
    n_rows = n - l_win
    h_mat = np.empty((n_rows, l_win + 1), dtype=np.float64)
    for r in range(n_rows):
        h_mat[r, :] = y[r : r + l_win + 1]
    h0 = h_mat[:, :-1]
    h1 = h_mat[:, 1:]
    u, svals, vt = np.linalg.svd(h0, full_matrices=False)
    u_q = u[:, :n_modes_q]
    s_q = svals[:n_modes_q]
    v_q = vt[:n_modes_q, :].T
    if np.any(s_q <= 1e-14):
        return np.array([], dtype=np.complex128), svals
    a_shift = np.diag(1.0 / s_q) @ (u_q.T @ h1 @ v_q)
    poles = np.linalg.eigvals(a_shift)
    # Sort deterministically by real part descending, then imag part
    order = np.lexsort((np.imag(poles), -np.real(poles)))
    return poles[order], svals


def audit_hankel_multiexponential_kinetics(
    signal_trace: list[float],
    dt: float,
    n_modes_q: int = 2,
    noise_radius: float = 0.0,
    n_perturbation_probes: int = 24,
    seed: int = 42,
) -> dict[str, object]:
    """Extract q-mode exponential rates and audit whether poles exceed empirical perturbation coalescence."""
    y = np.asarray(signal_trace, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise EpistemicInvariantError("signal_trace must be a finite 1-D sequence.")
    if isinstance(n_modes_q, bool) or n_modes_q < 1:
        raise EpistemicInvariantError("n_modes_q must be an integer >= 1.")
    if y.size < (2 * n_modes_q + 1):
        raise EpistemicInvariantError(f"Em08-A Hankel recovery of q={n_modes_q} modes requires >= {2 * n_modes_q + 1} samples.")
    if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(noise_radius) or noise_radius < 0.0:
        raise EpistemicInvariantError("dt > 0 and noise_radius >= 0 required.")

    poles, svals = _extract_hankel_poles(y, n_modes_q)
    if poles.size != n_modes_q:
        return {
            "algorithm_id": "ALG-HANKEL-PK-1",
            "n_samples": int(y.size),
            "requested_modes_q": n_modes_q,
            "hankel_singular_values": svals.tolist(),
            "modes_resolved": False,
            "obstruction": "HANKEL_RANK_DEFICIENT_FOR_REQUESTED_MODES",
            "scientific_status": "NOT_IDENTIFIABLE",
            "source_sheet": "Em08-A",
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-115"],
            "bar_increment": 0,
        }

    decay_rates = [-math.log(max(float(np.abs(z)), 1e-15)) / dt for z in poles]
    angular_freqs = [float(np.angle(z)) / dt for z in poles]

    min_pole_sep = math.inf
    if n_modes_q >= 2:
        for i in range(n_modes_q):
            for j in range(i + 1, n_modes_q):
                min_pole_sep = min(min_pole_sep, float(np.abs(poles[i] - poles[j])))

    # Direct empirical perturbation sensitivity radius under bounded L2 signal noise ||delta_y||_2 <= noise_radius
    empirical_perturbation_radius = 0.0
    if noise_radius > 0.0 and n_perturbation_probes >= 2:
        rng = np.random.default_rng(seed)
        for _ in range(n_perturbation_probes):
            pert = rng.normal(0.0, 1.0, size=y.size)
            nrm = float(np.linalg.norm(pert))
            if nrm > 0.0:
                pert = (noise_radius * pert) / nrm
            p_pert, _ = _extract_hankel_poles(y + pert, n_modes_q)
            if p_pert.size != n_modes_q:
                empirical_perturbation_radius = math.inf
                break
            # Hausdorff / sorted matching pole displacement
            disp = max(float(np.abs(p_pert[k] - poles[k])) for k in range(n_modes_q))
            empirical_perturbation_radius = max(empirical_perturbation_radius, disp)

    kappa_q = float(svals[0] / max(float(svals[n_modes_q - 1]), 1e-15))
    # Section 6.7: report cubic-root heuristic strictly as a model-specific analogy reference, NOT a proved universal gate
    rel_noise = noise_radius / max(float(np.linalg.norm(y)), 1e-15)
    cubic_root_heuristic_scale = (rel_noise * kappa_q) ** (1.0 / 3.0) if rel_noise > 0.0 else 0.0

    separable = True
    if n_modes_q >= 2:
        separable = min_pole_sep > max(2.0 * empirical_perturbation_radius, 1e-8)

    return {
        "algorithm_id": "ALG-HANKEL-PK-1",
        "n_samples": int(y.size),
        "dt": float(dt),
        "requested_modes_q": n_modes_q,
        "hankel_singular_values": svals.tolist(),
        "extracted_poles_real": [float(np.real(z)) for z in poles],
        "extracted_poles_imag": [float(np.imag(z)) for z in poles],
        "estimated_decay_rates": decay_rates,
        "estimated_angular_frequencies": angular_freqs,
        "min_pole_separation": min_pole_sep if math.isfinite(min_pole_sep) else None,
        "perturbation_pole_displacement_radius": (
            empirical_perturbation_radius if math.isfinite(empirical_perturbation_radius) else None
        ),
        "analogical_cubic_root_reference_scale": cubic_root_heuristic_scale,
        "modes_resolved": separable,
        "obstruction": None if separable else "COALESCENT_MODES_NOT_SEPARABLE_AT_DECLARED_NOISE",
        "scientific_status": "CONDITIONAL" if separable else "PARTIAL",
        "source_sheet": "Em08-A",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-115"],
        "bar_increment": 0,
    }
