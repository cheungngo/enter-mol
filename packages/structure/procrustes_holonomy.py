"""`NEW-06` (`ALG-HOLONOMY-1`) — Closed-Loop Orthogonal Procrustes Holonomy & Dihedral Trajectory Auditor
(`P2-Holonomy-ST-v2`, `Em10-B`, `Chrono-NoClock-A`, `SEP-117`, `SEP-134`).

Computes closed-loop proper SO(D) Kabsch alignment holonomy Phi_hol = Q_{0,1} Q_{1,2} ... Q_{M-1,0}
across >= 3 co-folding poses or subdomain coordinate subsets, detecting global geometric / permutation
inconsistency missed by pairwise RMSDs.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def _proper_procrustes_rotation(x_src: np.ndarray, x_dst: np.ndarray) -> tuple[np.ndarray, float]:
    """Optimal proper rotation Q in SO(D) minimizing ||(X_src - mu_src) Q - (X_dst - mu_dst)||_F."""
    c_src = x_src - np.mean(x_src, axis=0, keepdims=True)
    c_dst = x_dst - np.mean(x_dst, axis=0, keepdims=True)
    cov = c_src.T @ c_dst
    u, _, vt = np.linalg.svd(cov)
    d_dim = cov.shape[0]
    corr = np.eye(d_dim, dtype=np.float64)
    if float(np.linalg.det(u @ vt)) < 0.0:
        corr[-1, -1] = -1.0
    q_rot = u @ corr @ vt
    aligned = c_src @ q_rot
    rmsd = math.sqrt(float(np.mean(np.sum((aligned - c_dst) ** 2, axis=1))))
    return q_rot, rmsd


def audit_closed_loop_procrustes_holonomy(
    pose_coordinates: list[list[list[float]] | np.ndarray],
    link_atom_subsets: list[list[int]] | None = None,
    flatness_tolerance: float = 1e-6,
) -> dict[str, object]:
    """Compute closed-loop SO(D) alignment holonomy across M >= 3 poses using optional per-link atom subsets."""
    m_poses = len(pose_coordinates)
    if m_poses < 3:
        raise EpistemicInvariantError("Closed-loop Procrustes holonomy requires >= 3 poses.")
    if not math.isfinite(flatness_tolerance) or flatness_tolerance < 0.0:
        raise EpistemicInvariantError("flatness_tolerance must be finite and >= 0.")

    poses = [np.asarray(p, dtype=np.float64) for p in pose_coordinates]
    n_atoms, d_dim = poses[0].shape
    if d_dim < 2 or n_atoms < d_dim:
        raise EpistemicInvariantError("Each pose must have shape (N, D) with N >= D >= 2.")
    for p in poses:
        if p.shape != (n_atoms, d_dim) or not np.isfinite(p).all():
            raise EpistemicInvariantError("All poses must share finite shape (N, D).")

    if link_atom_subsets is not None and len(link_atom_subsets) != m_poses:
        raise EpistemicInvariantError("link_atom_subsets length must equal len(pose_coordinates) when provided.")

    phi_hol = np.eye(d_dim, dtype=np.float64)
    link_rmsds: list[float] = []
    for i in range(m_poses):
        nxt = (i + 1) % m_poses
        if link_atom_subsets is not None:
            sub = link_atom_subsets[i]
            if len(sub) < d_dim or any(idx < 0 or idx >= n_atoms for idx in sub):
                raise EpistemicInvariantError(f"Invalid atom subset on link {i} -> {nxt}.")
            x_a = poses[i][sub, :]
            x_b = poses[nxt][sub, :]
        else:
            x_a = poses[i]
            x_b = poses[nxt]
        q_link, rmsd = _proper_procrustes_rotation(x_a, x_b)
        phi_hol = phi_hol @ q_link
        link_rmsds.append(rmsd)

    defect = float(np.linalg.norm(phi_hol - np.eye(d_dim, dtype=np.float64), ord="fro"))
    eigvals = np.linalg.eigvals(phi_hol)
    max_angle_rad = max(abs(float(np.angle(ev))) for ev in eigvals)
    is_flat = defect <= flatness_tolerance

    return {
        "algorithm_id": "ALG-HOLONOMY-1",
        "n_poses": m_poses,
        "ambient_dimension": d_dim,
        "pairwise_link_rmsds": link_rmsds,
        "holonomy_frobenius_defect": defect,
        "max_holonomy_rotation_angle_rad": max_angle_rad,
        "holonomy_flat_consistent": is_flat,
        "scientific_status": "VERIFIED" if is_flat else "PARTIAL",
        "source_sheet": "P2-Holonomy-ST-v2",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-117"],
        "bar_increment": 0,
    }


def audit_dihedral_trajectory_jumps(
    angles_rad: list[float],
    jump_warning_threshold_rad: float = 0.75 * math.pi,
    declared_max_angular_velocity: float | None = None,
    sampling_dt: float | None = None,
) -> dict[str, object]:
    """`Chrono-NoClock-A` & `Em10-B`: Audit principal-branch dihedral step increments without falsely claiming
    that small observed jumps exclude hidden full-rotation winding (`SEP-134`).
    """
    ang = np.asarray(angles_rad, dtype=np.float64)
    if ang.ndim != 1 or ang.size < 2 or not np.isfinite(ang).all():
        raise EpistemicInvariantError("angles_rad must be a finite 1-D sequence of length >= 2.")
    if not (0.0 < jump_warning_threshold_rad <= math.pi):
        raise EpistemicInvariantError("jump_warning_threshold_rad must lie in (0, pi].")

    # Principal wrapped increments in (-pi, pi]
    raw_diff = np.diff(ang)
    wrapped = ((raw_diff + math.pi) % (2.0 * math.pi)) - math.pi
    wrapped = np.where(np.isclose(wrapped, -math.pi) & (raw_diff > 0.0), math.pi, wrapped)
    large_jumps = int(np.sum(np.abs(wrapped) >= jump_warning_threshold_rad))

    aliasing_excluded = False
    if declared_max_angular_velocity is not None and sampling_dt is not None:
        omega_max = float(declared_max_angular_velocity)
        dt = float(sampling_dt)
        if omega_max < 0.0 or dt <= 0.0 or not (math.isfinite(omega_max) and math.isfinite(dt)):
            raise EpistemicInvariantError("Invalid declared_max_angular_velocity or sampling_dt.")
        aliasing_excluded = (omega_max * dt) < math.pi

    return {
        "algorithm_id": "ALG-HOLONOMY-1",
        "n_frames": int(ang.size),
        "max_principal_step_rad": float(np.max(np.abs(wrapped))),
        "large_observed_jump_count": large_jumps,
        "large_observed_jump": large_jumps > 0,
        "aliasing_excluded": aliasing_excluded,
        "winding_identifiable": aliasing_excluded,
        "source_sheets": ["Chrono-NoClock-A", "Em10-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-013", "SEP-117", "SEP-134"],
        "bar_increment": 0,
    }
