"""Kabsch SVD optimal rigid-body superposition, coordinate RMSD, TM-score, and lDDT."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class AlignmentMetrics:
    n_atoms: int
    rmsd_angstrom: float
    tm_score: float
    lddt: float
    aligned_mobile: np.ndarray


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align `mobile` (N, 3) onto `target` (N, 3) using reflection-corrected Kabsch SVD."""
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise EpistemicInvariantError(f"Coordinate shape mismatch in kabsch_align: {mobile.shape} vs {target.shape}")
    if mobile.shape[0] == 0:
        raise EpistemicInvariantError("Cannot align empty coordinate arrays.")
    if not (np.isfinite(mobile).all() and np.isfinite(target).all()):
        raise EpistemicInvariantError("Non-finite coordinates passed to kabsch_align.")

    c_mob = mobile.mean(axis=0)
    c_tgt = target.mean(axis=0)
    p = mobile - c_mob
    q = target - c_tgt

    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return (p @ rot.T) + c_tgt


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    aligned = kabsch_align(mobile, target)
    diff = aligned - target
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def tm_score(aligned_mobile: np.ndarray, target: np.ndarray) -> float:
    """Zhang & Skolnick TM-score formula normalized by target length L_N."""
    l_n = target.shape[0]
    if l_n == 0:
        raise EpistemicInvariantError("Empty target array in tm_score.")
    if l_n <= 15:
        d0 = 0.5
    else:
        d0 = max(1.24 * ((l_n - 15.0) ** (1.0 / 3.0)) - 1.8, 0.5)
    di = np.linalg.norm(aligned_mobile - target, axis=1)
    return float(np.mean(1.0 / (1.0 + (di / d0) ** 2)))


def lddt_score(
    mobile: np.ndarray,
    target: np.ndarray,
    inclusion_radius: float = 15.0,
    thresholds: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """Superposition-free local Distance Difference Test (Mariani et al.)."""
    if mobile.shape != target.shape or mobile.shape[0] < 2:
        raise EpistemicInvariantError("lddt_score requires matched (N>=2, 3) coordinate arrays.")
    d_tgt = np.linalg.norm(target[:, None, :] - target[None, :, :], axis=-1)
    d_mob = np.linalg.norm(mobile[:, None, :] - mobile[None, :, :], axis=-1)

    mask = (d_tgt < inclusion_radius) & (~np.eye(target.shape[0], dtype=bool))
    total_pairs = int(mask.sum())
    if total_pairs == 0:
        return 1.0
    diffs = np.abs(d_mob[mask] - d_tgt[mask])
    preserved = [float(np.mean(diffs < thr)) for thr in thresholds]
    return float(np.mean(preserved))


def compare_coordinates(mobile: np.ndarray, target: np.ndarray) -> AlignmentMetrics:
    aligned = kabsch_align(mobile, target)
    diff = aligned - target
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return AlignmentMetrics(
        n_atoms=int(target.shape[0]),
        rmsd_angstrom=round(rmsd, 4),
        tm_score=round(tm_score(aligned, target), 4),
        lddt=round(lddt_score(mobile, target), 4),
        aligned_mobile=aligned,
    )
