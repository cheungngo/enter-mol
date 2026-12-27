"""Alignment Convention Sensitivity D_align (Section 10.2) & Observational B-Factor Resolution Model (Section 10.4)."""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_alignment_convention_sensitivity(rmsd_by_convention: dict[str, float]) -> dict[str, object]:
    """Compute D_align = max_{a in A} d_a - min_{a in A} d_a across permissible alignment conventions."""
    if len(rmsd_by_convention) < 2:
        raise EpistemicInvariantError("Requires >= 2 alignment conventions to evaluate D_align.")
    vals = [float(v) for v in rmsd_by_convention.values()]
    if not all(np.isfinite(vals)) or any(v < 0.0 for v in vals):
        raise EpistemicInvariantError("RMSD values must be finite and non-negative.")
    d_align = max(vals) - min(vals)
    return {
        "conventions": {k: round(float(v), 6) for k, v in rmsd_by_convention.items()},
        "min_rmsd": round(min(vals), 6),
        "max_rmsd": round(max(vals), 6),
        "d_align_spread": round(d_align, 6),
        "convention_sensitive": d_align >= 2.0,
        "applicable_rules": ["SEP-054"],
    }


def audit_bfactor_resolution_adjustment(
    bfactors: list[float],
    resolutions_angstrom: list[float],
    structure_ids: list[str],
) -> dict[str, object]:
    """Fit Section 10.4 observational adjustment B_{ij} = alpha + beta * R_j + u_j + eps_{ij}.

    Treats crystallographic B-factors as resolution- and lattice-conditioned measurements rather than direct dynamics.
    """
    b = np.asarray(bfactors, dtype=float)
    r = np.asarray(resolutions_angstrom, dtype=float)
    n = int(b.size)
    if r.size != n or len(structure_ids) != n or n < 4 or not (np.isfinite(b).all() and np.isfinite(r).all()):
        raise EpistemicInvariantError("Invalid inputs to audit_bfactor_resolution_adjustment.")

    # Structure-level means to avoid pseudo-replicating thousands of atoms per crystal structure
    by_struct_b: dict[str, list[float]] = defaultdict(list)
    by_struct_r: dict[str, float] = {}
    for bi, ri, sid in zip(b, r, structure_ids):
        by_struct_b[sid].append(float(bi))
        by_struct_r[sid] = float(ri)

    sids = sorted(by_struct_b.keys())
    if len(sids) < 3:
        raise EpistemicInvariantError("Need >= 3 distinct crystal structures for resolution-adjusted B-factor audit.")

    mean_b = np.asarray([np.mean(by_struct_b[s]) for s in sids], dtype=float)
    res_s = np.asarray([by_struct_r[s] for s in sids], dtype=float)
    if float(np.std(res_s)) <= 1e-12:
        raise EpistemicInvariantError("Zero variance in resolution across structures.")

    beta, alpha = np.polyfit(res_s, mean_b, 1)
    u_j = mean_b - (alpha + beta * res_s)  # Structure-level random/fixed deviation u_j
    u_map = {s: float(uj) for s, uj in zip(sids, u_j)}

    eps = np.asarray([bi - (alpha + beta * ri + u_map[sid]) for bi, ri, sid in zip(b, r, structure_ids)], dtype=float)
    corr = float(np.corrcoef(res_s, mean_b)[0, 1])

    return {
        "n_atoms": n,
        "n_structures": len(sids),
        "alpha_intercept": round(float(alpha), 6),
        "beta_resolution_slope": round(float(beta), 6),
        "structure_level_resolution_correlation": round(corr, 6),
        "structure_random_effect_sd": round(float(np.std(u_j, ddof=1)), 6),
        "within_structure_residual_sd": round(float(np.std(eps, ddof=1)), 6),
        "underpowered_structure_cohort": len(sids) <= 20,
        "establishes_physiological_dynamics": False,
        "applicable_rules": ["SEP-054"],
    }
