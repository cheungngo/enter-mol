"""Molecular dynamics pose-retention audit (20-40 ns co-folding drift test) and water thermodynamics."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def analyze_trajectory_retention(
    times_ns: list[float],
    ligand_pocket_rmsd_angstrom: list[float],
    drift_threshold_angstrom: float = 2.5,
) -> dict[str, object]:
    """Audit single-frame co-folded poses across MD trajectories.

    Captures the key 2025-2026 empirical finding: hallucinated co-folded hits lacking explicit water
    competition often drift out of pockets within 20-40 ns of MD (while still respecting SEP-006:
    retention != wet-lab binding confirmation).
    """
    if len(times_ns) != len(ligand_pocket_rmsd_angstrom) or len(times_ns) < 2:
        raise EpistemicInvariantError("Trajectory arrays must have matching length >= 2.")
    t = np.asarray(times_ns, dtype=float)
    rmsd = np.asarray(ligand_pocket_rmsd_angstrom, dtype=float)

    drifted_indices = np.where(rmsd > drift_threshold_angstrom)[0]
    first_drift_ns = float(t[drifted_indices[0]]) if drifted_indices.size > 0 else None
    final_retained = bool(rmsd[-1] <= drift_threshold_angstrom)

    return {
        "duration_ns": round(float(t[-1] - t[0]), 2),
        "mean_ligand_rmsd_angstrom": round(float(np.mean(rmsd)), 4),
        "max_ligand_rmsd_angstrom": round(float(np.max(rmsd)), 4),
        "final_ligand_rmsd_angstrom": round(float(rmsd[-1]), 4),
        "first_drift_time_ns": first_drift_ns,
        "pose_retained": final_retained,
        "hallucination_drift_20_40ns_flag": bool(
            first_drift_ns is not None and first_drift_ns <= 40.0 and not final_retained
        ),
        "separation_notice": "SEP-006: MD simulation retention filters unstable poses but does not prove experimental Kd.",
    }


def classify_water_sites(sites: list[dict[str, float | str]]) -> list[dict[str, object]]:
    """Classify hydration sites by occupancy and solvation free energy dG_solv (kcal/mol)."""
    classified: list[dict[str, object]] = []
    for s in sites:
        occ = float(s["occupancy"])
        dg = float(s["delta_g_solv_kcal_mol"])
        if occ >= 0.75 and dg < -1.5:
            role = "CONSERVED_STRUCTURAL_BRIDGE"
            design_action = "Retain water or mimic bridging H-bond network; avoid steric displacement penalty."
        elif occ >= 0.50 and dg > 1.0:
            role = "DISPLACEABLE_UNFAVORABLE_WATER"
            design_action = "Prime target for hydrophobic/polar substituent displacement (+entropy/enthalpy gain)."
        else:
            role = "BULK_LIKE_EXCHANGEABLE"
            design_action = "Neutral thermodynamic contribution."
        classified.append(
            {
                "site_id": str(s.get("site_id", "WAT")),
                "occupancy": round(occ, 3),
                "delta_g_solv_kcal_mol": round(dg, 3),
                "classification": role,
                "medicinal_chemistry_guidance": design_action,
            }
        )
    return classified
