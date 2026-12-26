"""PoseBusters-inspired independent chemical & steric plausibility checks for co-folded complexes.

Enforces SEP-002 (`Confidence != Accuracy`) and SEP-005 (`Physical validity != Biological activity`):
a pose with high `ipTM` can still fail physical steric clash or bond-length sanity tests.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from entermol.structure.parsers.pdb import ParsedStructure

VDW_RADII: dict[str, float] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}

COVALENT_RADII: dict[str, float] = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "P": 1.07,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}


@dataclass(frozen=True)
class PoseValidityReport:
    pose_valid: bool
    finite_coordinates: bool
    internal_steric_ok: bool
    bond_lengths_ok: bool
    protein_ligand_clash_free: bool
    intermolecular_clash_count: int
    clash_score_per_100_atoms: float
    min_intermolecular_distance_angstrom: float | None
    failed_checks: tuple[str, ...]


def validate_pose_geometry(
    structure: ParsedStructure,
    vdw_clash_scale: float = 0.72,
    min_internal_nonbonded_angstrom: float = 0.85,
) -> PoseValidityReport:
    coords = structure.coords
    finite_ok = bool(coords.size > 0 and np.isfinite(coords).all())
    if not finite_ok:
        return PoseValidityReport(
            pose_valid=False,
            finite_coordinates=False,
            internal_steric_ok=False,
            bond_lengths_ok=False,
            protein_ligand_clash_free=False,
            intermolecular_clash_count=0,
            clash_score_per_100_atoms=0.0,
            min_intermolecular_distance_angstrom=None,
            failed_checks=("non_finite_or_empty_coordinates",),
        )

    lig_atoms = structure.ligand_atoms()
    prot_atoms = structure.protein_atoms()
    failed: list[str] = []

    internal_ok = True
    bond_ok = True
    if len(lig_atoms) >= 2:
        l_coords = np.array([[a.x, a.y, a.z] for a in lig_atoms], dtype=float)
        d_lig = np.linalg.norm(l_coords[:, None, :] - l_coords[None, :, :], axis=-1)
        upper_vals = d_lig[np.triu_indices(len(lig_atoms), k=1)]
        if np.any(upper_vals < min_internal_nonbonded_angstrom):
            internal_ok = False
            failed.append("ligand_internal_atomic_collapse")
        # Check every heavy ligand atom has at least one covalent neighbor within plausible covalent sum * 1.35
        for idx, atom in enumerate(lig_atoms):
            if atom.element == "H":
                continue
            r_i = COVALENT_RADII.get(atom.element, 0.77)
            row = np.delete(d_lig[idx], idx)
            other_elems = [a.element for j, a in enumerate(lig_atoms) if j != idx]
            cov_max = [1.35 * (r_i + COVALENT_RADII.get(el, 0.77)) for el in other_elems]
            if not any(dist <= cmax for dist, cmax in zip(row, cov_max)):
                bond_ok = False
                failed.append("disconnected_or_stretched_ligand_bond")
                break

    clash_count = 0
    min_inter_dist: float | None = None
    if lig_atoms and prot_atoms:
        l_coords = np.array([[a.x, a.y, a.z] for a in lig_atoms], dtype=float)
        p_coords = np.array([[a.x, a.y, a.z] for a in prot_atoms], dtype=float)
        dists = np.linalg.norm(l_coords[:, None, :] - p_coords[None, :, :], axis=-1)
        min_inter_dist = round(float(dists.min()), 4)
        l_vdw = np.array([VDW_RADII.get(a.element, 1.70) for a in lig_atoms])[:, None]
        p_vdw = np.array([VDW_RADII.get(a.element, 1.70) for a in prot_atoms])[None, :]
        thresholds = vdw_clash_scale * (l_vdw + p_vdw)
        clash_count = int((dists < thresholds).sum())
        if clash_count > 0:
            failed.append(f"protein_ligand_steric_clashes({clash_count})")

    total_atoms = max(len(structure.atoms), 1)
    clash_score = round(100.0 * clash_count / total_atoms, 3)
    clash_free = clash_count == 0
    pose_valid = finite_ok and internal_ok and bond_ok and clash_free

    return PoseValidityReport(
        pose_valid=pose_valid,
        finite_coordinates=finite_ok,
        internal_steric_ok=internal_ok,
        bond_lengths_ok=bond_ok,
        protein_ligand_clash_free=clash_free,
        intermolecular_clash_count=clash_count,
        clash_score_per_100_atoms=clash_score,
        min_intermolecular_distance_angstrom=min_inter_dist,
        failed_checks=tuple(failed),
    )
