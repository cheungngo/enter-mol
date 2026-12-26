"""Mol* 3D workspace layer descriptor separating experimental crystal density, predicted confidence, and clash overlays."""
from __future__ import annotations

from entermol.structure.parsers.pdb import ParsedStructure
from entermol.structure.validation.posebusters_like import PoseValidityReport


def build_molstar_viewer_state(
    structure: ParsedStructure,
    validity: PoseValidityReport,
    color_scheme: str = "plddt_confidence",
) -> dict[str, object]:
    return {
        "structure_name": structure.name,
        "atom_count": len(structure.atoms),
        "ligand_residues": sorted({a.resname for a in structure.ligand_atoms()}),
        "mean_bfactor_or_plddt": structure.mean_plddt(),
        "layers": {
            "polymer_cartoon": {"visible": True, "color_scheme": color_scheme},
            "ligand_ball_and_stick": {"visible": True, "highlight_clashes": not validity.pose_valid},
            "posebusters_clash_markers": {
                "visible": not validity.protein_ligand_clash_free,
                "clash_count": validity.intermolecular_clash_count,
            },
        },
        "separation_warning": "SEP-002: High pLDDT/ipTM coloring reflects model confidence, not experimental electron-density certainty.",
    }
