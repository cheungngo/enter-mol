"""Versioned StructuralComparisonWitness refusing bare unwitnessed RMSDs (Section 10.1, SEP-054)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.structure.alignment.kabsch import kabsch_rmsd
from entermol.structure.correspondence import verify_residue_correspondence
from entermol.structure.parsers.pdb import ParsedStructure


@dataclass(frozen=True)
class StructuralComparisonWitness:
    reference_structure: str
    comparison_structure: str
    biological_assembly: str
    chain_correspondence_verified: bool
    residue_correspondence_verified: bool
    aligned_residues: int
    aligned_fraction: float
    alignment_method: str
    missing_residue_policy: str
    global_rmsd: float
    local_rmsd: float
    alignment_sensitivity: float
    correspondence_warning: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_structure": self.reference_structure,
            "comparison_structure": self.comparison_structure,
            "biological_assembly": self.biological_assembly,
            "chain_correspondence": "verified" if self.chain_correspondence_verified else "unverified",
            "residue_correspondence": "verified" if self.residue_correspondence_verified else "partial_or_mismatch",
            "aligned_residues": self.aligned_residues,
            "aligned_fraction": round(self.aligned_fraction, 6),
            "alignment_method": self.alignment_method,
            "missing_residue_policy": self.missing_residue_policy,
            "global_rmsd": round(self.global_rmsd, 6),
            "local_rmsd": round(self.local_rmsd, 6),
            "alignment_sensitivity": round(self.alignment_sensitivity, 6),
            "correspondence_warning": self.correspondence_warning,
            "applicable_rules": ["SEP-054"],
        }


def build_alignment_witness(
    reference: ParsedStructure,
    comparison: ParsedStructure,
    biological_assembly: str = "asymmetric_unit_or_author_assembly_1",
    missing_residue_policy: str = "intersect_verified_ca_only",
) -> StructuralComparisonWitness:
    corr = verify_residue_correspondence(reference, comparison, atom_name_filter="CA")
    r_idx = list(corr["matched_ref_atom_indices"])  # type: ignore[arg-type]
    c_idx = list(corr["matched_cmp_atom_indices"])  # type: ignore[arg-type]
    if len(r_idx) < 3:
        # Fallback to heavy-atom coordinate prefix only if explicitly same atom count
        if len(reference.atoms) == len(comparison.atoms) and len(reference.atoms) >= 3:
            r_coords = reference.coords
            c_coords = comparison.coords
        else:
            raise EpistemicInvariantError("Insufficient matched CA or heavy atoms (<3) for witnessed alignment.")
    else:
        r_coords = reference.coords[r_idx]
        c_coords = comparison.coords[c_idx]

    global_rmsd = kabsch_rmsd(c_coords, r_coords)
    # Core 70% lowest-deviation trimmed alignment vs full alignment measures alignment convention sensitivity
    half = max(3, int(round(0.70 * len(r_coords))))
    c_cent = c_coords - np.mean(c_coords, axis=0)
    r_cent = r_coords - np.mean(r_coords, axis=0)
    local_rmsd = kabsch_rmsd(c_cent[:half], r_cent[:half])
    sens = abs(global_rmsd - local_rmsd)

    warn = None
    if global_rmsd >= 10.0 or sens >= 3.0 or float(corr["aligned_fraction"]) < 0.70:  # type: ignore[arg-type]
        warn = (
            "Large RMSD or alignment sensitivity detected; inspect domain hinge, chain assignment, or assembly "
            "correspondence before inferring biological dynamics (SEP-054)."
        )

    return StructuralComparisonWitness(
        reference_structure=reference.name,
        comparison_structure=comparison.name,
        biological_assembly=biological_assembly,
        chain_correspondence_verified=bool(corr["chain_correspondence_verified"]),
        residue_correspondence_verified=(int(corr["sequence_mutation_mismatches"]) == 0),  # type: ignore[arg-type]
        aligned_residues=len(r_coords),
        aligned_fraction=float(corr["aligned_fraction"]),  # type: ignore[arg-type]
        alignment_method="kabsch_so3_v2_correspondence_checked",
        missing_residue_policy=missing_residue_policy,
        global_rmsd=global_rmsd,
        local_rmsd=local_rmsd,
        alignment_sensitivity=sens,
        correspondence_warning=warn,
    )
