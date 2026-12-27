"""Structural intelligence v0.4: PDB/mmCIF parsers, Kabsch SVD alignment, correspondence witnesses,
alignment convention sensitivity D_align, B-factor resolution adjustment, and PoseBusters checks."""

from entermol.structure.alignment.kabsch import AlignmentMetrics, compare_coordinates, kabsch_rmsd, lddt_score, tm_score
from entermol.structure.alignment_sensitivity import (
    audit_bfactor_resolution_adjustment,
    compute_alignment_convention_sensitivity,
)
from entermol.structure.alignment_witness import StructuralComparisonWitness, build_alignment_witness
from entermol.structure.comparison.card import build_structure_evidence_card
from entermol.structure.confidence.disagreement import ensemble_pairwise_rmsd
from entermol.structure.correspondence import verify_residue_correspondence
from entermol.structure.parsers.pdb import Atom3D, ParsedStructure, parse_mmcif, parse_pdb
from entermol.structure.validation.posebusters_like import PoseValidityReport, validate_pose_geometry

__all__ = [
    "AlignmentMetrics",
    "Atom3D",
    "ParsedStructure",
    "PoseValidityReport",
    "StructuralComparisonWitness",
    "audit_bfactor_resolution_adjustment",
    "build_alignment_witness",
    "build_structure_evidence_card",
    "compare_coordinates",
    "compute_alignment_convention_sensitivity",
    "ensemble_pairwise_rmsd",
    "kabsch_rmsd",
    "lddt_score",
    "parse_mmcif",
    "parse_pdb",
    "tm_score",
    "validate_pose_geometry",
    "verify_residue_correspondence",
]
