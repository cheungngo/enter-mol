"""Chemical intelligence: SMILES parsing, identity, descriptors, circular fingerprints, scaffolds, and 2D SVG."""

from entermol.chemistry.descriptors.calculator import analyze_molecule, compute_descriptors
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.chemistry.identity.smiles import ParsedMolecule, extract_murcko_scaffold_signature, parse_smiles
from entermol.chemistry.similarity.metrics import dice_similarity, pairwise_tanimoto_matrix, tanimoto_similarity
from entermol.chemistry.visualization.svg2d import render_molecule_svg

__all__ = [
    "ParsedMolecule",
    "analyze_molecule",
    "circular_fingerprint",
    "compute_descriptors",
    "dice_similarity",
    "extract_murcko_scaffold_signature",
    "pairwise_tanimoto_matrix",
    "parse_smiles",
    "render_molecule_svg",
    "tanimoto_similarity",
]
