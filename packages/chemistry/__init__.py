"""Chemical intelligence: SMILES parsing, identity, descriptors, circular fingerprints, scaffolds, 2D SVG, and RLVR reasoning."""

from entermol.chemistry.descriptors.calculator import analyze_molecule, compute_descriptors
from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.chemistry.identity.smiles import ParsedMolecule, extract_murcko_scaffold_signature, parse_smiles
from entermol.chemistry.reasoning.evaluator import (
    RLVR_BENCHMARK_CATEGORIES,
    ReasoningBenchmarkItem,
    ReasoningResponseDecomposition,
    decompose_reasoning_response,
    evaluate_verifiable_reasoning_benchmark,
)
from entermol.chemistry.similarity.metrics import dice_similarity, pairwise_tanimoto_matrix, tanimoto_similarity
from entermol.chemistry.visualization.svg2d import render_molecule_svg

__all__ = [
    "ParsedMolecule",
    "RLVR_BENCHMARK_CATEGORIES",
    "ReasoningBenchmarkItem",
    "ReasoningResponseDecomposition",
    "analyze_molecule",
    "circular_fingerprint",
    "compute_descriptors",
    "decompose_reasoning_response",
    "dice_similarity",
    "evaluate_verifiable_reasoning_benchmark",
    "extract_murcko_scaffold_signature",
    "pairwise_tanimoto_matrix",
    "parse_smiles",
    "render_molecule_svg",
    "tanimoto_similarity",
]
