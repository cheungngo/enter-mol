"""Multiscale Representation Hierarchy R0..R6 and Explicit Partition-Refinement Verification (Section 5.1)."""
from __future__ import annotations

from typing import Hashable

from entermol.core.schemas.lifted import EpistemicInvariantError

REPRESENTATION_HIERARCHY_SPECS: dict[str, str] = {
    "R0": "Basic chemical identity and elemental composition",
    "R1": "Bulk physicochemical descriptors (MW, cLogP, TPSA, HBD/HBA)",
    "R2": "Standard chirality-blind 2D topological fingerprints",
    "R3": "Stereochemistry-aware 2D molecular representation",
    "R4": "Static 3D conformer or co-folded complex coordinates",
    "R5": "Multi-state 3D conformational ensemble observations",
    "R6": "Full molecular + experimental assay/target measurement context",
}


def verify_partition_refinement(
    coarse_keys: list[Hashable],
    fine_keys: list[Hashable],
) -> dict[str, object]:
    """Verify whether fine_keys mathematically refines coarse_keys:
    fine(x_i) == fine(x_j)  ==>  coarse(x_i) == coarse(x_j).
    """
    if len(coarse_keys) != len(fine_keys) or not coarse_keys:
        raise EpistemicInvariantError("verify_partition_refinement requires non-empty equal-length key lists.")

    fine_to_coarse: dict[Hashable, set[Hashable]] = {}
    for c_key, f_key in zip(coarse_keys, fine_keys):
        if c_key is None or f_key is None:
            raise EpistemicInvariantError("Representation keys cannot be None.")
        fine_to_coarse.setdefault(f_key, set()).add(c_key)

    violating_fine_keys = [str(fk) for fk, cset in fine_to_coarse.items() if len(cset) > 1]
    return {
        "is_exact_refinement": len(violating_fine_keys) == 0,
        "violating_fine_fibre_count": len(violating_fine_keys),
        "violating_fine_keys_sample": violating_fine_keys[:5],
        "coarse_unique_fibres": len(set(coarse_keys)),
        "fine_unique_fibres": len(set(fine_keys)),
    }
