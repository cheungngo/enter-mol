"""Versioned Multiscale Representation Schemas (`EMRL/1.0` vs `EMRL/2.0`, `ALG-020`, `SEP-097`)
and Explicit Partition-Refinement Verification.
"""
from __future__ import annotations

from typing import Hashable

from entermol.core.schemas.lifted import EpistemicInvariantError

REPRESENTATION_SCHEMA_V1 = "EMRL/1.0"
REPRESENTATION_SCHEMA_V2 = "EMRL/2.0"

# Historical v0.4 7-rung hierarchy (EMRL/1.0): R1 = Bulk physicochemical descriptors
REPRESENTATION_HIERARCHY_SPECS: dict[str, str] = {
    "R0": "Basic chemical identity and elemental composition",
    "R1": "Bulk physicochemical descriptors (MW, cLogP, TPSA, HBD/HBA)",
    "R2": "Standard chirality-blind 2D topological fingerprints",
    "R3": "Stereochemistry-aware 2D molecular representation",
    "R4": "Static 3D conformer or co-folded complex coordinates",
    "R5": "Multi-state 3D conformational ensemble observations",
    "R6": "Full molecular + experimental assay/target measurement context",
}

# Canonical Λ5/Λ6 9-rung resolution ladder (EMRL/2.0): R1 = Connectivity
REPRESENTATION_HIERARCHY_V2_SPECS: dict[str, str] = {
    "R0": "Composition",
    "R1": "Connectivity",
    "R2": "Fingerprint",
    "R3": "Stereochemical representation",
    "R4": "Existing structural observation",
    "R5": "Existing ensemble distribution",
    "R6": "Assay context",
    "R7": "Cellular context",
    "R8": "Organism-level evidence",
}

VERSIONED_REPRESENTATION_SCHEMAS: dict[str, dict[str, str]] = {
    REPRESENTATION_SCHEMA_V1: REPRESENTATION_HIERARCHY_SPECS,
    REPRESENTATION_SCHEMA_V2: REPRESENTATION_HIERARCHY_V2_SPECS,
}


def resolve_versioned_representation(rung_id: str, schema: str = REPRESENTATION_SCHEMA_V2) -> dict[str, object]:
    """Resolve a rung identifier under an explicit versioned contract (`EMRL/1.0` or `EMRL/2.0`, `SEP-097`)."""
    if schema not in VERSIONED_REPRESENTATION_SCHEMAS:
        raise EpistemicInvariantError(f"Unknown representation schema {schema!r}; expected EMRL/1.0 or EMRL/2.0.")
    table = VERSIONED_REPRESENTATION_SCHEMAS[schema]
    if rung_id not in table:
        raise EpistemicInvariantError(f"Rung {rung_id!r} is not defined in schema {schema!r}.")
    cross_schema_conflict = (
        rung_id in REPRESENTATION_HIERARCHY_SPECS
        and rung_id in REPRESENTATION_HIERARCHY_V2_SPECS
        and REPRESENTATION_HIERARCHY_SPECS[rung_id] != REPRESENTATION_HIERARCHY_V2_SPECS[rung_id]
    )
    return {
        "representation_id": rung_id,
        "representation_schema": schema,
        "definition": table[rung_id],
        "cross_schema_definition_differs": cross_schema_conflict,
        "refinement_verified": False,
        "applicable_rules": ["SEP-087", "SEP-097"],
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
