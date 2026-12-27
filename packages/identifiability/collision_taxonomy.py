"""Taxonomic classification of observed molecular representation collisions."""
from __future__ import annotations


def classify_collision_cause(
    same_2d_achiral: bool,
    same_2d_chiral: bool,
    same_assay_protocol: bool,
    discrepancy_magnitude: float,
    measurement_noise_floor: float = 0.30,
) -> str:
    if discrepancy_magnitude <= measurement_noise_floor and same_2d_chiral and same_assay_protocol:
        return "ASSAY_REPLICATE_NOISE"
    if same_2d_achiral and not same_2d_chiral:
        return "STEREOISOMER_CHIRAL_COLLISION"
    if same_2d_chiral and not same_assay_protocol:
        return "ASSAY_OR_CONTEXT_OMISSION_COLLISION"
    if same_2d_chiral and same_assay_protocol:
        return "CONFORMATIONAL_OR_TAUTOMERIC_3D_COLLISION"
    return "INTRINSIC_REPRESENTATION_INSUFFICIENCY"
