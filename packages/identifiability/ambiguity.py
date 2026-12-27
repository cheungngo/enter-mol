"""Integrated representation identifiability & sensitivity audit."""
from __future__ import annotations

import numpy as np

from entermol.identifiability.counterexamples import CounterexampleWitness, witness_from_fibre_collision
from entermol.identifiability.fibres import ExactFibreAuditSummary, FibreRecord, audit_exact_fibres_detailed
from entermol.identifiability.modulus import ModulusCurvePoint, compute_empirical_modulus_curve


def evaluate_representation_identifiability(
    records: list[FibreRecord],
    observation_vectors: np.ndarray,
    representation_name: str = "2d_achiral_morgan",
    representation_version: str = "1.0",
    delta_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    exhaustive: bool = True,
) -> dict[str, object]:
    exact_res = audit_exact_fibres_detailed(records)
    summary: ExactFibreAuditSummary = exact_res.value
    curve: list[ModulusCurvePoint] = compute_empirical_modulus_curve(
        record_ids=[r.id for r in records],
        observations=observation_vectors,
        targets=[r.target for r in records],
        delta_grid=delta_grid,
        host_id=summary.host_id,
        representation_version=representation_version,
        exhaustive=exhaustive,
    )
    counterexamples: list[CounterexampleWitness] = [
        witness_from_fibre_collision(f"CEX-{idx + 1:03d}", w, representation_name)
        for idx, w in enumerate(summary.witnesses)
    ]
    return {
        "representation_name": representation_name,
        "representation_version": representation_version,
        "exact_fibres": summary.to_dict(),
        "modulus_curve": [pt.to_dict() for pt in curve],
        "counterexamples": [c.to_dict() for c in counterexamples],
        "provenance": exact_res.to_dict()["provenance"],
    }
