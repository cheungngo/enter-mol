"""CPU-first reproducible evaluation tasks (descriptors, Kabsch/PoseBusters, leakage audits)."""
from __future__ import annotations

from entermol.chemistry.descriptors.calculator import analyze_molecule


def run_batch_descriptor_job(smiles_batch: list[str]) -> list[dict[str, object]]:
    return [analyze_molecule(s, name=f"Batch-{i+1}").to_dict() for i, s in enumerate(smiles_batch)]
