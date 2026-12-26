"""OpenMM trajectory & water-site summary import adapter."""
from __future__ import annotations

from entermol.physics.trajectories.dynamics import analyze_trajectory_retention, classify_water_sites


class OpenMMAdapter:
    def metadata(self) -> dict[str, object]:
        return {"model_id": "ENGINE-OPENMM", "name": "OpenMM", "license": "MIT / LGPL"}

    def capabilities(self) -> list[str]:
        return ["trajectory_retention_import", "water_thermodynamics_import"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "times_ns" in artifact and "ligand_rmsd_a" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[dict[str, object]]:
        retention = analyze_trajectory_retention(
            [float(t) for t in results["times_ns"]],  # type: ignore[union-attr]
            [float(r) for r in results["ligand_rmsd_a"]],  # type: ignore[union-attr]
        )
        waters = classify_water_sites(results.get("water_sites", []))  # type: ignore[arg-type]
        return [{"entity_id": entity_id, "run_id": run_id, "retention": retention, "water_sites": waters}]
