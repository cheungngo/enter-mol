"""AIMNet2 / AIMNet2-macro potential adapter supporting charged drug-like molecules and macrocyclic peptides."""
from __future__ import annotations

from entermol.core.entities.models import Prediction
from entermol.core.units.conversions import convert_energy
from entermol.physics.forcefields.applicability import evaluate_forcefield_domain


class AIMNet2Adapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-AIMNET2-MACRO",
            "name": "AIMNet2-macro",
            "license": "MIT",
            "supports_charged_species": True,
            "supports_macrocycles": True,
        }

    def capabilities(self) -> list[str]:
        return ["conformer_energy_import", "macrocycle_rank_evaluation"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "energies" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[Prediction]:
        unit = str(results.get("unit", "kcal/mol"))
        energies = [convert_energy(float(e), unit, "kcal/mol") for e in results["energies"]]  # type: ignore[union-attr]
        e_min = min(energies)
        domain_eval = evaluate_forcefield_domain(
            "AIMNet2-macro",
            set(results.get("elements", ["C", "H", "N", "O"])),  # type: ignore[arg-type]
            int(results.get("formal_charge", 0)),  # type: ignore[arg-type]
            bool(results.get("is_macrocycle", True)),
        )
        return [
            Prediction(
                id=f"PRED-{run_id}-AIMNET2-CONF-{idx}",
                entity_id=entity_id,
                endpoint="conformer_relative_energy_kcal_mol",
                value=round(e - e_min, 5),
                unit="kcal/mol",
                model_id="MODEL-AIMNET2-MACRO",
                model_version="2025-macro",
                run_id=run_id,
                applicability_domain=domain_eval["status"],  # type: ignore[arg-type]
            )
            for idx, e in enumerate(energies)
        ]
