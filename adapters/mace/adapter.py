"""MACE-OFF23/24 potential adapter enforcing neutral-organic domain checks and code-vs-weights license metadata."""
from __future__ import annotations

from entermol.core.entities.models import Prediction
from entermol.core.units.conversions import convert_energy
from entermol.physics.forcefields.applicability import evaluate_forcefield_domain


class MaceOffAdapter:
    def metadata(self) -> dict[str, object]:
        return {
            "model_id": "MODEL-MACE-OFF24",
            "name": "MACE-OFF24(M)",
            "code_license": "MIT",
            "weights_license": "Model-specific academic/commercial review required (SEP-009)",
            "supports_charged_species": False,
        }

    def capabilities(self) -> list[str]:
        return ["conformer_energy_import", "applicability_domain_audit"]

    def validate_artifact(self, artifact: dict[str, object]) -> bool:
        return "energies" in artifact and "unit" in artifact

    def normalize_results(self, results: dict[str, object], entity_id: str, run_id: str) -> list[Prediction]:
        unit = str(results.get("unit", "eV"))
        energies = [ convert_energy(float(e), unit, "kcal/mol") for e in results["energies"] ]  # type: ignore[union-attr]
        e_min = min(energies)
        domain_eval = evaluate_forcefield_domain(
            "MACE-OFF24",
            set(results.get("elements", ["C", "H", "N", "O"])),  # type: ignore[arg-type]
            int(results.get("formal_charge", 0)),  # type: ignore[arg-type]
            bool(results.get("is_macrocycle", False)),
        )
        return [
            Prediction(
                id=f"PRED-{run_id}-MACE-CONF-{idx}",
                entity_id=entity_id,
                endpoint="conformer_relative_energy_kcal_mol",
                value=round(e - e_min, 5),
                unit="kcal/mol",
                model_id="MODEL-MACE-OFF24",
                model_version="2024-M",
                run_id=run_id,
                applicability_domain=domain_eval["status"],  # type: ignore[arg-type]
            )
            for idx, e in enumerate(energies)
        ]
