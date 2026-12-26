"""Critical MLIP applicability-domain and separate software-vs-weights license auditor."""
from __future__ import annotations

from entermol.core.entities.models import ApplicabilityStatus

_ENGINE_SPECS: dict[str, dict[str, object]] = {
    "MACE-OFF24": {
        "elements": {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"},
        "supports_charged": False,
        "supports_macrocycles": True,
        "long_range_electrostatics": "short_range_cutoff_only",
        "reference_dft": "wB97M-D3(BJ)/def2-TZVPPD (SPICE)",
        "code_license": "MIT",
        "weights_license": "ASL / model-specific check required (SEP-009)",
    },
    "AIMNet2-macro": {
        "elements": {"H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "As", "Se", "Br", "I"},
        "supports_charged": True,
        "supports_macrocycles": True,
        "long_range_electrostatics": "explicit_neural_coulomb_and_dispersion",
        "reference_dft": "wB97M-D3/def2-TZVPP + continual macrocycle fine-tuning (<25k conformers)",
        "code_license": "MIT",
        "weights_license": "MIT",
    },
    "OpenMM-GAFF2": {
        "elements": {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Na", "K", "Mg", "Ca", "Zn"},
        "supports_charged": True,
        "supports_macrocycles": True,
        "long_range_electrostatics": "PME_explicit_solvent",
        "reference_dft": "classical_fixed_charge_empirical",
        "code_license": "MIT/LGPL",
        "weights_license": "open_parameters",
    },
}


def evaluate_forcefield_domain(
    engine_name: str,
    elements: set[str],
    formal_charge: int,
    is_macrocycle: bool = False,
) -> dict[str, object]:
    if engine_name not in _ENGINE_SPECS:
        return {
            "engine": engine_name,
            "status": ApplicabilityStatus.UNKNOWN.value,
            "reasons": ["Unregistered physics potential."],
        }
    spec = _ENGINE_SPECS[engine_name]
    allowed_elems = spec["elements"]  # type: ignore[assignment]
    reasons: list[str] = []
    status = ApplicabilityStatus.IN_DOMAIN

    unsupported = sorted(elements - allowed_elems)  # type: ignore[operator]
    if unsupported:
        status = ApplicabilityStatus.OUT_OF_DOMAIN
        reasons.append(f"Unsupported elements for {engine_name}: {unsupported}")

    if formal_charge != 0 and not bool(spec["supports_charged"]):
        status = ApplicabilityStatus.OUT_OF_DOMAIN
        reasons.append(
            f"{engine_name} is trained strictly on neutral organic molecules (formal_charge={formal_charge})."
        )

    if is_macrocycle and engine_name == "MACE-OFF24":
        status = (
            ApplicabilityStatus.BORDERLINE
            if status == ApplicabilityStatus.IN_DOMAIN
            else status
        )
        reasons.append("Short-range cutoff lacks explicit long-range polarizable electrostatics across large macrocycles.")

    return {
        "engine": engine_name,
        "status": status.value,
        "reference_method": spec["reference_dft"],
        "long_range_treatment": spec["long_range_electrostatics"],
        "code_license": spec["code_license"],
        "weights_license": spec["weights_license"],
        "reasons": reasons or ["All elements and charge states fall inside documented training distribution."],
    }
