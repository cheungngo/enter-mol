"""10-axis Reference Comparability Engine for Universal Atomistic Models (Section 12.2, SEP-016..SEP-019)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from entermol.atomistic.reference_sets import AtomisticConventions, AtomisticEvaluationReport
from entermol.core.units.conversions import UnitDimensionalityError, convert_energy


class AtomisticComparabilityDecision(str, Enum):
    COMPARABLE = "COMPARABLE"
    COMPARABLE_AFTER_UNIT_CONVERSION = "COMPARABLE_AFTER_UNIT_CONVERSION"
    INCOMPATIBLE_REFERENCE = "INCOMPATIBLE_REFERENCE"
    INCOMPATIBLE_COMPOSITION = "INCOMPATIBLE_COMPOSITION"
    UNDECLARED_REFERENCE = "UNDECLARED_REFERENCE"
    INSUFFICIENT_METADATA = "INSUFFICIENT_METADATA"


@dataclass(frozen=True)
class AtomisticComparabilityResult:
    decision: AtomisticComparabilityDecision
    target_energy_unit: str
    reasons: tuple[str, ...]

    @property
    def is_admissible(self) -> bool:
        return self.decision in (
            AtomisticComparabilityDecision.COMPARABLE,
            AtomisticComparabilityDecision.COMPARABLE_AFTER_UNIT_CONVERSION,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "decision": self.decision.value,
            "is_admissible": self.is_admissible,
            "target_energy_unit": self.target_energy_unit,
            "reasons": list(self.reasons),
        }


def check_atomistic_comparability(
    left: AtomisticEvaluationReport | AtomisticConventions,
    right: AtomisticEvaluationReport | AtomisticConventions,
) -> AtomisticComparabilityResult:
    lc = left.conventions if isinstance(left, AtomisticEvaluationReport) else left
    rc = right.conventions if isinstance(right, AtomisticEvaluationReport) else right

    if isinstance(left, AtomisticEvaluationReport) and isinstance(right, AtomisticEvaluationReport):
        if not left.checkpoint_revision or not right.checkpoint_revision:
            return AtomisticComparabilityResult(
                AtomisticComparabilityDecision.INSUFFICIENT_METADATA,
                lc.energy_unit,
                ("Missing checkpoint_revision on one or both atomistic reports.",),
            )
        if not left.reference_dataset_version or not right.reference_dataset_version:
            return AtomisticComparabilityResult(
                AtomisticComparabilityDecision.INSUFFICIENT_METADATA,
                lc.energy_unit,
                ("Missing reference_dataset_version.",),
            )
        if (
            left.reference_dataset_id != right.reference_dataset_id
            or left.reference_dataset_version != right.reference_dataset_version
        ):
            return AtomisticComparabilityResult(
                AtomisticComparabilityDecision.INCOMPATIBLE_REFERENCE,
                lc.energy_unit,
                (
                    f"Reference dataset mismatch: {left.reference_dataset_id}@{left.reference_dataset_version} "
                    f"vs {right.reference_dataset_id}@{right.reference_dataset_version}.",
                ),
            )

    if lc.charge_convention is None or rc.charge_convention is None or lc.spin_multiplicity is None or rc.spin_multiplicity is None:
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.INSUFFICIENT_METADATA,
            lc.energy_unit,
            ("Missing charge_convention or spin_multiplicity metadata.",),
        )

    if not lc.level_of_theory or not rc.level_of_theory:
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.INSUFFICIENT_METADATA,
            lc.energy_unit,
            ("Missing DFT level_of_theory metadata.",),
        )

    if (
        not lc.energy_reference
        or not rc.energy_reference
        or lc.energy_reference.lower() in ("undeclared", "unknown")
        or rc.energy_reference.lower() in ("undeclared", "unknown")
        or lc.periodic_boundary == "UNDECLARED"
        or rc.periodic_boundary == "UNDECLARED"
    ):
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.UNDECLARED_REFERENCE,
            lc.energy_unit,
            ("Undeclared energy reference or periodic boundary convention.",),
        )

    if lc.composition != rc.composition:
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.INCOMPATIBLE_COMPOSITION,
            lc.energy_unit,
            (f"Chemical composition mismatch: {lc.composition} vs {rc.composition}.",),
        )

    if lc.atom_ordering != rc.atom_ordering:
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.INCOMPATIBLE_COMPOSITION,
            lc.energy_unit,
            (f"Atom ordering mismatch: {lc.atom_ordering} vs {rc.atom_ordering}.",),
        )

    ref_mismatches: list[str] = []
    if lc.charge_convention != rc.charge_convention:
        ref_mismatches.append(f"charge ({lc.charge_convention} vs {rc.charge_convention})")
    if lc.spin_multiplicity != rc.spin_multiplicity:
        ref_mismatches.append(f"spin ({lc.spin_multiplicity} vs {rc.spin_multiplicity})")
    if lc.periodic_boundary != rc.periodic_boundary:
        ref_mismatches.append(f"PBC ({lc.periodic_boundary} vs {rc.periodic_boundary})")
    if lc.energy_reference != rc.energy_reference:
        ref_mismatches.append(f"energy_reference ({lc.energy_reference} vs {rc.energy_reference})")
    if lc.level_of_theory != rc.level_of_theory:
        ref_mismatches.append(f"level_of_theory ({lc.level_of_theory} vs {rc.level_of_theory})")
    if lc.force_reduction_convention != rc.force_reduction_convention:
        ref_mismatches.append(
            f"force_reduction ({lc.force_reduction_convention} vs {rc.force_reduction_convention})"
        )

    if ref_mismatches:
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.INCOMPATIBLE_REFERENCE,
            lc.energy_unit,
            tuple(ref_mismatches),
        )

    if lc.energy_unit != rc.energy_unit:
        try:
            convert_energy(1.0, rc.energy_unit, lc.energy_unit)
        except UnitDimensionalityError as exc:
            return AtomisticComparabilityResult(
                AtomisticComparabilityDecision.INCOMPATIBLE_REFERENCE,
                lc.energy_unit,
                (str(exc),),
            )
        return AtomisticComparabilityResult(
            AtomisticComparabilityDecision.COMPARABLE_AFTER_UNIT_CONVERSION,
            lc.energy_unit,
            (f"Convert {rc.energy_unit} -> {lc.energy_unit}.",),
        )

    return AtomisticComparabilityResult(
        AtomisticComparabilityDecision.COMPARABLE,
        lc.energy_unit,
        ("All 10 composition, spin/charge, PBC, level-of-theory, and reference axes match.",),
    )
