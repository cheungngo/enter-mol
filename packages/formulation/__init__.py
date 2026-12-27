"""M30 (`enter_formulation`) — Solid-state polymorph, salt vs parent & pH/medium solubility audit."""
from __future__ import annotations


def compare_formulation_solubility_records(
    rec_a: dict[str, object],
    rec_b: dict[str, object],
) -> dict[str, object]:
    mismatches = [
        field
        for field in ("solid_form_polymorph", "salt_or_free_form", "medium", "ph", "temperature_c")
        if rec_a.get(field) != rec_b.get(field)
    ]
    return {
        "directly_comparable": len(mismatches) == 0,
        "condition_mismatches": mismatches,
    }
