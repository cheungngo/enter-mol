"""M28 (`enter_natural`) — Pure compound vs botanical extract/mixture & assay interference audit (`SEP-077`)."""
from __future__ import annotations


def audit_natural_product_record(
    record_id: str,
    material_type: str,  # "pure_isolated_compound" | "botanical_extract" | "crude_fraction_mixture"
    has_pains_or_redox_alert: bool,
    orthogonal_counterscreen_passed: bool = False,
) -> dict[str, object]:
    is_pure = material_type == "pure_isolated_compound"
    single_molecule_attributable = is_pure and ((not has_pains_or_redox_alert) or orthogonal_counterscreen_passed)
    return {
        "record_id": record_id,
        "material_type": material_type,
        "single_constituent_mechanism_attributable": single_molecule_attributable,
        "interference_risk_flagged": has_pains_or_redox_alert and (not orthogonal_counterscreen_passed),
        "applicable_rules": [] if single_molecule_attributable else ["SEP-055", "SEP-077"],
    }
