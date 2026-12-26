from __future__ import annotations

import math
import pytest

from entermol.core import (
    EpistemicInvariantError,
    Lifted,
    MissingReason,
    Provenance,
    UnitDimensionalityError,
    convert_affinity,
    convert_energy,
    convert_length,
)


def test_lifted_forbids_none_nan_and_boolean_coercion() -> None:
    val = Lifted.of(0.0)
    assert val.is_present is True
    assert val.unwrap() == 0.0

    miss = Lifted.missing(MissingReason.NOT_MEASURED, "no assay")
    assert miss.is_missing is True
    assert miss.to_dict()["zero_imputed"] is False

    with pytest.raises(TypeError):
        bool(val)
    with pytest.raises(TypeError):
        bool(miss)
    with pytest.raises(EpistemicInvariantError):
        Lifted.of(None)
    with pytest.raises(EpistemicInvariantError):
        Lifted.of(float("nan"))
    with pytest.raises(EpistemicInvariantError):
        miss.unwrap()


def test_provenance_enforces_bar_increment_zero() -> None:
    p = Provenance(engine="test")
    assert p.bar_increment == 0
    with pytest.raises(EpistemicInvariantError):
        Provenance(engine="test", bar_increment=1)


def test_unit_conversions_and_dimensionality_guards() -> None:
    assert math.isclose(convert_energy(1.0, "kcal/mol", "kJ/mol"), 4.184, rel_tol=1e-6)
    assert math.isclose(convert_length(1.5, "nm", "A"), 15.0, rel_tol=1e-6)

    # Boltz-2 log10(IC50 in uM) = -3.0 corresponds to 1 nM (pIC50 = 9.0)
    assert math.isclose(convert_affinity(-3.0, "log10_uM", "nM"), 1.0, rel_tol=1e-6)
    assert math.isclose(convert_affinity(1.0, "nM", "pIC50"), 9.0, rel_tol=1e-6)
    dg = convert_affinity(1.0, "nM", "kcal/mol", temperature_k=298.15)
    assert -12.5 < dg < -12.0

    # Dimensionless ipTM or probability cannot be converted to kcal/mol (SEP-002/003)
    with pytest.raises(UnitDimensionalityError):
        convert_energy(0.91, "iptm", "kcal/mol")
    with pytest.raises(UnitDimensionalityError):
        convert_affinity(0.88, "probability", "kcal/mol")
