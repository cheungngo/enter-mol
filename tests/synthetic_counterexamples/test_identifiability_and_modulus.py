from __future__ import annotations

import math
import numpy as np

from entermol.identifiability import (
    FibreRecord,
    ModulusCertificateKind,
    audit_exact_fibres,
    audit_exact_fibres_detailed,
    compute_empirical_modulus_curve,
    compute_interval_certified_separation,
)


def test_exact_fibre_collision_minimax_bound_and_interval_overlap() -> None:
    records = [
        FibreRecord("R-ISO", "OBS_SAME", 9.0, unit="pKi", host_id="H-1", uncertainty_half_width=0.2),
        FibreRecord("S-ISO", "OBS_SAME", 5.0, unit="pKi", host_id="H-1", uncertainty_half_width=0.2),
        FibreRecord("MISS-1", "OBS_SAME", None, unit="pKi", host_id="H-1"),
    ]
    witnesses = audit_exact_fibres(records)
    assert len(witnesses) == 1
    w = witnesses[0]
    assert math.isclose(w.diameter, 4.0)
    assert math.isclose(w.minimax_lower_bound, 2.0)
    # Intervals [8.8, 9.2] vs [4.8, 5.2] -> certified separation = 8.8 - 5.2 = 3.6
    assert math.isclose(w.certified_diameter, 3.6)
    assert math.isclose(w.certified_minimax_lower_bound, 1.8)

    detailed = audit_exact_fibres_detailed(records).value
    assert detailed.excluded_missing_records == 1

    # Overlapping measurement intervals yield certified separation = 0.0 (avoids false noise collision)
    assert compute_interval_certified_separation([(5.0, 5.6), (5.4, 6.0)]) == 0.0


def test_modulus_monotonicity_empty_neighbourhood_and_approximate_certificate() -> None:
    ids = ["M1", "M2", "M3"]
    obs = np.array([[0.0], [0.20], [0.55]])
    targets = [4.0, 5.5, 8.2]

    # At delta = 0.05, no pairs are within <= 0.05 -> must be Lifted.missing, NOT 0.0!
    curve = compute_empirical_modulus_curve(
        record_ids=ids,
        observations=obs,
        targets=targets,
        delta_grid=(0.0, 0.05, 0.25, 0.60),
        exhaustive=True,
    )
    assert curve[0].omega.is_missing is True
    assert curve[0].omega.to_dict()["zero_imputed"] is False
    assert curve[1].omega.is_missing is True
    assert curve[2].omega.unwrap() == 1.5
    assert curve[2].certificate_kind == ModulusCertificateKind.EMPIRICAL_EXACT
    assert curve[3].omega.unwrap() == 4.2
    # Monotonicity across non-empty neighborhoods
    assert curve[3].omega.unwrap() >= curve[2].omega.unwrap()

    approx_curve = compute_empirical_modulus_curve(
        record_ids=ids,
        observations=obs,
        targets=targets,
        delta_grid=(0.25, 0.60),
        exhaustive=False,
        max_sampled_pairs=2,
    )
    assert all(pt.certificate_kind == ModulusCertificateKind.EMPIRICAL_APPROXIMATE for pt in approx_curve)
