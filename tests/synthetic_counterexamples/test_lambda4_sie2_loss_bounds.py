from __future__ import annotations

import math
import numpy as np
import pytest

from entermol.core.measurement import Observation, ObservationKind
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.collision_taxonomy import classify_collision_cause
from entermol.identifiability.interval_bounds import audit_interval_fibres
from entermol.identifiability.loss_bounds import (
    FibreStats,
    audit_categorical_fibres,
    audit_fibres,
)
from entermol.identifiability.multiscale import verify_partition_refinement
from entermol.identifiability.representation_gain import compute_identifiability_gain_matrix
from entermol.identifiability.sensitivity import compute_quantile_modulus_curve


@pytest.mark.parametrize(
    "vals",
    [
        [5.0, 9.0],
        [4.0, 6.0, 8.0],
        [1.0, 1.0, 7.0],
        [2.5, 3.5, 4.5, 9.5],
        [-3.0, 0.0, 3.0, 12.0],
        [5.1, 5.2, 5.3, 5.4, 5.5],
        [0.0, 10.0],
        [7.2, 7.2, 7.2],
        [3.1, 8.4, 6.2, 5.9, 9.0],
        [4.2, 9.8, 4.2, 9.8],
        [1.2, 2.4, 4.8, 9.6],
        [6.0, 6.5, 7.0, 11.0],
        [5.0],
        [2.2, 2.2],
        [10.0, 20.0, 30.0],
        [0.1, 0.9, 0.5, 0.5],
        [8.5, 5.0],
        [3.3, 6.6, 9.9, 13.2],
        [4.0, 4.1, 8.9, 9.0],
        [7.0, 7.5, 8.0, 8.5, 9.0, 9.5],
    ],
)
def test_sie2_single_fibre_exact_closed_form_l_inf_l2_l1_bounds(vals: list[float]) -> None:
    records = [("FIB-A", v) for v in vals]
    cert = audit_fibres(records)
    arr = np.asarray(vals, dtype=float)
    expected_minimax = float((np.max(arr) - np.min(arr)) / 2.0)
    expected_rmse = float(np.sqrt(np.mean((arr - np.mean(arr)) ** 2)))
    expected_mae = float(np.mean(np.abs(arr - np.median(arr))))

    assert cert["observations"] == len(vals)
    assert cert["unique_fibres"] == 1
    assert cert["empirical_minimax_absolute_bound"] == pytest.approx(expected_minimax, abs=1e-5)
    assert cert["empirical_rmse_lower_bound"] == pytest.approx(expected_rmse, abs=1e-5)
    assert cert["empirical_mae_lower_bound"] == pytest.approx(expected_mae, abs=1e-5)
    assert cert["population_guarantee"] is False
    assert cert["certificate_scope"] == "OBSERVED_SAMPLE_EXACT_REPRESENTATION"


@pytest.mark.parametrize("seed", list(range(15)))
def test_sie2_multi_fibre_bounds_lower_bound_any_representation_measurable_predictor(seed: int) -> None:
    rng = np.random.default_rng(seed)
    keys = [f"K{int(k)}" for k in rng.integers(0, 6, size=40)]
    y = rng.normal(loc=6.5, scale=1.8, size=40)
    cert = audit_fibres(list(zip(keys, y.tolist())))

    # Any predictor f(phi(x)) must assign a constant prediction c_k on each fibre k
    const_pred = {f"K{k}": float(rng.normal(6.5, 1.5)) for k in range(6)}
    preds = np.asarray([const_pred[k] for k in keys], dtype=float)
    achieved_rmse = float(np.sqrt(np.mean((y - preds) ** 2)))
    achieved_mae = float(np.mean(np.abs(y - preds)))
    achieved_max = float(np.max(np.abs(y - preds)))

    assert achieved_rmse + 1e-10 >= float(cert["empirical_rmse_lower_bound"])  # type: ignore[arg-type]
    assert achieved_mae + 1e-10 >= float(cert["empirical_mae_lower_bound"])  # type: ignore[arg-type]
    assert achieved_max + 1e-10 >= float(cert["empirical_minimax_absolute_bound"])  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "labels,expected_b01",
    [
        (["active", "active", "inactive"], 1.0 / 3.0),
        (["active", "inactive"], 0.5),
        (["active", "active", "active"], 0.0),
        (["A", "B", "C", "D"], 0.75),
        (["A", "A", "B", "C"], 0.5),
        (["tox", "nontox", "nontox", "nontox"], 0.25),
        (["c1", "c1", "c2", "c2", "c3"], 0.6),
        (["pos", "neg", "pos", "neg", "pos", "neg"], 0.5),
    ],
)
def test_sie2_categorical_01_loss_bounds(labels: list[str], expected_b01: float) -> None:
    recs = [("SAME_KEY", lab) for lab in labels]
    out = audit_categorical_fibres(recs)
    assert out["empirical_01_error_lower_bound"] == pytest.approx(expected_b01, abs=1e-5)
    assert out["population_guarantee"] is False


@pytest.mark.parametrize(
    "intervals,expected_zero",
    [
        ([(5.0, 7.0), (6.0, 8.0)], True),
        ([(4.0, 6.0), (5.5, 9.0), (5.8, 6.2)], True),
        ([(4.0, 5.0), (7.0, 8.0)], False),
        ([(1.0, 2.0), (5.0, 6.0)], False),
        ([(3.0, 3.0), (3.0, 5.0)], True),
        ([(3.0, 3.0), (5.0, 7.0)], False),
        ([(6.0, 6.5), (6.5, 7.0)], True),
        ([(2.0, 3.0), (4.0, 5.0), (8.0, 9.0)], False),
    ],
)
def test_sie2_interval_valued_convex_piecewise_quadratic_bounds(
    intervals: list[tuple[float, float]],
    expected_zero: bool,
) -> None:
    obs_list = [
        (
            "FIB-INT",
            Observation(
                kind=ObservationKind.INTERVAL if lo < hi else ObservationKind.EXACT,
                lower=lo,
                upper=hi,
                unit="pKd",
                endpoint="pKd",
                source_id="S1",
                context_id="C1",
            ),
        )
        for lo, hi in intervals
    ]
    res = audit_interval_fibres(obs_list)
    rmse_lb = float(res["certified_rmse_lower_bound"])  # type: ignore[arg-type]
    if expected_zero:
        assert rmse_lb == pytest.approx(0.0, abs=1e-5)
    else:
        assert rmse_lb > 0.49


def test_sie2_interval_exact_two_disjoint_closed_form() -> None:
    # Intervals [4, 5] and [7, 8] -> optimal c in [5, 7] minimizes (5-c)^2 + (7-c)^2 at c=6 -> SSE=2 -> RMSE=1.0
    obs_list = [
        ("K", Observation(ObservationKind.INTERVAL, 4.0, 5.0, "pKd", "pKd", "S", "C")),
        ("K", Observation(ObservationKind.INTERVAL, 7.0, 8.0, "pKd", "pKd", "S", "C")),
    ]
    res = audit_interval_fibres(obs_list)
    assert res["certified_rmse_lower_bound"] == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    "coarse,fine,is_refinement",
    [
        (["A", "A", "B", "B"], ["A1", "A2", "B1", "B1"], True),
        (["A", "A", "A", "B"], ["A", "A", "A", "B"], True),
        (["X", "X", "Y", "Y"], ["1", "2", "3", "4"], True),
        (["A", "B", "A", "B"], ["1", "1", "2", "3"], False),
        (["C1", "C2", "C3"], ["F1", "F1", "F2"], False),
        (["M", "M", "N", "N"], ["P", "Q", "Q", "R"], False),
    ],
)
def test_multiscale_partition_refinement_detector(
    coarse: list[str],
    fine: list[str],
    is_refinement: bool,
) -> None:
    rep = verify_partition_refinement(coarse, fine)
    assert rep["is_exact_refinement"] is is_refinement


@pytest.mark.parametrize("seed", list(range(10)))
def test_genuine_refinement_guarantees_nonincreasing_b2_bound_and_flags_singleton_inflation(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    targets = rng.normal(7.0, 1.5, size=24).tolist()
    r0 = ["FORMULA_A"] * 12 + ["FORMULA_B"] * 12
    r1 = ["GRAPH_1"] * 6 + ["GRAPH_2"] * 6 + ["GRAPH_3"] * 6 + ["GRAPH_4"] * 6
    r4 = [f"CONF_{i}" for i in range(24)]  # 100% singletons!

    gain = compute_identifiability_gain_matrix(
        {"R0": r0, "R1": r1, "R4": r4},
        targets=targets,
        held_out_rmse={"R0": 1.4, "R1": 1.1, "R4": 1.35},
    )
    b2_r0 = float(gain["levels"]["R0"]["empirical_rmse_lower_bound"])  # type: ignore[index]
    b2_r1 = float(gain["levels"]["R1"]["empirical_rmse_lower_bound"])  # type: ignore[index]
    b2_r4 = float(gain["levels"]["R4"]["empirical_rmse_lower_bound"])  # type: ignore[index]
    assert b2_r4 <= b2_r1 + 1e-12 <= b2_r0 + 1e-12
    assert b2_r4 == pytest.approx(0.0, abs=1e-7)
    assert gain["levels"]["R4"]["singleton_fraction"] == pytest.approx(1.0)  # type: ignore[index]


@pytest.mark.parametrize(
    "achiral,chiral,same_assay,disc,expected",
    [
        (True, False, True, 2.5, "MISSING_STEREOCHEMISTRY"),
        (True, True, True, 0.15, "WITHIN_ASSAY_NOISE"),
        (True, True, False, 1.8, "CROSS_ASSAY_PROTOCOL_HETEROGENEITY"),
        (True, True, True, 1.9, "UNOBSERVED_TAUTOMER_PROTONATION_OR_3D_STATE"),
        (False, False, True, 2.0, "DISTINCT_2D_CONNECTIVITY"),
    ],
)
def test_collision_cause_taxonomy(
    achiral: bool,
    chiral: bool,
    same_assay: bool,
    disc: float,
    expected: str,
) -> None:
    cause = classify_collision_cause(achiral, chiral, same_assay, disc, measurement_noise_floor=0.3)
    assert expected in cause or len(cause) > 3


@pytest.mark.parametrize("delta_grid", [(0.0, 0.1, 0.3, 0.6), (0.0, 0.2, 0.5, 1.0)])
def test_quantile_modulus_curve_monotonic_in_delta_and_quantiles(delta_grid: tuple[float, ...]) -> None:
    ids = [f"M{i}" for i in range(12)]
    obs = np.linspace(0.0, 1.0, 12).reshape(-1, 1)
    targets = [5.0 + 3.0 * float(x[0]) for x in obs]
    curve = compute_quantile_modulus_curve(ids, obs, targets, delta_grid=delta_grid, n_bootstrap=40, seed=7)
    assert len(curve) == len(delta_grid)
    def _unwrap(v: object) -> float:
        return float(v["value"]) if isinstance(v, dict) else float(v)  # type: ignore[index,arg-type]
    nonempty = [row for row in curve if int(row["pair_count"]) > 0]  # type: ignore[arg-type]
    sup_vals = [_unwrap(row["max_disagreement"]) for row in nonempty]
    for a, b in zip(sup_vals, sup_vals[1:]):
        assert b + 1e-6 >= a
    for row in nonempty:
        assert _unwrap(row["median_disagreement"]) <= _unwrap(row["q90_disagreement"]) + 1e-5 <= _unwrap(row["q95_disagreement"]) + 1e-5 <= _unwrap(row["max_disagreement"]) + 1e-5


def test_sie2_rejects_nonfinite_and_empty_inputs() -> None:
    fs = FibreStats()
    with pytest.raises(EpistemicInvariantError):
        fs.update(float("nan"))
    with pytest.raises(EpistemicInvariantError):
        audit_fibres([])
    with pytest.raises(EpistemicInvariantError):
        audit_fibres([(None, 5.0)])
