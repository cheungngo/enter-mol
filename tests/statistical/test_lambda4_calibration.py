from __future__ import annotations

import numpy as np
import pytest

from entermol.calibration.abstention import apply_selective_abstention
from entermol.calibration.group_conformal import (
    audit_group_conformal_coverage,
    evaluate_coverage_deficit_summary,
)
from entermol.calibration.selective_risk import compute_risk_coverage_curve
from entermol.calibration.shift_diagnostics import diagnose_support_overlap
from entermol.calibration.split_conformal import (
    audit_class_conditional_conformal_sets,
    audit_conformal_regression,
    finite_sample_conformal_quantile,
)
from entermol.calibration.weighted_conformal import weighted_conformal_predict
from entermol.core.lifted_v2 import EvidenceState


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.15, 0.20, 0.25, 0.30])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_split_conformal_regression_achieves_nominal_coverage_under_exchangeability(alpha: float, seed: int) -> None:
    rng = np.random.default_rng(1000 + 10 * seed + int(alpha * 100))
    cal_true = rng.normal(6.5, 1.2, size=300)
    cal_pred = cal_true + rng.normal(0.0, 0.35, size=300)
    ev_true = rng.normal(6.5, 1.2, size=400)
    ev_pred = ev_true + rng.normal(0.0, 0.35, size=400)

    rep = audit_conformal_regression(
        cal_true.tolist(),
        cal_pred.tolist(),
        ev_true.tolist(),
        ev_pred.tolist(),
        alpha=alpha,
        max_informative_width=3.0,
        tolerance=0.06,
    )
    assert float(rep["observed_coverage"]) >= (1.0 - alpha) - 0.06  # type: ignore[arg-type]
    assert float(rep["interval_width"]) > 0.0  # type: ignore[arg-type]


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20, 0.40, 0.60])
def test_mondrian_class_conditional_conformal_sets_track_empty_and_doubleton_sets(alpha: float) -> None:
    rng = np.random.default_rng(42)
    cal_y = [0] * 120 + [1] * 120
    cal_p = np.concatenate([rng.beta(2, 6, size=120), rng.beta(6, 2, size=120)]).tolist()
    ev_y = [0] * 100 + [1] * 100
    ev_p = np.concatenate([rng.beta(2, 6, size=100), rng.beta(6, 2, size=100)]).tolist()

    out = audit_class_conditional_conformal_sets(cal_y, cal_p, ev_y, ev_p, alpha=alpha)
    assert "empty_set_count" in out
    assert "uninformative_both_class_count" in out
    assert 0 <= int(out["empty_set_count"]) <= 200  # type: ignore[arg-type]
    assert 0 <= int(out["uninformative_both_class_count"]) <= 200  # type: ignore[arg-type]


def test_emol03vq_exact_coverage_deficit_gate() -> None:
    rep = evaluate_coverage_deficit_summary(0.9000, 0.7354, under_shift=True, tolerance=0.03)
    assert rep["coverage_deficit"] == pytest.approx(0.1646, abs=1e-6)
    assert rep["status"] == "FAILED_EMPIRICAL_COVERAGE"
    assert rep["blocking_gate_triggered"] is True
    assert rep["formal_guarantee"] == "NOT_ESTABLISHED_UNDER_SHIFT"


@pytest.mark.parametrize(
    "nominal,observed,under_shift,expect_blocked",
    [
        (0.90, 0.7354, True, True),
        (0.90, 0.8950, False, False),
        (0.90, 0.8500, True, True),
        (0.95, 0.9450, False, False),
        (0.95, 0.8000, True, True),
        (0.80, 0.7900, False, False),
        (0.80, 0.6100, True, True),
        (0.90, 0.9200, False, False),
        (0.90, 0.9100, True, False),
        (0.95, 0.8800, False, True),
    ],
)
def test_coverage_deficit_summary_thresholds(
    nominal: float,
    observed: float,
    under_shift: bool,
    expect_blocked: bool,
) -> None:
    rep = evaluate_coverage_deficit_summary(nominal, observed, under_shift=under_shift, tolerance=0.03)
    assert bool(rep["blocking_gate_triggered"]) is expect_blocked


@pytest.mark.parametrize("group_calibrated", [False, True])
@pytest.mark.parametrize("shift_scale", [1.0, 2.2, 3.5, 5.0])
def test_group_conditional_conformal_detects_shifted_scaffold_stratum_and_restores_when_group_calibrated(
    group_calibrated: bool,
    shift_scale: float,
) -> None:
    rng = np.random.default_rng(77)
    cal_res = np.concatenate([
        np.abs(rng.normal(0.0, 0.3, size=150)),
        np.abs(rng.normal(0.0, 0.3 * shift_scale, size=150)),
    ]).tolist()
    cal_grp = ["seen_scaffold"] * 150 + ["shifted_scaffold"] * 150

    ev_res = np.concatenate([
        np.abs(rng.normal(0.0, 0.3, size=150)),
        np.abs(rng.normal(0.0, 0.3 * shift_scale, size=150)),
    ]).tolist()
    ev_grp = ["seen_scaffold"] * 150 + ["shifted_scaffold"] * 150

    rep = audit_group_conformal_coverage(
        cal_res,
        cal_grp if group_calibrated else None,
        ev_res,
        ev_grp,
        alpha=0.10,
        group_calibrated=group_calibrated,
    )
    if not group_calibrated and shift_scale >= 3.5:
        assert rep["worst_group"] == "shifted_scaffold"
        assert float(rep["worst_group_coverage_deficit"]) > 0.03  # type: ignore[arg-type]
    if group_calibrated:
        assert float(rep["worst_group_coverage_deficit"]) < 0.08  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "weight_concentration,expect_degraded",
    [
        (1.0, False),
        (1.2, False),
        (50.0, True),
        (200.0, True),
        (1000.0, True),
    ],
)
def test_tibshirani_weighted_conformal_flags_collapsed_kish_effective_n(
    weight_concentration: float,
    expect_degraded: bool,
) -> None:
    cal_res = [0.1 + 0.02 * i for i in range(40)]
    cal_w = [weight_concentration if i == 39 else 1.0 for i in range(40)]
    out = weighted_conformal_predict(
        cal_residuals=cal_res,
        cal_importance_weights=cal_w,
        test_predictions=[6.0, 7.0, 8.0],
        test_importance_weights=[1.0, 2.0, weight_concentration],
        alpha=0.10,
        min_effective_n=15.0,
    )
    neff = float(out["effective_sample_size_kish"])  # type: ignore[arg-type]
    if expect_degraded:
        assert neff < 15.0
    else:
        assert neff >= 15.0


@pytest.mark.parametrize("shift_offset", [0.0, 0.5, 1.5, 3.0, 6.0])
def test_support_overlap_shift_diagnostics_increase_ood_fraction_with_shift(shift_offset: float) -> None:
    rng = np.random.default_rng(99)
    cal_x = rng.normal(0.0, 1.0, size=(120, 4))
    ev_x = rng.normal(shift_offset, 1.0, size=(80, 4))
    diag = diagnose_support_overlap(cal_x, ev_x, quantile_cutoff=0.95)
    ood_frac = float(diag["out_of_support_fraction"])  # type: ignore[arg-type]
    if shift_offset == 0.0:
        assert ood_frac < 0.20
    elif shift_offset >= 3.0:
        assert ood_frac > 0.70


@pytest.mark.parametrize("corr_strength", [0.9, 0.7, 0.5, 0.0])
def test_selective_risk_coverage_curve_and_aurc(corr_strength: float) -> None:
    rng = np.random.default_rng(314)
    unc = np.linspace(0.05, 1.0, 100)
    noise = rng.uniform(0.0, 0.2, size=100)
    losses = corr_strength * unc + (1.0 - corr_strength) * noise
    rc = compute_risk_coverage_curve(losses.tolist(), unc.tolist())
    assert float(rc["aurc"]) >= 0.0  # type: ignore[arg-type]
    pts = list(rc["curve"])  # type: ignore[arg-type]
    if corr_strength >= 0.7:
        assert float(pts[0]["selective_risk"]) <= float(pts[-1]["selective_risk"]) + 1e-9  # type: ignore[index]


@pytest.mark.parametrize("tau", [0.10, 0.25, 0.50, 0.75, 1.00])
def test_selective_abstention_emits_typed_lifted_v2_abstained_without_numeric_value(tau: float) -> None:
    preds = [6.1, 6.8, 7.4, 8.0, 5.5]
    uncs = [0.08, 0.20, 0.45, 0.70, 0.95]
    ood = [False, False, False, False, True]
    out = apply_selective_abstention(preds, uncs, max_uncertainty_tau=tau, out_of_support_flags=ood)
    assert len(out) == 5
    for item, p, u, is_ood in zip(out, preds, uncs, ood):
        if u > tau or is_ood:
            assert item.state == EvidenceState.ABSTAINED
            assert item.value is None
            assert item.reason is not None
        else:
            assert item.state == EvidenceState.ESTIMATED
            assert item.value == p


@pytest.mark.parametrize("n_cal", [10, 25, 50, 100, 250])
def test_finite_sample_conformal_quantile_order_statistic_bounds(n_cal: int) -> None:
    scores = np.arange(1, n_cal + 1, dtype=float)
    q = finite_sample_conformal_quantile(scores, alpha=0.10)
    assert float(scores[0]) <= q <= float(scores[-1])
