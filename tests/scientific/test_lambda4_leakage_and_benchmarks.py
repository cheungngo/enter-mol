from __future__ import annotations

import numpy as np
import pytest

from entermol.benchmarks.cliff_diagnostics import (
    evaluate_activity_cliff_diagnostics,
    evaluate_cliff_candidate_vs_baseline,
    verify_prospective_cliff_firewall,
)
from entermol.benchmarks.denominator_audit import (
    reconcile_strata_denominators,
    verify_benchmark_tensor_shape,
)
from entermol.benchmarks.exposure_graph import EXTENDED_LAMBDA4_VIEWS
from entermol.benchmarks.generalization_matrix import (
    ViewCellEstimate,
    compute_generalization_gap_matrix,
)
from entermol.benchmarks.novelty_profile import NoveltyProfile
from entermol.benchmarks.split_contracts import FrozenSplitContract
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.evidence.emol03_reconciliation import MOLECULEACE_8_TARGET_EMOL03_BASELINE


def test_emol03va_and_emol03vm_denominator_reconciliation_catches_omitted_records() -> None:
    # EMOL03vA: 215 + 1264 + 1336 = 2815 vs 3026 total -> 211 unaccounted (6.97%)
    va = reconcile_strata_denominators({"high_sim": 215, "mid_sim": 1264, "low_sim": 1336}, declared_total=3026)
    assert va["displayed_sum"] == 2815
    assert va["unaccounted_omitted_count"] == 211
    assert va["partition_complete_before_reconciliation"] is False

    # EMOL03vM: 578 vs 588 cell lines -> 10 unaccounted
    vm = reconcile_strata_denominators({"evaluated_cell_lines": 578}, declared_total=588)
    assert vm["unaccounted_omitted_count"] == 10
    assert vm["partition_complete_before_reconciliation"] is False

    ok = reconcile_strata_denominators({"high": 215, "mid": 1264, "low": 1336, "unclassified": 211}, declared_total=3026)
    assert ok["partition_complete_before_reconciliation"] is True
    assert ok["unaccounted_omitted_count"] == 0


@pytest.mark.parametrize(
    "axes,rows,expect_match",
    [
        ({"algorithms": 12, "datasets": 30}, 720, False),                  # EMOL03vH undocumented 2x factor
        ({"algorithms": 12, "datasets": 30, "split_regimes": 2}, 720, True),
        ({"models": 5, "targets": 8, "views": 3}, 120, True),
        ({"models": 5, "targets": 8, "views": 3}, 119, False),
        ({"models": 4, "seeds": 5}, 20, True),
        ({"models": 4, "seeds": 5}, 25, False),
    ],
)
def test_benchmark_tensor_shape_accounting(axes: dict[str, int], rows: int, expect_match: bool) -> None:
    rep = verify_benchmark_tensor_shape(axes, observed_row_count=rows)
    assert bool(rep["exact_match"]) is expect_match


@pytest.mark.parametrize("target_row", list(MOLECULEACE_8_TARGET_EMOL03_BASELINE))
def test_moleculeace_8_target_cliff_penalties_positive(target_row: dict[str, object]) -> None:
    cliff = float(target_row["cliff_rmse"])  # type: ignore[arg-type]
    non_cliff = float(target_row["non_cliff_rmse"])  # type: ignore[arg-type]
    pen = float(target_row["penalty"])  # type: ignore[arg-type]
    assert cliff > non_cliff
    assert abs((cliff - non_cliff) - pen) < 1e-3


def test_activity_cliff_diagnostics_and_prospective_firewall() -> None:
    y_true = [8.5, 5.1, 8.2, 5.0, 6.5, 6.7, 7.1, 7.0, 6.0, 6.2]
    y_pred = [7.1, 6.4, 7.0, 6.3, 6.4, 6.6, 7.0, 7.1, 6.1, 6.1]
    is_cliff = [True, True, True, True, False, False, False, False, False, False]
    uncs = [0.6, 0.7, 0.55, 0.65, 0.15, 0.12, 0.14, 0.11, 0.13, 0.10]
    rep = evaluate_activity_cliff_diagnostics(y_true, y_pred, is_cliff, uncertainties=uncs)
    assert float(rep["absolute_cliff_penalty"]) > 0.5  # type: ignore[arg-type]

    assert verify_prospective_cliff_firewall(["morgan_fp", "tanimoto_train_nn", "3d_conformer_energy"]) is True
    with pytest.raises(EpistemicInvariantError):
        verify_prospective_cliff_firewall(["morgan_fp", "activity_cliff_label"])


@pytest.mark.parametrize(
    "cliff_gain_scale,non_cliff_deg,expect_pass",
    [
        (0.70, 1.00, True),   # >20% cliff penalty reduction, 0% non-cliff degradation -> PASS
        (0.75, 1.01, True),   # 25% cliff penalty reduction, 1% non-cliff degradation -> PASS
        (0.95, 1.00, False),  # Only 5% cliff penalty reduction (<20% objective) -> FAIL
        (0.70, 1.05, False),  # 5% non-cliff degradation (>2% budget) -> FAIL
    ],
)
def test_cliff_candidate_vs_baseline_lambda4_acceptance_criteria(
    cliff_gain_scale: float,
    non_cliff_deg: float,
    expect_pass: bool,
) -> None:
    base = [
        {"cliff_rmse": float(r["cliff_rmse"]), "non_cliff_rmse": float(r["non_cliff_rmse"])}  # type: ignore[arg-type]
        for r in MOLECULEACE_8_TARGET_EMOL03_BASELINE
    ]
    cand = []
    for r in base:
        nc_new = r["non_cliff_rmse"] * non_cliff_deg
        pen_old = r["cliff_rmse"] - r["non_cliff_rmse"]
        cand.append({"cliff_rmse": nc_new + pen_old * cliff_gain_scale, "non_cliff_rmse": nc_new})
    ev = evaluate_cliff_candidate_vs_baseline(base, cand, max_non_cliff_degradation_rel=0.02)
    meets = (
        float(ev["relative_penalty_reduction"]) >= 0.20  # type: ignore[arg-type]
        and int(ev["degraded_non_cliff_target_count"]) == 0  # type: ignore[arg-type]
    )
    assert meets is expect_pass


@pytest.mark.parametrize(
    "identity,scaffold,sequence,temporal",
    [
        ("SEEN", "SEEN", "SEEN", "PRE_CUTOFF"),
        ("NOVEL", "SEEN", "SEEN", "POST_CUTOFF"),
        ("NOVEL", "NOVEL", "SEEN", "POST_CUTOFF"),
        ("NOVEL", "NOVEL", "NOVEL", "POST_CUTOFF"),
        ("UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN"),
        ("NEAR_DUPLICATE", "SEEN", "NEAR_DUPLICATE", "PRE_CUTOFF"),
    ],
)
def test_eight_axis_novelty_profile_never_conflates_similarity_with_memorization(
    identity: str,
    scaffold: str,
    sequence: str,
    temporal: str,
) -> None:
    prof = NoveltyProfile(
        identity=identity,  # type: ignore[arg-type]
        scaffold=scaffold,  # type: ignore[arg-type]
        sequence=sequence,  # type: ignore[arg-type]
        temporal=temporal,  # type: ignore[arg-type]
    )
    d = prof.to_dict() if hasattr(prof, "to_dict") else prof.__dict__
    assert d.get("demonstrates_parameter_memorization", False) is False


@pytest.mark.parametrize("view_id", sorted(EXTENDED_LAMBDA4_VIEWS.keys()))
def test_extended_lambda4_views_registered(view_id: str) -> None:
    assert view_id.startswith("VIEW-0")
    assert len(EXTENDED_LAMBDA4_VIEWS[view_id]) > 10


@pytest.mark.parametrize(
    "tr,ca,te,valid",
    [
        (["M1", "M2"], ["M3"], ["M4", "M5"], True),
        (["A", "B", "C"], ["D", "E"], ["F", "G"], True),
        (["M1", "M2"], ["M2"], ["M4"], False),
        (["M1"], ["M2"], ["M1"], False),
        (["M1"], ["M2"], ["M2"], False),
        ([], ["M2"], ["M3"], False),
    ],
)
def test_frozen_split_contract_disjointness_and_sha256_seal(
    tr: list[str],
    ca: list[str],
    te: list[str],
    valid: bool,
) -> None:
    if valid:
        sc = FrozenSplitContract.seal("SP-1", "1.0", "VIEW-009", tr, ca, te, study_mode="CONFIRMATORY")
        assert len(sc.assignment_sha256) == 64
        assert sc.verify_confirmatory_eligibility() is True
    else:
        with pytest.raises(EpistemicInvariantError):
            FrozenSplitContract.seal("SP-BAD", "1.0", "VIEW-009", tr, ca, te)


def test_frozen_split_contract_blocks_repeated_confirmatory_holdout_peeking() -> None:
    sc = FrozenSplitContract(
        split_id="SP-PEEK",
        version="1.0",
        primary_evaluation_view="VIEW-013",
        study_mode="CONFIRMATORY",
        train_ids=("A",),
        calibration_ids=("B",),
        test_ids=("C",),
        assignment_sha256="a" * 64,
        holdout_inspections=2,
    )
    with pytest.raises(EpistemicInvariantError):
        sc.verify_confirmatory_eligibility()


@pytest.mark.parametrize("cold_gap", [0.05, 0.15, 0.30, 0.55])
def test_generalization_gap_matrix_across_cold_views(cold_gap: float) -> None:
    mat = compute_generalization_gap_matrix(
        {
            "MODEL-A": {
                "Random": ViewCellEstimate(0.55, 500, (0.52, 0.58), "P1"),
                "ScaffoldCold": ViewCellEstimate(0.55 + cold_gap, 300, (0.55, 0.95), "P2"),
                "CombinedCold": ViewCellEstimate(0.55 + 1.5 * cold_gap, 180, (0.60, 1.25), "P3"),
            }
        },
        reference_view="Random",
    )
    assert mat["reference_view"] == "Random"
    mcells = mat["matrix"]["MODEL-A"]  # type: ignore[index]
    assert float(mcells["ScaffoldCold"]["gap_vs_reference"]) == pytest.approx(cold_gap, abs=1e-5)
    assert float(mcells["CombinedCold"]["gap_vs_reference"]) == pytest.approx(1.5 * cold_gap, abs=1e-5)
