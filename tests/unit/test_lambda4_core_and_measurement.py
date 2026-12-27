from __future__ import annotations

import math
import pytest

from entermol.core.applicability import ApplicabilityProfile, ApplicabilityStatus
from entermol.core.execution_level import (
    ExecutionLevel,
    ReproducibilityLevel,
    verify_honest_execution_claim,
)
from entermol.core.lifted_v2 import (
    EvidenceState,
    LiftedV2,
    combine_lifted_v2,
    resolve_contradicted_lifted,
)
from entermol.core.measurement import (
    Observation,
    ObservationKind,
    convert_observation_units,
    transform_observation,
)
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.core.scientific_estimate import (
    IdentifiabilityDiagnostics,
    ScientificEstimate,
    UncertaintyBundle,
)


@pytest.mark.parametrize(
    "state",
    [
        EvidenceState.MISSING,
        EvidenceState.NOT_APPLICABLE,
        EvidenceState.INCOMPATIBLE,
        EvidenceState.RESTRICTED,
        EvidenceState.ABSTAINED,
    ],
)
def test_lifted_v2_unavailable_states_forbid_values_and_require_reasons(state: EvidenceState) -> None:
    with pytest.raises(EpistemicInvariantError):
        LiftedV2(state=state, value=1.23, provenance_id="P-1", reason="bad")
    with pytest.raises(EpistemicInvariantError):
        LiftedV2(state=state, value=None, provenance_id="P-1", reason="")
    ok = LiftedV2(state=state, value=None, provenance_id="P-1", reason="explicit_reason")
    with pytest.raises(TypeError):
        _ = bool(ok)
    with pytest.raises(EpistemicInvariantError):
        ok.require_observed()


@pytest.mark.parametrize(
    "val",
    [-12.4, -0.001, 0.0, 1e-9, 5.42, 8.91, 14.2, 100.5],
)
def test_lifted_v2_observed_roundtrip_and_forbidden_bool(val: float) -> None:
    item = LiftedV2(state=EvidenceState.OBSERVED, value=val, provenance_id="PROV-OBS")
    assert item.require_observed() == val
    with pytest.raises(TypeError):
        _ = bool(item)


@pytest.mark.parametrize(
    "left_state,right_state,expected_state",
    [
        (EvidenceState.OBSERVED, EvidenceState.OBSERVED, EvidenceState.DERIVED),
        (EvidenceState.ESTIMATED, EvidenceState.OBSERVED, EvidenceState.DERIVED),
        (EvidenceState.OBSERVED, EvidenceState.ESTIMATED, EvidenceState.DERIVED),
        (EvidenceState.DERIVED, EvidenceState.OBSERVED, EvidenceState.DERIVED),
        (EvidenceState.MISSING, EvidenceState.OBSERVED, EvidenceState.MISSING),
        (EvidenceState.OBSERVED, EvidenceState.MISSING, EvidenceState.MISSING),
        (EvidenceState.ABSTAINED, EvidenceState.OBSERVED, EvidenceState.ABSTAINED),
        (EvidenceState.RESTRICTED, EvidenceState.OBSERVED, EvidenceState.RESTRICTED),
        (EvidenceState.NOT_APPLICABLE, EvidenceState.OBSERVED, EvidenceState.NOT_APPLICABLE),
    ],
)
def test_combine_lifted_v2_propagation_algebra(
    left_state: EvidenceState,
    right_state: EvidenceState,
    expected_state: EvidenceState,
) -> None:
    unavail = {
        EvidenceState.MISSING,
        EvidenceState.NOT_APPLICABLE,
        EvidenceState.RESTRICTED,
        EvidenceState.ABSTAINED,
    }
    left = LiftedV2(
        state=left_state,
        value=None if left_state in unavail else 3.0,
        provenance_id="L",
        reason="r" if left_state in unavail else None,
    )
    right = LiftedV2(
        state=right_state,
        value=None if right_state in unavail else 4.0,
        provenance_id="R",
        reason="r" if right_state in unavail else None,
    )
    out = combine_lifted_v2(left, right, lambda a, b: a + b)
    assert out.state == expected_state
    if expected_state == EvidenceState.DERIVED:
        assert out.value == 7.0
    else:
        assert out.value is None


def test_lifted_v2_contradicted_and_incompatible_refuse_silent_combination() -> None:
    inc = LiftedV2(state=EvidenceState.INCOMPATIBLE, value=None, provenance_id="P1", reason="DFT mismatch")
    obs = LiftedV2(state=EvidenceState.OBSERVED, value=2.0, provenance_id="P2")
    out_inc = combine_lifted_v2(inc, obs, lambda a, b: a + b)
    assert out_inc.state == EvidenceState.INCOMPATIBLE
    assert out_inc.value is None

    con = LiftedV2(state=EvidenceState.CONTRADICTED, value=None, provenance_id="P3", reason="Assay conflict")
    out_con = combine_lifted_v2(con, obs, lambda a, b: a + b)
    assert out_con.state == EvidenceState.CONTRADICTED
    assert out_con.value is None
    with pytest.raises(EpistemicInvariantError):
        resolve_contradicted_lifted(con, 5.5, "")
    resolved = resolve_contradicted_lifted(con, 5.5, "RES-WITNESS-01")
    assert resolved.state == EvidenceState.DERIVED
    assert resolved.value == 5.5


@pytest.mark.parametrize(
    "kd_nm,inclusive,expected_pkd",
    [
        (1.0, False, 9.0),
        (10.0, True, 8.0),
        (100.0, False, 7.0),
        (250.0, True, 9.0 - math.log10(250.0)),
        (1000.0, False, 6.0),
        (5000.0, True, 9.0 - math.log10(5000.0)),
        (10000.0, False, 5.0),
        (25000.0, True, 9.0 - math.log10(25000.0)),
        (50000.0, False, 9.0 - math.log10(50000.0)),
        (100000.0, True, 4.0),
    ],
)
def test_right_censored_kd_reverses_to_left_censored_pkd(kd_nm: float, inclusive: bool, expected_pkd: float) -> None:
    obs = Observation(
        kind=ObservationKind.RIGHT_CENSORED,
        lower=kd_nm,
        upper=None,
        unit="nM",
        endpoint="Kd",
        source_id="SRC-CHEMBL",
        context_id="CTX-1",
        lower_inclusive=inclusive,
    )
    pkd = transform_observation(
        obs,
        fn=lambda x: 9.0 - math.log10(x),
        monotonicity="decreasing",
        target_unit="pKd",
        target_endpoint="pKd",
    )
    assert pkd.kind == ObservationKind.LEFT_CENSORED
    assert pkd.lower is None
    assert pkd.upper == pytest.approx(expected_pkd, rel=1e-9)
    assert pkd.upper_inclusive is inclusive


@pytest.mark.parametrize(
    "kd_nm,inclusive,expected_pkd",
    [
        (0.1, False, 10.0),
        (0.5, True, 9.0 - math.log10(0.5)),
        (2.0, False, 9.0 - math.log10(2.0)),
        (10.0, True, 8.0),
        (50.0, False, 9.0 - math.log10(50.0)),
    ],
)
def test_left_censored_kd_reverses_to_right_censored_pkd(kd_nm: float, inclusive: bool, expected_pkd: float) -> None:
    obs = Observation(
        kind=ObservationKind.LEFT_CENSORED,
        lower=None,
        upper=kd_nm,
        unit="nM",
        endpoint="Kd",
        source_id="SRC-CHEMBL",
        context_id="CTX-1",
        upper_inclusive=inclusive,
    )
    pkd = transform_observation(
        obs,
        fn=lambda x: 9.0 - math.log10(x),
        monotonicity="decreasing",
        target_unit="pKd",
        target_endpoint="pKd",
    )
    assert pkd.kind == ObservationKind.RIGHT_CENSORED
    assert pkd.upper is None
    assert pkd.lower == pytest.approx(expected_pkd, rel=1e-9)
    assert pkd.lower_inclusive is inclusive


@pytest.mark.parametrize(
    "lo_nm,hi_nm",
    [(1.0, 10.0), (5.0, 50.0), (10.0, 1000.0), (100.0, 10000.0)],
)
def test_interval_observation_decreasing_transform_swaps_bounds_and_inclusivity(lo_nm: float, hi_nm: float) -> None:
    obs = Observation(
        kind=ObservationKind.INTERVAL,
        lower=lo_nm,
        upper=hi_nm,
        unit="nM",
        endpoint="Kd",
        source_id="S1",
        context_id="C1",
        lower_inclusive=True,
        upper_inclusive=False,
    )
    pkd = transform_observation(
        obs,
        fn=lambda x: 9.0 - math.log10(x),
        monotonicity="decreasing",
        target_unit="pKd",
        target_endpoint="pKd",
    )
    assert pkd.kind == ObservationKind.INTERVAL
    assert pkd.lower == pytest.approx(9.0 - math.log10(hi_nm))
    assert pkd.upper == pytest.approx(9.0 - math.log10(lo_nm))
    assert pkd.lower_inclusive is False
    assert pkd.upper_inclusive is True


@pytest.mark.parametrize(
    "val,from_u,to_u,expected",
    [
        (1.0, "uM", "nM", 1000.0),
        (500.0, "nM", "uM", 0.5),
        (1.0, "mM", "uM", 1000.0),
        (1000.0, "pM", "nM", 1.0),
        (1.0, "kcal/mol", "kJ/mol", 4.184),
        (4.184, "kJ/mol", "kcal/mol", 1.0),
        (10.0, "kcal/mol", "kJ/mol", 41.84),
        (0.25, "Angstrom", "nm", 0.025),
    ],
)
def test_convert_observation_units_exact_and_interval(val: float, from_u: str, to_u: str, expected: float) -> None:
    obs = Observation(
        kind=ObservationKind.EXACT,
        lower=val,
        upper=val,
        unit=from_u,
        endpoint="ep",
        source_id="S",
        context_id="C",
    )
    conv = convert_observation_units(obs, to_u)
    assert conv.unit == to_u
    assert conv.lower == pytest.approx(expected, rel=1e-5)
    assert conv.upper == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize(
    "claimed,parsed,recomp,execd,bench,wetlab,should_pass",
    [
        (ExecutionLevel.H0_METADATA_VERIFIED, False, False, False, False, False, True),
        (ExecutionLevel.H1_ARTIFACT_PARSED, True, False, False, False, False, True),
        (ExecutionLevel.H1_ARTIFACT_PARSED, False, False, False, False, False, False),
        (ExecutionLevel.H2_OUTPUTS_RECOMPUTED, True, True, False, False, False, True),
        (ExecutionLevel.H2_OUTPUTS_RECOMPUTED, True, False, False, False, False, False),
        (ExecutionLevel.H3_ALGORITHM_EXECUTED, True, True, True, False, False, True),
        (ExecutionLevel.H3_ALGORITHM_EXECUTED, True, True, False, False, False, False),
        (ExecutionLevel.H4_INDEPENDENT_BENCHMARK_VALIDATED, True, True, True, True, False, True),
        (ExecutionLevel.H4_INDEPENDENT_BENCHMARK_VALIDATED, True, True, True, False, False, False),
        (ExecutionLevel.H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED, True, True, True, True, True, True),
        (ExecutionLevel.H5_INDEPENDENT_EXPERIMENTALLY_VALIDATED, True, True, True, True, False, False),
    ],
)
def test_execution_level_honesty_gate(
    claimed: ExecutionLevel,
    parsed: bool,
    recomp: bool,
    execd: bool,
    bench: bool,
    wetlab: bool,
    should_pass: bool,
) -> None:
    if should_pass:
        assert verify_honest_execution_claim(claimed, parsed, recomp, execd, bench, wetlab) == claimed
    else:
        with pytest.raises(EpistemicInvariantError):
            verify_honest_execution_claim(claimed, parsed, recomp, execd, bench, wetlab)


@pytest.mark.parametrize("status", list(ApplicabilityStatus))
def test_scientific_estimate_seven_tuple_and_bar_lock(status: ApplicabilityStatus) -> None:
    est = ScientificEstimate(
        estimate_id=f"EST-{status.value}",
        endpoint="pKd",
        unit="log10_M_neg",
        host_id="HOST-0005",
        estimate=LiftedV2(state=EvidenceState.ESTIMATED, value=7.2, provenance_id="PROV-1"),
        uncertainty=UncertaintyBundle(method="split_conformal", nominal_coverage=0.90, empirical_coverage=0.89),
        applicability=ApplicabilityProfile(status=status, shift_regime="scaffold_cold"),
        identifiability=IdentifiabilityDiagnostics(
            representation_level="REP-R2",
            exact_collision_detected=False,
            empirical_rmse_lower_bound=0.0,
            population_guarantee=False,
        ),
        provenance_dependencies={"paper_id": "PAPER-0002"},
        execution_level=ExecutionLevel.H2_OUTPUTS_RECOMPUTED,
        reproducibility_level=ReproducibilityLevel.R4_STATISTICAL_RESULT_REPRODUCED,
    )
    assert est.bar_increment == 0
    with pytest.raises(EpistemicInvariantError):
        ScientificEstimate(
            estimate_id="EST-BAD",
            endpoint="pKd",
            unit="pKd",
            host_id="HOST-0005",
            estimate=LiftedV2(state=EvidenceState.ESTIMATED, value=7.2, provenance_id="PROV-1"),
            uncertainty=UncertaintyBundle(method="split_conformal"),
            applicability=ApplicabilityProfile(status=status),
            identifiability=IdentifiabilityDiagnostics(representation_level="R1", exact_collision_detected=False),
            provenance_dependencies={},
            bar_increment=1,
        )
