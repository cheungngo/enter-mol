from __future__ import annotations

import math
import pytest

from entermol.adapters import BioEmu2Adapter, BioEmuV1Adapter, UmaReferenceAdapter
from entermol.atomistic import (
    AtomisticComparabilityDecision,
    AtomisticConventions,
    AtomisticEvaluationReport,
    AtomisticSystemObservation,
    check_atomistic_comparability,
    compare_atomistic_reports,
    compute_force_rmse,
    compute_relative_energy_errors,
    summarize_atomistic_domains,
)
from entermol.core import EpistemicInvariantError, EvidenceClass
from entermol.ensembles import (
    EnsembleRecord,
    EnsembleSourceSpec,
    PopulationEstimateRecord,
    audit_ensemble_artifact,
    classify_ensemble_claim,
)


def test_independent_samples_have_no_time_order_and_sample_frequency_not_equilibrium() -> None:
    rec = EnsembleRecord(
        ensemble_id="ENS-TEST-01",
        source=EnsembleSourceSpec(model_id="MODEL-BIOEMU-2", artifact_id="ART-1"),
    )
    assert classify_ensemble_claim(rec, "TEMPORAL_DYNAMICS") == "BLOCKED_UNORDERED_SAMPLES"
    assert classify_ensemble_claim(rec, "EQUILIBRIUM_POPULATION") == "BLOCKED_UNCALIBRATED_POPULATION"
    assert classify_ensemble_claim(rec, "EXPERIMENTAL_CONFIRMATION") == "BLOCKED_NO_EXPERIMENTAL_EVIDENCE"
    assert classify_ensemble_claim(rec, "MODEL_GENERATED_STRUCTURAL_DIVERSITY") == "ELIGIBLE_FOR_EVIDENCE_REVIEW"

    # Raw sampler frequency cannot claim Boltzmann calibration (SEP-012)
    with pytest.raises(EpistemicInvariantError):
        PopulationEstimateRecord(
            estimate_id="POP-1",
            parent_record_id="ENS-TEST-01",
            state_labels=["DFG-in", "DFG-out"],
            fractions=[0.7, 0.3],
            estimation_method="RAW_SAMPLER_FREQUENCY",
            is_boltzmann_calibrated=True,
        )


def test_missing_calibration_remains_unknown_and_generated_not_experimental() -> None:
    rec = EnsembleRecord(
        ensemble_id="ENS-TEST-02",
        source=EnsembleSourceSpec(model_id="MODEL-BIOEMU-2", artifact_id="ART-2"),
    )
    audited = audit_ensemble_artifact(rec).value
    assert audited["survival_audit"]["survival_fraction"]["status"] == "MISSING"
    assert audited["survival_audit"]["survival_fraction"]["zero_imputed"] is False

    with pytest.raises(EpistemicInvariantError):
        EnsembleRecord(
            ensemble_id="ENS-ILLEGAL",
            source=EnsembleSourceSpec(model_id="MODEL-BIOEMU-2", artifact_id="ART-3"),
            evidence_class=EvidenceClass.MEASURED,
        )

    # BioEmu v1 rejects explicit ligand artifacts whereas BioEmu-2 accepts all-atom ligand complexes on CPU
    b1 = BioEmuV1Adapter()
    b2 = BioEmu2Adapter()
    assert b1.validate_artifact({"ensemble_id": "E1", "has_explicit_ligand": True}) is False
    assert b2.validate_artifact({"ensemble_id": "E2", "modalities": ["multi_chain_proteins", "bound_ligands"]}) is True


def test_energy_unit_conversion_and_relative_energy_shift_invariance() -> None:
    base = compute_relative_energy_errors(
        predicted_energies=[-100.0, -95.816, -91.632],
        reference_energies=[-50.0, -49.0, -48.0],
        pred_unit="kJ/mol",
        ref_unit="kcal/mol",
        target_unit="kJ/mol",
        anchor_index=0,
    )
    # 1 kcal/mol = 4.184 kJ/mol -> exact agreement!
    assert base["mae_delta_e"].unwrap() < 1e-6  # type: ignore[union-attr]

    shifted = compute_relative_energy_errors(
        predicted_energies=[900.0, 904.184, 908.368],
        reference_energies=[-550.0, -549.0, -548.0],
        pred_unit="kJ/mol",
        ref_unit="kcal/mol",
        target_unit="kJ/mol",
        anchor_index=0,
    )
    assert math.isclose(base["mae_delta_e"].unwrap(), shifted["mae_delta_e"].unwrap(), abs_tol=1e-9)  # type: ignore[union-attr]


def test_incompatible_reference_atom_order_and_missing_reference_not_zero() -> None:
    conv_a = AtomisticConventions(
        composition="C2H6O",
        atom_ordering=["C", "C", "O"],
        level_of_theory="wB97M-V/def2-TZVPD",
        energy_unit="kJ/mol",
    )
    conv_bad_order = conv_a.model_copy(update={"atom_ordering": ["O", "C", "C"]})
    assert (
        check_atomistic_comparability(conv_a, conv_bad_order).decision
        == AtomisticComparabilityDecision.INCOMPATIBLE_COMPOSITION
    )

    conv_bad_dft = conv_a.model_copy(update={"level_of_theory": "PBE-D3"})
    assert (
        check_atomistic_comparability(conv_a, conv_bad_dft).decision
        == AtomisticComparabilityDecision.INCOMPATIBLE_REFERENCE
    )

    uma_adapter = UmaReferenceAdapter(checkpoint_revision="uma-s-1.2.1")
    rep_a, dom_summary = uma_adapter.normalize_results(
        {
            "report_id": "R-A",
            "reference_dataset_id": "DS-1",
            "reference_dataset_version": "1.0",
            "conventions": conv_a.model_dump(),
            "systems": [
                {"system_id": "S0", "domain": "organic_reference_fixtures", "is_reference_anchor": True, "predicted_energy": -10.0, "reference_energy": -10.0},
                {"system_id": "S1", "domain": "organic_reference_fixtures", "predicted_energy": -8.0, "reference_energy": -8.5},
            ],
        },
        entity_id="DS-1",
        run_id="RUN-UMA",
    )
    # Unmeasured inorganic domain must stay MISSING, never 0.0
    inorg = dom_summary["domains"]["inorganic_reference_fixtures"]["mae"]  # type: ignore[index]
    assert inorg["status"] == "MISSING"
    assert inorg["zero_imputed"] is False

    rep_b_bad = AtomisticEvaluationReport(
        report_id="R-B",
        model_id="MODEL-MACE-OFF24",
        checkpoint_revision="2024-M",
        reference_dataset_id="DS-1",
        reference_dataset_version="1.0",
        conventions=conv_bad_dft,
        systems=[],
    )
    blocked = compare_atomistic_reports(rep_a, rep_b_bad).value  # type: ignore[arg-type]
    assert blocked["comparison_admitted"] is False

    # Force 3N vs per-atom vector norm differ by sqrt(3)
    f3n = compute_force_rmse([[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], reduction="PER_COMPONENT_3N")
    fvec = compute_force_rmse([[1.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]], reduction="PER_ATOM_VECTOR_NORM")
    assert math.isclose(fvec["rmse_force"].unwrap() / f3n["rmse_force"].unwrap(), math.sqrt(3.0), rel_tol=1e-5)  # type: ignore[union-attr]
