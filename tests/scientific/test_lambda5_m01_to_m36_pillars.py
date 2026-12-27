"""Comprehensive verification across all 36 logical scientific modules (`M01`..`M36`),
all 11 drug modalities, all 10 toxicology endpoint families, all 11 enter-genomics bridges,
and all 22 public data source adapter contracts in EnterMol v0.8.0 (`ENTER-MOL-Λ5`).
"""
from __future__ import annotations

import numpy as np
import pytest

from entermol.adapters.databases import PUBLIC_DATA_SOURCE_CATALOG
from entermol.assays import (
    DISTINCT_ASSAY_ENDPOINTS,
    AssayHostSpec,
    align_assay_hosts,
    compute_assay_connectivity_certificate,
)
from entermol.binding import FreeEnergyEdge, audit_thermodynamic_cycle, hodge_decompose_free_energy_network
from entermol.chemistry.standardization import (
    MolecularIdentityRecord,
    compare_charge_state,
    compare_stereochemistry,
    detect_multicomponent_record,
    detect_salt_form,
    find_cross_database_duplicates,
    standardize_molecule,
)
from entermol.chemspace import (
    compare_library_coverage,
    estimate_intrinsic_dimension,
    estimate_local_density,
    measure_scaffold_diversity,
    multirepresentation_coverage_vector,
)
from entermol.clinical import audit_clinical_trial_portfolio
from entermol.combinations import evaluate_combination_point
from entermol.conformers import summarize_conformational_states
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.ensembles.state_quotient import audit_molecular_state_quotient
from entermol.exposure.adme import compare_species_specific_clearance, estimate_free_fraction_uncertainty
from entermol.exposure.pd import detect_hysteresis
from entermol.exposure.physchem import classify_solubility_measurement, compare_logp_logd
from entermol.exposure.pk import noncompartmental_analysis
from entermol.exposure.pkpd import audit_exposure_equivalence_recovery, bateman_oral_summaries
from entermol.formulation import compare_formulation_solubility_records
from entermol.medchem import (
    audit_efficiency_metric_bias,
    calculate_ligand_efficiency,
    calculate_lipophilic_efficiency,
    decompose_activity_cliff_pair,
    evaluate_double_transformation_nonadditivity,
)
from entermol.modalities import MODALITY_REQUIRED_AXES, compare_across_modalities, validate_modality_profile
from entermol.namespaces import LOGICAL_MODULE_LANDSCAPE, resolve_logical_namespace
from entermol.natural_products import audit_natural_product_record
from entermol.network import MechanismEdge, compose_mechanism_edges, compute_network_proximity
from entermol.patents import audit_public_patent_compound_overlap
from entermol.pharmacology import calculate_curve_auc, fit_hill_response_fibre, hill_4pl_curve
from entermol.pockets import compare_pocket_geometries
from entermol.repurposing import evaluate_repurposing_hypothesis
from entermol.safety.ddi import audit_cyp_interaction_evidence
from entermol.safety.pgx import evaluate_pgx_evidence
from entermol.safety.pharmacovigilance import compute_disproportionality_signals
from entermol.safety.toxicology import (
    CANONICAL_TOXICITY_FAMILIES,
    SETT_EVIDENCE_STRATA,
    evaluate_safety_triangulation_tensor,
)
from entermol.study import ScientificStudyDesign
from entermol.synthesis import audit_reaction_route_evidence
from entermol.targets import ENTER_GENOMICS_11_PACKAGES, evaluate_genetic_pharmacological_bridge
from entermol.therapeutics.selectivity import (
    Observation,
    ObservationKind,
    compute_interval_selectivity,
    evaluate_target_panel_selectivity,
)
from entermol.translation import audit_preclinical_to_clinical_translation


@pytest.mark.parametrize("spec", list(LOGICAL_MODULE_LANDSCAPE), ids=[m.module_id for m in LOGICAL_MODULE_LANDSCAPE])
def test_all_36_logical_modules_resolve_by_id_and_name(spec) -> None:
    mod_by_id = resolve_logical_namespace(spec.module_id)
    mod_by_name = resolve_logical_namespace(spec.logical_name)
    assert mod_by_id is mod_by_name


def test_unknown_logical_namespace_raises() -> None:
    with pytest.raises(EpistemicInvariantError):
        resolve_logical_namespace("M99_NONEXISTENT")


def test_m01_standardization_and_cross_db_duplicates() -> None:
    assert detect_salt_form("CCc1ccccc1.Cl") is True
    mc = detect_multicomponent_record("CCO.O")
    assert mc["is_multicomponent"] is True
    std = standardize_molecule("C[C@H](O)c1ccccc1.[Na+]")
    assert std["multicomponent"]["has_salt_counterion"] is True or std["parent_smiles"] == "C[C@H](O)c1ccccc1"
    assert compare_stereochemistry("C[C@H](O)c1ccccc1", "C[C@@H](O)c1ccccc1") != "IDENTICAL_STEREO"
    assert compare_charge_state("CC(=O)[O-]", "CC(=O)O") != "IDENTICAL_CHARGE"
    dups = find_cross_database_duplicates(
        [
            MolecularIdentityRecord("CHEMBL-1", "CCO.Cl", 6.1, source_db="ChEMBL"),
            MolecularIdentityRecord("BDB-9", "CCO", 6.2, source_db="BindingDB"),
        ],
        policy="parent",
    )
    assert len(dups) == 1


def test_m02_chemspace_asymmetric_coverage_and_twonn_dimension() -> None:
    rng = np.random.default_rng(42)
    lib_a = rng.normal(0.0, 0.05, size=(12, 4))
    lib_b = np.vstack([rng.normal(0.0, 0.05, size=(6, 4)), rng.normal(5.0, 0.05, size=(12, 4))])
    cov = compare_library_coverage(lib_a, lib_b, epsilons=(0.5,), metric="euclidean")
    assert cov["asymmetry_demonstrated"] is True
    row = cov["coverage_curve"][0]
    assert float(row["coverage_a_to_b"]) != float(row["coverage_b_to_a"])

    mvec = multirepresentation_coverage_vector({"ecfp": lib_a, "physchem": lib_a}, {"ecfp": lib_b, "physchem": lib_b}, epsilon=0.5)
    assert "ecfp" in mvec and "physchem" in mvec
    assert estimate_intrinsic_dimension(rng.normal(0.0, 1.0, size=(24, 3))) > 0.5
    assert len(estimate_local_density(lib_a, k=3)) == 12
    div = measure_scaffold_diversity(["Bemis1", "Bemis1", "Bemis2", "Bemis3"])
    assert float(div["shannon_entropy_nats"]) > 0.5


def test_m03_m05_medchem_mdc_acde_and_efficiency_bias() -> None:
    mdc = evaluate_double_transformation_nonadditivity(5.0, 5.8, 6.1, 8.3, replicate_sd=0.15)
    assert abs(float(mdc["second_order_difference_d_ab"]) - 1.4) < 1e-6
    assert float(mdc["z_nonadd"]) > 2.0

    cliff = decompose_activity_cliff_pair(
        "C[C@H](O)c1ccccc1",
        "C[C@@H](O)c1ccccc1",
        "ACHIRAL_KEY",
        "ACHIRAL_KEY",
        8.6,
        5.1,
        "ASSAY-1",
        "ASSAY-1",
        "SRC-1",
        "SRC-1",
        similarity_2d=1.0,
    )
    assert "REPRESENTATION" in str(cliff).upper()

    assert calculate_ligand_efficiency(8.0, 25) > 0.3
    assert abs(calculate_lipophilic_efficiency(8.0, 2.5) - 5.5) < 1e-9
    bias = audit_efficiency_metric_bias([6.0, 6.5, 7.0, 7.4], [14, 22, 32, 44], [1.5, 2.2, 3.1, 4.0])
    assert isinstance(bias, dict)


def test_m06_posc_partial_observation_selectivity() -> None:
    p_exact = Observation(ObservationKind.EXACT, 8.5, 8.5, "pKi", "pKi", "S1", "H1")
    off_cens = Observation(ObservationKind.LEFT_CENSORED, None, 5.0, "pKi", "pKi", "S1", "H1")
    sel = compute_interval_selectivity(p_exact, off_cens)
    assert float(sel["lower_delta_log"]) >= 3.5 - 1e-9
    assert sel["certified_selective_100x"] is True

    panel = evaluate_target_panel_selectivity(
        ["KIN-PRIMARY", "KIN-OFF1", "KIN-UNMEASURED"],
        {"KIN-PRIMARY": p_exact, "KIN-OFF1": off_cens},
        primary_target="KIN-PRIMARY",
    )
    assert panel["target_panel"]["missing_targets"] == 1
    assert "SEP-069" in panel["applicable_rules"]


def test_m07_m08_assay_connectivity_and_pharmacology_prf() -> None:
    assert len(DISTINCT_ASSAY_ENDPOINTS) == 12
    h1 = AssayHostSpec("A1", "pKi", "biochemical_binding", "Homo sapiens", "recombinant", "pKi")
    h2 = AssayHostSpec("A2", "pIC50", "cellular_functional", "Mus musculus", "whole_cell", "pIC50")
    al = align_assay_hosts(h1, h2)
    assert al["directly_poolable"] is False

    disconn = compute_assay_connectivity_certificate([("C1", "A1", 7.0), ("C2", "A1", 6.0), ("C3", "A2", 8.0)])
    assert disconn["globally_connected"] is False
    conn = compute_assay_connectivity_certificate([("C1", "A1", 7.0), ("C2", "A1", 6.0), ("C2", "A2", 6.5), ("C3", "A2", 8.0)])
    assert conn["globally_connected"] is True

    concs = [1e-9, 1e-8, 1e-7, 1e-6, 1e-5]
    resps = hill_4pl_curve(np.asarray(concs), 5.0, 90.0, -7.0, 1.0).tolist()
    prf_full = fit_hill_response_fibre(concs, resps)
    assert calculate_curve_auc(concs, resps) > 0.0
    sub_concs = [1e-10, 3e-10, 1e-9, 3e-9]
    sub_resps = hill_4pl_curve(np.asarray(sub_concs), 5.0, 90.0, -6.0, 1.0).tolist()
    prf_trunc = fit_hill_response_fibre(sub_concs, sub_resps)
    assert float(prf_trunc["fibre_diameters"]["maximum_response"]) >= float(prf_full["fibre_diameters"]["maximum_response"])


def test_m09_m13_hodge_cycles_conformers_pockets_and_msq() -> None:
    edges = [
        FreeEnergyEdge("E1", "A", "B", -1.0, 0.2),
        FreeEnergyEdge("E2", "B", "C", -1.5, 0.2),
        FreeEnergyEdge("E3", "C", "A", 3.1, 0.2),
    ]
    cyc = audit_thermodynamic_cycle(edges)
    assert abs(float(cyc["cycle_residual_kcal_mol"]) - 0.6) < 1e-6
    hodge = hodge_decompose_free_energy_network(edges)
    assert float(hodge["weighted_orthogonality_error"]) < 1e-10

    conf = summarize_conformational_states([0.0, 0.4, 2.5], [0.0, 1.1, 3.4])
    assert conf["n_conformers"] == 3
    p1 = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    pkt = compare_pocket_geometries(p1, p1 + 2.5)
    assert float(pkt["distance_matrix_rmse_angstrom"]) < 1e-6

    msq = audit_molecular_state_quotient([2.0, 10.0], weights=[0.5, 0.5], physical_bounds=(0.0, 12.0))
    assert abs(float(msq["bhatia_davis_variance_ambiguity_diameter"]) - 36.0) < 1e-6
    assert msq["single_summary_recovers_ensemble_distribution"] is False
    assert "SEP-072" in msq["applicable_rules"]


def test_m14_m18_exposure_physchem_adme_pk_pd_and_flipflop_eer() -> None:
    ld = compare_logp_logd(logp_neutral=3.5, pka=4.4, ph=7.4, ion_class="acid")
    assert float(ld["estimated_logd"]) < 1.0
    assert ld["directly_interchangeable_with_logp"] is False
    sol = classify_solubility_measurement("kinetic_turbidimetric", equilibration_hours=0.5, dmso_stock_pct=2.0)
    assert sol["poolable_with_thermodynamic_crystal_solubility"] is False

    fu_hi = estimate_free_fraction_uncertainty(0.004, assay_sd=0.003)
    fu_lo = estimate_free_fraction_uncertainty(0.25, assay_sd=0.003)
    assert float(fu_hi["relative_cv"]) > float(fu_lo["relative_cv"])
    sp = compare_species_specific_clearance("rat", 45.0, "human", 8.0)
    assert sp["establishes_human_clinical_clearance"] is False

    nca = noncompartmental_analysis([0.0, 1.0, 2.0, 4.0, 8.0, 12.0], [0.0, 12.0, 9.0, 5.0, 1.8, 0.65])
    assert float(nca["auc_0_last"]) > 20.0
    hyst = detect_hysteresis([0.0, 5.0, 10.0, 6.0, 2.0], [0.0, 15.0, 55.0, 70.0, 45.0])
    assert hyst["classification"] != "NO_HYSTERESIS"

    s_true = bateman_oral_summaries(100.0, ka=1.2, ke=0.25, v_over_f=20.0)
    eer = audit_exposure_equivalence_recovery(
        100.0,
        observed_auc=s_true["auc"],
        observed_cmax=s_true["cmax"],
        observed_tmax=s_true["tmax"],
        observed_t_half=s_true["t_half"],
    )
    assert eer["flip_flop_kinetics_ambiguity"] is True


@pytest.mark.parametrize("tox_family", list(CANONICAL_TOXICITY_FAMILIES))
def test_m21_all_10_toxicology_families_preserve_empirical_over_computational(tox_family: str) -> None:
    sett = evaluate_safety_triangulation_tensor(
        "DRUG-TEST",
        tox_family,
        {
            SETT_EVIDENCE_STRATA[0]: "POSITIVE",
            SETT_EVIDENCE_STRATA[-1]: "NEGATIVE",
        },
    )
    assert sett["computational_prediction_overrode_empirical"] is False
    assert sett["empirical_vs_computational_conflict"] is True


def test_m19_m22_safety_ddi_pgx_and_ps_only_pv() -> None:
    ddi = audit_cyp_interaction_evidence("CYP3A4", mention_only_in_label=True)
    assert "SEP-073" in ddi["applicable_rules"]
    pgx = evaluate_pgx_evidence("CYP2C19", "clopidogrel", "A", "EUR", "EAS", clinical_pk_bridged=False)
    assert pgx["population_transport_verified"] is False

    pv_ps = compute_disproportionality_signals(45, 200, 300, 10000, role_cod="PS")
    assert pv_ps["primary_suspect_verified"] is True
    assert float(pv_ps["reporting_odds_ratio"]) > 5.0
    assert pv_ps["establishes_incidence_or_causality"] is False
    pv_ss = compute_disproportionality_signals(45, 200, 300, 10000, role_cod="SS")
    assert pv_ss["primary_suspect_verified"] is False


@pytest.mark.parametrize("modality_name", list(MODALITY_REQUIRED_AXES.keys()))
def test_m27_all_11_drug_modalities_enforce_axis_contracts(modality_name: str) -> None:
    v = validate_modality_profile(modality_name, {})
    assert v["modality_contract_complete"] is False
    assert len(v["missing_axes"]) >= 1


def test_m23_m27_genomics_bridge_mcg_repurposing_combinations_and_modalities() -> None:
    assert len(ENTER_GENOMICS_11_PACKAGES) == 11
    gpbc = evaluate_genetic_pharmacological_bridge(
        "PCSK9",
        "EFO_0001645",
        coloc_pph4=0.94,
        mr_p_value=1e-9,
        mr_steiger_passed=True,
        gain_or_loss_direction_known=False,
        matched_target_tissue_validated=True,
        pharmacological_perturbation_validated=False,
    )
    assert gpbc["genetic_status"] == "GENETIC_EVIDENCE_STRONG"
    assert gpbc["direction_status"] == "PHARMACOLOGICAL_DIRECTION_UNRESOLVED"
    assert "SEP-074" in gpbc["applicable_rules"]

    e1 = MechanismEdge("DRUG-1", "GENE-A", "intervention", -1, "hepatocyte")
    e2 = MechanismEdge("GENE-A", "DISEASE-Y", "association", 1, "hepatocyte")
    comp = compose_mechanism_edges(e1, e2)
    assert comp["establishes_causal_chain"] is False
    assert "SEP-075" in comp["applicable_rules"]
    prox = compute_network_proximity({"A": {"B"}, "B": {"A", "C"}, "C": {"B"}}, {"A"}, {"C"})
    assert float(prox["closest_distance"]) == 2.0

    rep = evaluate_repurposing_hypothesis("D1", "IND1", [1.5, -1.2, 0.8, -0.7], [-1.4, 1.1, -0.9, 0.6], prior_negative_trials=1)
    assert rep["status"] == "CONTRADICTED_BY_PRIOR_NEGATIVE_CLINICAL_TRIAL"

    comb = evaluate_combination_point(0.4, 0.4, 0.68, 1.0, 1.0, iso_dose_a_at_effect_ab=3.0, iso_dose_b_at_effect_ab=3.0)
    assert comb["synergy_definitions_disagree"] is True

    cmod = compare_across_modalities("SM-1", "small_molecule", {"potency": 8.2}, "PR-1", "degrader", {"potency": 8.9})
    assert cmod["status"] == "INCOMPARABLE"
    assert "SEP-076" in cmod["applicable_rules"]


@pytest.mark.parametrize("source_id", sorted(PUBLIC_DATA_SOURCE_CATALOG.keys()))
def test_all_22_public_data_source_contracts_audit_license_and_limitations(source_id: str) -> None:
    contract = PUBLIC_DATA_SOURCE_CATALOG[source_id]
    assert isinstance(contract.unrestricted_commercial_reuse, bool)
    assert len(contract.license_summary) >= 2
    assert len(contract.known_limitations) >= 1
    assert any(c.unrestricted_commercial_reuse is False for c in PUBLIC_DATA_SOURCE_CATALOG.values())


def test_m28_m35_translational_pillars() -> None:
    np_rec = audit_natural_product_record("NP-1", "crude_botanical_extract", has_pains_or_redox_alert=True)
    assert "SEP-077" in np_rec["applicable_rules"]

    syn = audit_reaction_route_evidence([0.85, None, 0.70], {"C": 10, "H": 12, "O": 2}, {"C": 10, "H": 10, "O": 1})
    assert syn["mass_balanced"] is False

    form = compare_formulation_solubility_records(
        {"polymorph": "Form_I", "ph": 6.8, "medium": "FaSSIF"},
        {"polymorph": "Form_II", "ph": 2.0, "medium": "SGF"},
    )
    assert form["directly_comparable"] is False

    tr = audit_preclinical_to_clinical_translation("Mus musculus", 0.72, False, True)
    assert tr["clinical_efficacy_established"] is False

    clin = audit_clinical_trial_portfolio(
        [
            {"nct_id": "NCT001", "status": "COMPLETED", "outcome": "NEGATIVE", "endpoint_switched": False},
            {"nct_id": "NCT001", "status": "COMPLETED", "outcome": "NEGATIVE", "endpoint_switched": True},
        ]
    )
    assert clin["unique_trial_count"] == 1
    assert clin["trial_count_establishes_efficacy"] is False

    pat = audit_public_patent_compound_overlap(["CCO.Cl"], {"WO2026001": ["CCO"]})
    assert pat["constitutes_legal_freedom_to_operate"] is False
    assert "SEP-078" in pat["applicable_rules"]

    study = ScientificStudyDesign("EMOL08v0", "CONFIRMATORY", "pKi", "squared_error")
    assert study.bar_increment == 0
