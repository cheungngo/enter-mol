from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np

from entermol.physics import (
    analyze_conformer_ensemble,
    analyze_trajectory_retention,
    classify_water_sites,
    evaluate_potential_against_reference,
)
from entermol.structure import (
    build_structure_evidence_card,
    compare_coordinates,
    parse_mmcif,
    parse_pdb,
    validate_pose_geometry,
)
from entermol.therapeutics import (
    evaluate_binary_classification,
    evaluate_regression,
    expected_calibration_error,
    split_conformal_intervals,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_kabsch_alignment_and_posebusters_clash_detection() -> None:
    ref_pdb = (REPO_ROOT / "benchmarks/fixtures/tyk2_complex_ref.pdb").read_text(encoding="utf-8")
    clash_pdb = (REPO_ROOT / "benchmarks/fixtures/tyk2_complex_clashing_pred.pdb").read_text(encoding="utf-8")

    ref_struct = parse_pdb(ref_pdb, name="ref")
    clash_struct = parse_pdb(clash_pdb, name="clash_pred")

    # Rigidly rotated + translated copy of ref_struct must align back to RMSD ~ 0.0, TM-score = 1.0, lDDT = 1.0
    theta = 0.73
    rot = np.array(
        [
            [math.cos(theta), -math.sin(theta), 0.0],
            [math.sin(theta), math.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    moved = (ref_struct.coords @ rot.T) + np.array([12.5, -4.2, 8.1])
    metrics_exact = compare_coordinates(moved, ref_struct.coords)
    assert metrics_exact.rmsd_angstrom < 1e-6
    assert math.isclose(metrics_exact.tm_score, 1.0, rel_tol=1e-4)
    assert math.isclose(metrics_exact.lddt, 1.0, rel_tol=1e-4)

    # Clean reference passes PoseBusters check; clashing high-pLDDT prediction fails!
    val_ref = validate_pose_geometry(ref_struct)
    val_clash = validate_pose_geometry(clash_struct)
    assert val_ref.pose_valid is True
    assert val_clash.pose_valid is False
    assert val_clash.intermolecular_clash_count >= 1
    assert clash_struct.mean_plddt() > 90.0  # High confidence yet physically invalid (SEP-002)!

    card = build_structure_evidence_card("TYK2-LIG", experimental=None, predictions=[], validity=val_clash)
    assert card["experimental_measurement"]["status"] == "MISSING"
    assert card["physical_validity"]["pose_valid"] is False


def test_mmcif_parser() -> None:
    cif = """
data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.label_atom_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_seq_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
_atom_site.type_symbol
ATOM 1 CA ALA A 1 1.0 2.0 3.0 91.2 C
HETATM 2 C1 LIG A 9 4.5 2.0 3.0 84.0 C
"""
    st = parse_mmcif(cif)
    assert len(st.atoms) == 2
    assert len(st.ligand_atoms()) == 1


def test_physics_conformers_mlip_and_md_drift() -> None:
    fixture = json.loads((REPO_ROOT / "benchmarks/reference_results/cyclosporine_conformers.json").read_text(encoding="utf-8"))
    aim_eval = evaluate_potential_against_reference(
        fixture["aimnet2_macro_kcal_mol"],
        fixture["dft_reference_kcal_mol"],
    )
    ff_eval = evaluate_potential_against_reference(
        fixture["uncalibrated_ff_kcal_mol"],
        fixture["dft_reference_kcal_mol"],
    )
    assert aim_eval["exact_rank_order_preserved"] is True
    assert aim_eval["rmse_kcal_mol"] < 0.85
    assert ff_eval["exact_rank_order_preserved"] is False

    boltz_ens = analyze_conformer_ensemble([0.0, 0.6, 2.4], bioactive_index=1).value
    assert math.isclose(sum(boltz_ens["boltzmann_weights"]), 1.0, rel_tol=1e-5)
    assert boltz_ens["bioactive_strain_free_energy_kcal_mol"] > 0.5

    drift = analyze_trajectory_retention([0.0, 10.0, 25.0, 40.0], [0.9, 1.4, 3.1, 4.6])
    assert drift["hallucination_drift_20_40ns_flag"] is True

    waters = classify_water_sites(
        [
            {"site_id": "W1", "occupancy": 0.92, "delta_g_solv_kcal_mol": -2.8},
            {"site_id": "W2", "occupancy": 0.68, "delta_g_solv_kcal_mol": 1.9},
        ]
    )
    assert waters[0]["classification"] == "CONSERVED_STRUCTURAL_BRIDGE"
    assert waters[1]["classification"] == "DISPLACEABLE_UNFAVORABLE_WATER"


def test_therapeutics_lifted_safety_and_conformal_calibration() -> None:
    # Single-class ground truth returns Lifted MISSING instead of crashing or silently returning 0.0
    deg = evaluate_binary_classification([1, 1, 1, 1], [0.2, 0.7, 0.8, 0.9]).value
    assert deg["auroc"]["status"] == "MISSING"
    assert deg["auroc"]["zero_imputed"] is False

    reg_deg = evaluate_regression([3.0, 3.0, 3.0], [2.5, 3.0, 3.5]).value
    assert reg_deg["r2"]["status"] == "MISSING"

    ece = expected_calibration_error([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_bins=5)
    assert 0.0 <= ece <= 0.2

    conf = split_conformal_intervals(
        cal_y_true=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        cal_y_pred=[1.1, 1.8, 3.2, 3.7, 5.1, 6.4],
        test_y_pred=[2.5, 4.5],
        alpha=0.2,
    )
    assert conf["conformal_half_width"] >= 0.2
    assert len(conf["intervals"]) == 2
