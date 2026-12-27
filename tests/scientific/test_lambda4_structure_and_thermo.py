from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from entermol.physics.closure import audit_thermodynamic_closure
from entermol.physics.mathematical_coupling import audit_enthalpy_entropy_coupling
from entermol.physics.uncertainty_propagation import propagate_derived_entropy_uncertainty
from entermol.structure.alignment_sensitivity import (
    audit_bfactor_resolution_adjustment,
    compute_alignment_convention_sensitivity,
)
from entermol.structure.alignment_witness import build_alignment_witness
from entermol.structure.correspondence import verify_residue_correspondence
from entermol.structure.parsers.pdb import parse_pdb

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_pdb_ca_chain(chain: str, n_res: int, offset: tuple[float, float, float] = (0.0, 0.0, 0.0), start_res: int = 1) -> str:
    lines = []
    for idx in range(n_res):
        res_seq = start_res + idx
        x = 3.8 * idx + offset[0]
        y = 0.5 * (idx % 3) + offset[1]
        z = 0.2 * (idx % 2) + offset[2]
        lines.append(
            f"ATOM  {idx+1:5d}  CA  ALA {chain}{res_seq:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C"
        )
    lines.append("END")
    return "\n".join(lines)


@pytest.mark.parametrize("n_res", [6, 10, 15, 25])
@pytest.mark.parametrize("shift", [0.0, 1.5, 10.0])
def test_rigid_translation_preserves_zero_rmsd_in_alignment_witness(n_res: int, shift: float) -> None:
    ref = parse_pdb(_make_pdb_ca_chain("A", n_res, (0.0, 0.0, 0.0)), name="REF")
    cmp_s = parse_pdb(_make_pdb_ca_chain("A", n_res, (shift, -shift, 2.0 * shift)), name="CMP")
    corr = verify_residue_correspondence(ref, cmp_s)
    assert corr["aligned_residues"] == n_res
    wit = build_alignment_witness(ref, cmp_s)
    assert wit.aligned_residues == n_res
    assert wit.global_rmsd == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize(
    "start_cmp,expected_overlap",
    [(1, 12), (3, 10), (5, 8), (7, 6), (9, 4)],
)
def test_partial_residue_correspondence_coverage_and_warning(start_cmp: int, expected_overlap: int) -> None:
    ref = parse_pdb(_make_pdb_ca_chain("A", 12, start_res=1), name="REF12")
    cmp_s = parse_pdb(_make_pdb_ca_chain("A", 12, start_res=start_cmp), name="CMP12")
    corr = verify_residue_correspondence(ref, cmp_s)
    assert corr["aligned_residues"] == expected_overlap


def test_real_tyk2_fixture_alignment_witness() -> None:
    ref = parse_pdb((REPO_ROOT / "benchmarks/fixtures/tyk2_complex_ref.pdb").read_text(encoding="utf-8"), name="tyk2_ref")
    pred = parse_pdb((REPO_ROOT / "benchmarks/fixtures/tyk2_complex_clashing_pred.pdb").read_text(encoding="utf-8"), name="tyk2_pred")
    wit = build_alignment_witness(ref, pred)
    assert wit.aligned_residues >= 3
    assert wit.global_rmsd >= 0.0


@pytest.mark.parametrize(
    "conventions,expected_d_align",
    [
        ({"global_ca": 1.2, "pocket_ca": 1.4, "domain_1": 1.1}, 0.3),
        ({"global_ca": 34.14, "tm_bundle_only": 1.84}, 32.30),  # EMOL03vD GLP1R/HTR2A domain-shift sensitivity
        ({"c1": 2.0, "c2": 2.0, "c3": 2.0}, 0.0),
        ({"all_heavy": 4.5, "backbone": 2.1, "active_site": 0.9}, 3.6),
        ({"chain_A": 0.8, "dimer_AB": 6.3}, 5.5),
    ],
)
def test_alignment_convention_sensitivity_d_align(conventions: dict[str, float], expected_d_align: float) -> None:
    rep = compute_alignment_convention_sensitivity(conventions)
    assert float(rep["d_align_spread"]) == pytest.approx(expected_d_align, abs=1e-5)  # type: ignore[arg-type]


@pytest.mark.parametrize("slope", [5.0, 10.0, 15.0, 0.0])
def test_bfactor_resolution_observational_adjustment_model(slope: float) -> None:
    rng = np.random.default_rng(55)
    res_list = []
    bf_list = []
    sids = []
    for j in range(15):
        rj = 1.4 + 0.15 * j
        uj = float(rng.normal(0.0, 1.5))
        for _ in range(6):
            res_list.append(rj)
            bf_list.append(12.0 + slope * rj + uj + float(rng.normal(0.0, 0.5)))
            sids.append(f"PDB-{j:02d}")
    out = audit_bfactor_resolution_adjustment(bf_list, res_list, sids)
    assert abs(float(out["beta_resolution_slope"]) - slope) < 2.5  # type: ignore[arg-type]
    assert out["establishes_physiological_dynamics"] is False


def test_emol03vi_row1_exact_thermodynamic_closure_residual() -> None:
    # -7.227533 - (-19.098948) - 11.971558 = -0.100143
    rep = audit_thermodynamic_closure([-7.227533], [-19.098948], [11.971558], tolerance_kcal_mol=0.05)
    assert float(rep["residuals_kcal_mol"][0]) == pytest.approx(-0.100143, abs=1e-6)  # type: ignore[index]
    assert rep["closure_violation_count"] == 1


@pytest.mark.parametrize(
    "dg,dh,mtds,tol,expect_clean",
    [
        ([-8.0, -9.5], [-12.0, -14.0], [4.0, 4.5], 0.05, True),
        ([-8.0, -9.5], [-12.0, -14.0], [4.02, 4.49], 0.05, True),
        ([-8.0, -9.5], [-12.0, -14.0], [4.25, 4.5], 0.05, False),
        ([-7.227533], [-19.098948], [11.971558], 0.05, False),
        ([-10.0], [-5.0], [-5.0], 0.01, True),
        ([-10.0], [-5.0], [-4.8], 0.05, False),
    ],
)
def test_thermodynamic_closure_tolerance_cases(
    dg: list[float],
    dh: list[float],
    mtds: list[float],
    tol: float,
    expect_clean: bool,
) -> None:
    rep = audit_thermodynamic_closure(dg, dh, mtds, tolerance_kcal_mol=tol)
    assert (int(rep["closure_violation_count"]) == 0) is expect_clean  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "sig_g,sig_h,corr",
    [
        (0.2, 0.5, 0.0),
        (0.3, 0.4, 0.0),
        (0.5, 0.5, 0.5),
        (0.5, 0.5, -0.5),
        (0.1, 1.0, 0.2),
    ],
)
def test_derived_entropy_uncertainty_propagation_formula(sig_g: float, sig_h: float, corr: float) -> None:
    out = propagate_derived_entropy_uncertainty(sig_g, sig_h, corr_dg_dh=corr)
    expected_var = sig_g**2 + sig_h**2 - 2.0 * corr * sig_g * sig_h
    assert out["sigma_minus_t_delta_s"] == pytest.approx(np.sqrt(max(0.0, expected_var)), abs=1e-5)


@pytest.mark.parametrize("dh_spread", [1.5, 3.0, 5.0, 8.0])
def test_chodera_algebraic_coupling_detects_spurious_enthalpy_entropy_compensation(dh_spread: float) -> None:
    # Narrow Delta G window + noisy/wide Delta H -> E = Delta G - Delta H exhibits strong spurious correlation with -Delta H!
    rng = np.random.default_rng(2026)
    dg = rng.normal(-8.5, 0.35, size=50)
    dh = rng.normal(-11.0, dh_spread, size=50)
    mtds = dg - dh
    rep = audit_enthalpy_entropy_coupling(
        dg.tolist(),
        dh.tolist(),
        mtds.tolist(),
        entropy_is_derived=True,
        sigma_dh_measurement=0.6,
        sigma_dg_measurement=0.2,
        n_null_simulations=300,
        seed=42,
    )
    assert rep["verdict"] in ("ALGEBRAIC_COUPLING_PRESENT", "MEASUREMENT_ERROR_SENSITIVE")
    assert rep["mechanistic_compensation_established"] is False
