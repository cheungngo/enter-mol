"""M03-M05 (`enter_sar`, `enter_mmp`, `enter_cliff`) — SAR Continuity, Matched Molecular Pairs,
Molecular Difference Calculus (MDC, Section 6.3), Activity-Cliff Decomposition Engine (ACDE, Section 6.4),
and Ligand Efficiency / LipE Bias Auditing.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_double_transformation_nonadditivity(
    f_00: float,
    f_10: float,
    f_01: float,
    f_11: float,
    covariance_matrix: list[list[float]] | None = None,
    replicate_sd: float = 0.20,
    significance_z: float = 2.0,
) -> dict[str, object]:
    """Algorithm MDC (Section 6.3): Second-order difference D_ab f = f_11 - f_10 - f_01 + f_00
    with covariance-normalized statistic Z_nonadd = |D_ab f| / sqrt(c^T Sigma c), c = (1, -1, -1, 1).
    """
    if replicate_sd <= 0.0:
        raise EpistemicInvariantError("replicate_sd must be > 0.")
    c_vec = np.asarray([1.0, -1.0, -1.0, 1.0], dtype=float)
    # Order corresponding to c = (1, -1, -1, 1) is (f_11, f_10, f_01, f_00)
    if covariance_matrix is None:
        sigma = np.eye(4, dtype=float) * (replicate_sd ** 2)
    else:
        sigma = np.asarray(covariance_matrix, dtype=float)
        if sigma.shape != (4, 4) or np.linalg.norm(sigma - sigma.T) > 1e-8:
            raise EpistemicInvariantError("covariance_matrix must be symmetric 4x4.")

    quad_var = float(c_vec.T @ sigma @ c_vec)
    if quad_var <= 0.0:
        raise EpistemicInvariantError("c^T Sigma c must be strictly positive.")

    d_ab = float(f_11 - f_10 - f_01 + f_00)
    se_dab = math.sqrt(quad_var)
    z_nonadd = abs(d_ab) / se_dab

    if se_dab > 0.75:
        regime = "INSUFFICIENT_PRECISION"
    elif z_nonadd >= significance_z:
        regime = "SIGNIFICANT_NONADDITIVITY_CONTEXT_DEPENDENCE"
    else:
        regime = "CONSISTENT_WITH_EMPIRICAL_ADDITIVITY"

    return {
        "algorithm": "MDC",
        "second_order_difference_d_ab": round(d_ab, 6),
        "propagated_se": round(se_dab, 6),
        "z_nonadd": round(z_nonadd, 6),
        "regime": regime,
    }


def decompose_activity_cliff_pair(
    smiles_i: str,
    smiles_j: str,
    rep_key_i: str,
    rep_key_j: str,
    y_i: float,
    y_j: float,
    assay_id_i: str,
    assay_id_j: str,
    source_id_i: str,
    source_id_j: str,
    similarity_2d: float,
    measurement_se: float = 0.20,
) -> dict[str, object]:
    """Algorithm ACDE (Section 6.4): Separate representation collision, assay/source mismatch,
    stereochemical ambiguity, measurement noise, and unresolved genuine SAR discontinuity.
    """
    if not (0.0 <= similarity_2d <= 1.0) or measurement_se <= 0.0:
        raise EpistemicInvariantError("Invalid similarity_2d or measurement_se in ACDE.")
    delta_y = abs(y_j - y_i)
    sali = delta_y / max(1.0 - similarity_2d, 1e-3)

    causes_plausible: list[str] = []
    unresolved_confounding = False
    if rep_key_i == rep_key_j:
        causes_plausible.append("REPRESENTATION_INSUFFICIENCY_COLLISION")
    if ("@" in smiles_i) != ("@" in smiles_j) or (
        smiles_i.replace("@@", "@") == smiles_j.replace("@@", "@") and smiles_i != smiles_j
    ):
        causes_plausible.append("STEREOCHEMICAL_DISCONTINUITY_OR_AMBIGUITY")
    if assay_id_i != assay_id_j:
        causes_plausible.append("ASSAY_INCOMPATIBILITY")
        unresolved_confounding = True
    if source_id_i != source_id_j:
        causes_plausible.append("INTER_SOURCE_OFFSET")
        unresolved_confounding = True
    if delta_y <= 2.0 * math.sqrt(2.0) * measurement_se:
        causes_plausible.append("WITHIN_MEASUREMENT_UNCERTAINTY")
    if not causes_plausible:
        causes_plausible.append("GENUINE_OBSERVED_SAR_CLIFF")

    return {
        "algorithm": "ACDE",
        "delta_y": round(delta_y, 6),
        "similarity_2d": round(similarity_2d, 6),
        "sali_index": round(sali, 6),
        "plausible_mechanisms": causes_plausible,
        "components_independently_identifiable": not unresolved_confounding,
    }


def calculate_ligand_efficiency(p_activity: float, heavy_atom_count: int, temperature_k: float = 298.15) -> float:
    """LE = -Delta G / N_heavy = (1.364 * pIC50) / HAC at 298.15 K (kcal/mol per heavy atom)."""
    if heavy_atom_count < 1:
        raise EpistemicInvariantError("heavy_atom_count must be >= 1.")
    rt_ln10 = 1.98720425864083e-3 * temperature_k * math.log(10.0)
    return round((rt_ln10 * p_activity) / float(heavy_atom_count), 6)


def calculate_lipophilic_efficiency(p_activity: float, clogp: float) -> float:
    """LipE (LLE) = pActivity - cLogP."""
    return round(p_activity - clogp, 6)


def audit_efficiency_metric_bias(p_activities: list[float], heavy_atom_counts: list[int], clogps: list[float]) -> dict[str, object]:
    """Audit hyperbolically inflated LE on small fragments vs size-independent LipE."""
    if len(p_activities) < 3 or len(p_activities) != len(heavy_atom_counts) or len(p_activities) != len(clogps):
        raise EpistemicInvariantError("Matched lists of length >= 3 required for efficiency bias audit.")
    les = [calculate_ligand_efficiency(p, h) for p, h in zip(p_activities, heavy_atom_counts)]
    lipes = [calculate_lipophilic_efficiency(p, lp) for p, lp in zip(p_activities, clogps)]
    h_arr = np.asarray(heavy_atom_counts, dtype=float)
    le_arr = np.asarray(les, dtype=float)
    corr_le_hac = float(np.corrcoef(h_arr, le_arr)[0, 1]) if np.std(h_arr) > 0 and np.std(le_arr) > 0 else 0.0
    return {
        "mean_le": round(float(np.mean(le_arr)), 6),
        "mean_lipe": round(float(np.mean(lipes)), 6),
        "le_vs_heavy_atom_correlation": round(corr_le_hac, 6),
        "fragment_size_inflation_bias_detected": corr_le_hac < -0.5,
    }
