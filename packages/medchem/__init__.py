"""M03-M05 (`enter_sar`, `enter_mmp`, `enter_cliff`) — SAR Continuity, Matched Molecular Pairs,
Order-m Hypercube Molecular Difference Calculus (`ALG-MDC-2`, `UPG-11`, `X-Chain-A`, `SEP-111`),
Activity-Cliff Decomposition Engine (ACDE, Section 6.4), and Ligand Efficiency / LipE Bias Auditing.
"""
from __future__ import annotations

import itertools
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
    """Algorithm MDC (Section 6.3): Second-order difference D_ab f = f_11 - f_10 - f_01 + f_00."""
    if replicate_sd <= 0.0:
        raise EpistemicInvariantError("replicate_sd must be > 0.")
    c_vec = np.asarray([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
    if covariance_matrix is None:
        sigma = np.eye(4, dtype=np.float64) * (replicate_sd ** 2)
    else:
        sigma = np.asarray(covariance_matrix, dtype=np.float64)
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
        "second_order_difference_d_ab": d_ab,
        "propagated_se": se_dab,
        "z_nonadd": z_nonadd,
        "regime": regime,
    }


def evaluate_hypercube_sar_interactions(
    observed_vertices: dict[tuple[int, ...], float],
    dimension_m: int,
    vertex_replicate_variances: dict[tuple[int, ...], float] | None = None,
    prior_variance: float = 0.04,
    shrinkage_weight: float = 0.25,
) -> dict[str, object]:
    """`ALG-MDC-2` (`UPG-11`, `X-Chain-A`, `SEP-111`): Order-m combinatorial R-group SAR hypercube calculus.

    - Evaluates exact Möbius / forward-difference interactions Delta_S f = sum_{T subseteq S} (-1)^{|S|-|T|} f(1_T)
      for every subset S whose subcube vertices are 100% observed.
    - NEVER zero-imputes missing corners (`X-Chain-A` `empty = UNEVALUATED`, `SEP-111`).
    - Computes empirical-Bayes shrunk vertex variances (`EMC03-B` proxy) and observed 2-face cycle consistency (`EMC03-A`).
    """
    if isinstance(dimension_m, bool) or not (2 <= dimension_m <= 10):
        raise EpistemicInvariantError("dimension_m must be an integer in [2, 10].")
    if not observed_vertices:
        raise EpistemicInvariantError("observed_vertices must be non-empty.")
    if prior_variance <= 0.0 or not (0.0 <= shrinkage_weight <= 1.0):
        raise EpistemicInvariantError("Invalid prior_variance or shrinkage_weight.")

    clean_obs: dict[tuple[int, ...], float] = {}
    for k, val in observed_vertices.items():
        if len(k) != dimension_m or any(b not in (0, 1) for b in k):
            raise EpistemicInvariantError(f"Invalid binary hypercube vertex key {k!r} for dimension {dimension_m}.")
        fv = float(val)
        if not math.isfinite(fv):
            raise EpistemicInvariantError(f"Non-finite vertex potency at {k!r}.")
        clean_obs[tuple(int(b) for b in k)] = fv

    shrunk_var: dict[tuple[int, ...], float] = {}
    for v_key in clean_obs:
        if vertex_replicate_variances is not None and v_key in vertex_replicate_variances:
            rv = float(vertex_replicate_variances[v_key])
            if rv < 0.0 or not math.isfinite(rv):
                raise EpistemicInvariantError(f"Invalid replicate variance at {v_key!r}.")
            shrunk_var[v_key] = shrinkage_weight * prior_variance + (1.0 - shrinkage_weight) * rv
        else:
            shrunk_var[v_key] = prior_variance

    evaluated_interactions: dict[str, dict[str, object]] = {}
    unevaluated_subsets: list[list[int]] = []

    for order in range(1, dimension_m + 1):
        for subset in itertools.combinations(range(dimension_m), order):
            # Subcube anchored at 0 outside `subset`: requires all 2^|subset| vertices T subseteq subset
            sub_vertices: list[tuple[tuple[int, ...], int]] = []
            missing_corner = False
            for r_t in range(order + 1):
                for t_sub in itertools.combinations(subset, r_t):
                    bits = [0] * dimension_m
                    for idx in t_sub:
                        bits[idx] = 1
                    v_tup = tuple(bits)
                    if v_tup not in clean_obs:
                        missing_corner = True
                        break
                    sign = -1 if ((order - r_t) % 2 == 1) else 1
                    sub_vertices.append((v_tup, sign))
                if missing_corner:
                    break

            label = "S_" + "_".join(str(i) for i in subset)
            if missing_corner:
                unevaluated_subsets.append(list(subset))
                evaluated_interactions[label] = {
                    "sites": list(subset),
                    "order": order,
                    "status": "UNEVALUATED_MISSING_VERTEX",
                    "interaction_delta": None,
                    "z_score": None,
                }
            else:
                delta_s = sum(sign * clean_obs[vt] for vt, sign in sub_vertices)
                var_s = sum(shrunk_var[vt] for vt, _ in sub_vertices)
                se_s = math.sqrt(max(var_s, 1e-15))
                evaluated_interactions[label] = {
                    "sites": list(subset),
                    "order": order,
                    "status": "EVALUATED",
                    "interaction_delta": delta_s,
                    "propagated_se": se_s,
                    "z_score": abs(delta_s) / se_s,
                }

    # Count observed complete 2-faces across the entire m-cube (any background assignment on remaining m-2 coordinates)
    observed_2faces = 0
    nonadditive_2faces = 0
    for i, j in itertools.combinations(range(dimension_m), 2):
        other_sites = [s for s in range(dimension_m) if s not in (i, j)]
        for bg in itertools.product((0, 1), repeat=len(other_sites)):
            base = [0] * dimension_m
            for pos, s in enumerate(other_sites):
                base[s] = bg[pos]
            v00 = tuple(base)
            b10 = list(base)
            b10[i] = 1
            b01 = list(base)
            b01[j] = 1
            b11 = list(base)
            b11[i] = 1
            b11[j] = 1
            v10, v01, v11 = tuple(b10), tuple(b01), tuple(b11)
            if v00 in clean_obs and v10 in clean_obs and v01 in clean_obs and v11 in clean_obs:
                observed_2faces += 1
                d2 = clean_obs[v11] - clean_obs[v10] - clean_obs[v01] + clean_obs[v00]
                se2 = math.sqrt(shrunk_var[v00] + shrunk_var[v10] + shrunk_var[v01] + shrunk_var[v11])
                if abs(d2) / max(se2, 1e-12) >= 2.0:
                    nonadditive_2faces += 1

    total_vertices = 1 << dimension_m
    complete = len(clean_obs) == total_vertices
    return {
        "algorithm_id": "ALG-MDC-2",
        "dimension_m": dimension_m,
        "total_hypercube_vertices": total_vertices,
        "observed_vertex_count": len(clean_obs),
        "missing_vertex_count": total_vertices - len(clean_obs),
        "zero_imputation_performed": False,
        "observed_complete_2faces": observed_2faces,
        "significant_nonadditive_2faces": nonadditive_2faces,
        "interactions": evaluated_interactions,
        "unevaluated_subsets": unevaluated_subsets,
        "scientific_status": "VERIFIED" if complete else "PARTIAL",
        "source_sheet": "X-Chain-A",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": [] if complete else ["SEP-111"],
        "bar_increment": 0,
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
        "delta_y": delta_y,
        "similarity_2d": similarity_2d,
        "sali_index": sali,
        "plausible_mechanisms": causes_plausible,
        "components_independently_identifiable": not unresolved_confounding,
    }


def calculate_ligand_efficiency(p_activity: float, heavy_atom_count: int, temperature_k: float = 298.15) -> float:
    """LE = -Delta G / N_heavy = (1.364 * pIC50) / HAC at 298.15 K (kcal/mol per heavy atom)."""
    if heavy_atom_count < 1:
        raise EpistemicInvariantError("heavy_atom_count must be >= 1.")
    rt_ln10 = 1.98720425864083e-3 * temperature_k * math.log(10.0)
    return (rt_ln10 * p_activity) / float(heavy_atom_count)


def calculate_lipophilic_efficiency(p_activity: float, clogp: float) -> float:
    """LipE (LLE) = pActivity - cLogP."""
    return float(p_activity - clogp)


def audit_efficiency_metric_bias(p_activities: list[float], heavy_atom_counts: list[int], clogps: list[float]) -> dict[str, object]:
    """Audit hyperbolically inflated LE on small fragments vs size-independent LipE."""
    if len(p_activities) < 3 or len(p_activities) != len(heavy_atom_counts) or len(p_activities) != len(clogps):
        raise EpistemicInvariantError("Matched lists of length >= 3 required for efficiency bias audit.")
    les = [calculate_ligand_efficiency(p, h) for p, h in zip(p_activities, heavy_atom_counts)]
    lipes = [calculate_lipophilic_efficiency(p, lp) for p, lp in zip(p_activities, clogps)]
    h_arr = np.asarray(heavy_atom_counts, dtype=np.float64)
    le_arr = np.asarray(les, dtype=np.float64)
    corr_le_hac = float(np.corrcoef(h_arr, le_arr)[0, 1]) if np.std(h_arr) > 0 and np.std(le_arr) > 0 else 0.0
    return {
        "mean_le": float(np.mean(le_arr)),
        "mean_lipe": float(np.mean(lipes)),
        "le_vs_heavy_atom_correlation": corr_le_hac,
        "fragment_size_inflation_bias_detected": corr_le_hac < -0.5,
    }
