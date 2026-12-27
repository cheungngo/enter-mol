"""Chodera-Style Enthalpy–Entropy Algebraic Coupling & Null-Model Auditor (Algorithm 7, Section 11, SEP-053)."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_enthalpy_entropy_coupling(
    delta_g_kcal_mol: list[float],
    delta_h_kcal_mol: list[float],
    minus_t_delta_s_kcal_mol: list[float],
    entropy_is_derived: bool = True,
    sigma_dh_measurement: float = 0.50,
    sigma_dg_measurement: float = 0.20,
    n_null_simulations: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Audit Cov(Delta H, -T Delta S) against algebraic variance coupling and ITC measurement-noise null models."""
    dg = np.asarray(delta_g_kcal_mol, dtype=float)
    dh = np.asarray(delta_h_kcal_mol, dtype=float)
    mtds = np.asarray(minus_t_delta_s_kcal_mol, dtype=float)
    n = int(dg.size)
    if dh.size != n or mtds.size != n or n < 4:
        raise EpistemicInvariantError("Requires >= 4 paired (dG, dH, -TdS) records.")

    obs_corr = float(np.corrcoef(dh, mtds)[0, 1])
    var_dh = float(np.var(dh, ddof=1))
    var_dg = float(np.var(dg, ddof=1))
    cov_dh_dg = float(np.cov(dh, dg, ddof=1)[0, 1])
    implied_cov = cov_dh_dg - var_dh

    # Null model: Delta G and true Delta H are uncoupled beyond empirical means/SDs, with derived E = dG - dH
    rng = np.random.default_rng(seed)
    sd_dg_true = math.sqrt(max(var_dg, sigma_dg_measurement**2))
    sd_dh_true = math.sqrt(max(var_dh, sigma_dh_measurement**2))

    null_corrs: list[float] = []
    for _ in range(n_null_simulations):
        sim_dg = rng.normal(float(np.mean(dg)), sd_dg_true, size=n)
        sim_dh = rng.normal(float(np.mean(dh)), sd_dh_true, size=n)
        sim_e = sim_dg - sim_dh
        if float(np.std(sim_dh)) > 1e-12 and float(np.std(sim_e)) > 1e-12:
            null_corrs.append(float(np.corrcoef(sim_dh, sim_e)[0, 1]))

    null_arr = np.asarray(null_corrs, dtype=float)
    null_mean_r = float(np.mean(null_arr))
    # One-sided test: is observed anticorrelation MORE negative than the uncoupled algebraic null?
    p_beyond_null = float((1 + int(np.sum(null_arr <= obs_corr))) / (len(null_arr) + 1))

    error_dominated = (sigma_dh_measurement**2 / max(var_dh, 1e-9)) >= 0.25

    if entropy_is_derived and error_dominated:
        verdict = "MEASUREMENT_ERROR_SENSITIVE"
    elif entropy_is_derived and p_beyond_null >= 0.05:
        verdict = "ALGEBRAIC_COUPLING_PRESENT"
    elif obs_corr < -0.5 and p_beyond_null < 0.05:
        verdict = "COMPENSATION_BEYOND_NULL_SUPPORTED"
    elif obs_corr < -0.3:
        verdict = "OBSERVED_ANTICORRELATION"
    else:
        verdict = "MECHANISTIC_INTERPRETATION_UNRESOLVED"

    return {
        "n_records": n,
        "entropy_is_derived_from_dg_minus_dh": entropy_is_derived,
        "observed_corr_dh_vs_minus_tds": round(obs_corr, 6),
        "var_delta_h": round(var_dh, 6),
        "var_delta_g": round(var_dg, 6),
        "algebraic_implied_cov_dh_vs_e": round(implied_cov, 6),
        "null_coupled_mean_corr": round(null_mean_r, 6),
        "p_value_beyond_algebraic_null": round(p_beyond_null, 6),
        "verdict": verdict,
        "mechanistic_compensation_established": False,
        "applicable_rules": ["SEP-053"],
    }
