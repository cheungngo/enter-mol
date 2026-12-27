"""First-Order Thermodynamic & Layerwise Uncertainty Propagation with Covariance Accounting."""
from __future__ import annotations

import math
from entermol.core.schemas.lifted import EpistemicInvariantError


def propagate_derived_entropy_uncertainty(
    sigma_delta_g: float,
    sigma_delta_h: float,
    corr_dg_dh: float = 0.0,
) -> dict[str, float]:
    """For E = -T Delta S = Delta G - Delta H, Var(E) = Var(dG) + Var(dH) - 2 Cov(dG, dH)."""
    if sigma_delta_g < 0.0 or sigma_delta_h < 0.0 or not (-1.0 <= corr_dg_dh <= 1.0):
        raise EpistemicInvariantError("Invalid standard errors or correlation in propagate_derived_entropy_uncertainty.")
    cov_dg_dh = corr_dg_dh * sigma_delta_g * sigma_delta_h
    var_e = max(0.0, sigma_delta_g**2 + sigma_delta_h**2 - 2.0 * cov_dg_dh)
    # Induced error covariance between measured Delta H and derived E = Delta G - Delta H: Cov(eps_H, eps_G - eps_H) = Cov(G, H) - Var(H)
    induced_err_cov = cov_dg_dh - (sigma_delta_h**2)
    return {
        "sigma_minus_t_delta_s": round(math.sqrt(var_e), 6),
        "induced_error_covariance_dh_vs_mtds": round(induced_err_cov, 6),
    }
