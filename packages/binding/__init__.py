"""M09 & M13 (`enter_binding`, `enter_freeenergy`) — Thermodynamic Cycle Residual (TCR) &
Weighted Graph Hodge Potential Decomposition (Section 10).

Decomposes directed relative free-energy edges g = B * phi_hat + r where
    phi_hat = argmin_phi ||W^{1/2} (B phi - g)||_2^2.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class FreeEnergyEdge:
    edge_id: str
    source_state: str
    target_state: str
    delta_g_kcal_mol: float
    sigma_kcal_mol: float = 0.25


def audit_thermodynamic_cycle(
    cycle_edges: list[FreeEnergyEdge],
    signs: list[int] | None = None,
    covariance_matrix: list[list[float]] | None = None,
) -> dict[str, object]:
    """Algorithm TCR (Section 10): Closed-cycle residual r(C) = sum_e s_e Delta G_e and Z_C."""
    m = len(cycle_edges)
    if m < 3:
        raise EpistemicInvariantError("A closed thermodynamic cycle requires >= 3 directed edges.")
    s_vec = np.ones(m, dtype=float) if signs is None else np.asarray(signs, dtype=float)
    if s_vec.size != m or not np.all(np.isin(np.abs(s_vec), [1.0])):
        raise EpistemicInvariantError("signs must be +/-1 for every cycle edge.")

    dg = np.asarray([e.delta_g_kcal_mol for e in cycle_edges], dtype=float)
    if covariance_matrix is None:
        cov = np.diag([e.sigma_kcal_mol ** 2 for e in cycle_edges])
    else:
        cov = np.asarray(covariance_matrix, dtype=float)
        if cov.shape != (m, m):
            raise EpistemicInvariantError("Cycle covariance_matrix shape mismatch.")

    residual = float(s_vec @ dg)
    var_c = float(s_vec.T @ cov @ s_vec)
    if var_c <= 0.0:
        raise EpistemicInvariantError("Cycle variance c_C^T Sigma c_C must be > 0.")
    z_c = residual / math.sqrt(var_c)

    return {
        "algorithm": "TCR",
        "emc_branch": "EMC-VII",
        "n_edges": m,
        "cycle_residual_kcal_mol": round(residual, 6),
        "cycle_uncertainty_kcal_mol": round(math.sqrt(var_c), 6),
        "z_cycle": round(z_c, 6),
        "cycle_consistent_2sigma": abs(z_c) <= 2.0,
    }


def hodge_decompose_free_energy_network(edges: list[FreeEnergyEdge]) -> dict[str, object]:
    """Enter Molecular Consistency Decomposition (Section 10): weighted Hodge decomposition g = B phi_hat + r."""
    if len(edges) < 2:
        raise EpistemicInvariantError("hodge_decompose_free_energy_network requires >= 2 edges.")
    nodes = sorted({e.source_state for e in edges} | {e.target_state for e in edges})
    node_idx = {n: i for i, n in enumerate(nodes)}
    m = len(edges)
    n_nodes = len(nodes)

    b_mat = np.zeros((m, n_nodes), dtype=float)
    g_vec = np.zeros(m, dtype=float)
    w_sqrt = np.zeros(m, dtype=float)

    for k, e in enumerate(edges):
        if e.sigma_kcal_mol <= 0.0:
            raise EpistemicInvariantError(f"Non-positive sigma on edge {e.edge_id!r}.")
        # g_e = phi(target) - phi(source)
        b_mat[k, node_idx[e.source_state]] = -1.0
        b_mat[k, node_idx[e.target_state]] = 1.0
        g_vec[k] = e.delta_g_kcal_mol
        w_sqrt[k] = 1.0 / e.sigma_kcal_mol

    # Anchor node 0 at potential 0.0 to fix gauge on connected components or use minimum-norm lstsq
    bw = b_mat * w_sqrt[:, None]
    gw = g_vec * w_sqrt
    phi_hat, _, _, _ = np.linalg.lstsq(bw, gw, rcond=None)
    phi_hat = phi_hat - phi_hat[0]

    exact_part = b_mat @ phi_hat
    residual = g_vec - exact_part
    # Weighted orthogonality check: (B phi_hat)^T W r == 0
    orth_inner = float(np.sum((w_sqrt ** 2) * exact_part * residual))
    chi2 = float(np.sum((residual * w_sqrt) ** 2))

    return {
        "algorithm": "ENTER_MOLECULAR_CONSISTENCY_HODGE",
        "emc_branch": "EMC-VII",
        "n_nodes": n_nodes,
        "n_edges": m,
        "node_potentials_kcal_mol": {n: round(float(phi_hat[node_idx[n]]), 6) for n in nodes},
        "consistent_edge_predictions": [round(float(v), 6) for v in exact_part],
        "hodge_curl_residuals_kcal_mol": [round(float(v), 6) for v in residual],
        "max_abs_residual_kcal_mol": round(float(np.max(np.abs(residual))), 6),
        "weighted_orthogonality_error": round(abs(orth_inner), 10),
        "chi2_inconsistency_statistic": round(chi2, 6),
        "globally_consistent": float(np.max(np.abs(residual))) <= 0.15,
    }
