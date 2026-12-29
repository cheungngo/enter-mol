"""M09 & M13 (`enter_binding`, `enter_freeenergy`) — Incidence-Verified Thermodynamic Cycle Residual (TCR) &
Component-Scoped Gauge-Safe L2 / Huber-IRLS Graph Hodge Decomposition (`ALG-TCR-HODGE-2`, `UPG-10`, `UPG-18`,
`Math05-C`, `Prob02-A`, `SEP-110`, `SEP-130`).
"""
from __future__ import annotations

from collections import defaultdict, deque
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
    """Algorithm TCR 2.0 (`UPG-18`, `SEP-130`): Verify incidence balance B^T c = 0 & PSD covariance
    before computing closed-cycle residual r(C) = sum_e s_e Delta G_e and Z_C.
    """
    m = len(cycle_edges)
    if m < 3:
        raise EpistemicInvariantError("A closed thermodynamic cycle requires >= 3 directed edges.")
    s_vec = np.ones(m, dtype=np.float64) if signs is None else np.asarray(signs, dtype=np.float64)
    if s_vec.size != m or not np.all(np.isin(np.abs(s_vec), [1.0])):
        raise EpistemicInvariantError("signs must be +/-1 for every cycle edge.")

    nodes = sorted({e.source_state for e in cycle_edges} | {e.target_state for e in cycle_edges})
    n_idx = {n: i for i, n in enumerate(nodes)}
    b_mat = np.zeros((m, len(nodes)), dtype=np.float64)
    adj: dict[str, set[str]] = defaultdict(set)
    for k, e in enumerate(cycle_edges):
        if e.sigma_kcal_mol <= 0.0 or not math.isfinite(e.delta_g_kcal_mol):
            raise EpistemicInvariantError(f"Invalid delta_g or sigma on edge {e.edge_id!r}.")
        b_mat[k, n_idx[e.source_state]] -= 1.0
        b_mat[k, n_idx[e.target_state]] += 1.0
        adj[e.source_state].add(e.target_state)
        adj[e.target_state].add(e.source_state)

    # Mandatory UPG-18 incidence balance check: B^T s == 0
    balance = b_mat.T @ s_vec
    if float(np.max(np.abs(balance))) > 1e-9:
        raise EpistemicInvariantError(
            "Signed edges do not form a closed cycle or balanced circulation (B^T c != 0; SEP-130)."
        )

    # Verify connected support of active edges
    visited: set[str] = {nodes[0]}
    q: deque[str] = deque([nodes[0]])
    while q:
        u = q.popleft()
        for v in adj[u]:
            if v not in visited:
                visited.add(v)
                q.append(v)
    connected_support = len(visited) == len(nodes)

    dg = np.asarray([e.delta_g_kcal_mol for e in cycle_edges], dtype=np.float64)
    if covariance_matrix is None:
        cov = np.diag([e.sigma_kcal_mol ** 2 for e in cycle_edges]).astype(np.float64)
    else:
        cov = np.asarray(covariance_matrix, dtype=np.float64)
        if cov.shape != (m, m) or not np.isfinite(cov).all():
            raise EpistemicInvariantError("Cycle covariance_matrix shape mismatch or non-finite.")
        if float(np.max(np.abs(cov - cov.T))) > 1e-8:
            raise EpistemicInvariantError("Cycle covariance_matrix must be symmetric.")
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (cov + cov.T))))
        if min_eig < -1e-9:
            raise EpistemicInvariantError("Cycle covariance_matrix must be positive semidefinite.")

    residual = float(s_vec @ dg)
    var_c = float(s_vec.T @ cov @ s_vec)
    if var_c <= 0.0:
        raise EpistemicInvariantError("Cycle variance c_C^T Sigma c_C must be > 0.")
    z_c = residual / math.sqrt(var_c)

    return {
        "algorithm": "TCR",
        "emc_branch": "EMC-VII",
        "n_edges": m,
        "cycle_residual_kcal_mol": residual,
        "cycle_uncertainty_kcal_mol": math.sqrt(var_c),
        "z_cycle": z_c,
        "cycle_consistent_2sigma": abs(z_c) <= 2.0,
        "cycle_validation": {
            "incidence_balance_verified": True,
            "covariance_symmetric": True,
            "covariance_psd": True,
            "connected_support": connected_support,
        },
        "applicable_rules": ["SEP-130"],
    }


def hodge_decompose_free_energy_network(
    edges: list[FreeEnergyEdge],
    method: str = "l2",
    huber_delta: float = 0.50,
    max_irls_iter: int = 50,
) -> dict[str, object]:
    """Component-aware Gauge-Safe Weighted L2 & Huber-IRLS Graph Hodge Decomposition (`ALG-TCR-HODGE-2`, `UPG-10`).

    Anchors one canonical reference node at potential 0.0 INSIDE EACH connected component so disconnected
    perturbation subgraphs remain exact within-component while cross-component differences are explicitly blocked (`SEP-110`).
    """
    if len(edges) < 2:
        raise EpistemicInvariantError("hodge_decompose_free_energy_network requires >= 2 edges.")
    if method not in ("l2", "huber"):
        raise EpistemicInvariantError(f"Unsupported Hodge projection method {method!r}; expected 'l2' or 'huber'.")
    if method == "huber" and (not math.isfinite(huber_delta) or huber_delta <= 0.0):
        raise EpistemicInvariantError("huber_delta must be finite and > 0.")

    nodes = sorted({e.source_state for e in edges} | {e.target_state for e in edges})
    node_idx = {n: i for i, n in enumerate(nodes)}
    m = len(edges)
    n_nodes = len(nodes)

    b_mat = np.zeros((m, n_nodes), dtype=np.float64)
    g_vec = np.zeros(m, dtype=np.float64)
    base_w_sqrt = np.zeros(m, dtype=np.float64)
    adj: dict[str, set[str]] = defaultdict(set)

    for k, e in enumerate(edges):
        if e.sigma_kcal_mol <= 0.0 or not math.isfinite(e.delta_g_kcal_mol):
            raise EpistemicInvariantError(f"Invalid sigma or delta_g on edge {e.edge_id!r}.")
        b_mat[k, node_idx[e.source_state]] = -1.0
        b_mat[k, node_idx[e.target_state]] = 1.0
        g_vec[k] = float(e.delta_g_kcal_mol)
        base_w_sqrt[k] = 1.0 / float(e.sigma_kcal_mol)
        adj[e.source_state].add(e.target_state)
        adj[e.target_state].add(e.source_state)

    # Identify connected components and anchor the first sorted node in EACH component at 0.0
    visited: set[str] = set()
    components: list[list[str]] = []
    component_of_node: dict[str, int] = {}
    anchor_nodes: list[str] = []

    for nd in nodes:
        if nd in visited:
            continue
        cid = len(components)
        q: deque[str] = deque([nd])
        visited.add(nd)
        comp_members: list[str] = []
        while q:
            u = q.popleft()
            comp_members.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        comp_sorted = sorted(comp_members)
        components.append(comp_sorted)
        anchor_nodes.append(comp_sorted[0])
        for member in comp_sorted:
            component_of_node[member] = cid

    def _anchor_per_component(phi: np.ndarray) -> np.ndarray:
        anchored = phi.copy()
        for comp_members in components:
            ref_i = node_idx[comp_members[0]]
            offset = anchored[ref_i]
            for member in comp_members:
                anchored[node_idx[member]] -= offset
        return anchored

    bw_l2 = b_mat * base_w_sqrt[:, None]
    gw_l2 = g_vec * base_w_sqrt
    phi_l2, _, _, _ = np.linalg.lstsq(bw_l2, gw_l2, rcond=None)
    phi_l2 = _anchor_per_component(phi_l2)

    if method == "l2":
        phi_hat = phi_l2
        eff_w_sqrt = base_w_sqrt
    else:
        phi_hat = phi_l2.copy()
        eff_w_sqrt = base_w_sqrt.copy()
        for _ in range(max_irls_iter):
            res_curr = g_vec - (b_mat @ phi_hat)
            scaled_abs = np.abs(res_curr) * base_w_sqrt
            huber_mult = np.where(scaled_abs > huber_delta, np.sqrt(huber_delta / np.maximum(scaled_abs, 1e-15)), 1.0)
            eff_w_sqrt = base_w_sqrt * huber_mult
            bw_irls = b_mat * eff_w_sqrt[:, None]
            gw_irls = g_vec * eff_w_sqrt
            phi_next, _, _, _ = np.linalg.lstsq(bw_irls, gw_irls, rcond=None)
            phi_next = _anchor_per_component(phi_next)
            if float(np.max(np.abs(phi_next - phi_hat))) <= 1e-10:
                phi_hat = phi_next
                break
            phi_hat = phi_next

    exact_part = b_mat @ phi_hat
    residual = g_vec - exact_part
    orth_inner = float(np.sum((eff_w_sqrt ** 2) * exact_part * residual))
    chi2 = float(np.sum((residual * base_w_sqrt) ** 2))
    # Math05-C orthogonal curl-subspace persistence norm ||P_{(ran B_W)^perp} g_W||_2
    l2_residual = g_vec - (b_mat @ phi_l2)
    curl_persistence_norm = float(np.linalg.norm(l2_residual * base_w_sqrt, ord=2))
    outlier_edges = [
        edges[k].edge_id
        for k in range(m)
        if abs(float(residual[k])) * float(base_w_sqrt[k]) > 3.0
    ]

    rules = ["SEP-130"]
    if len(components) > 1:
        rules.append("SEP-110")

    return {
        "algorithm": "ENTER_MOLECULAR_CONSISTENCY_HODGE",
        "algorithm_id": "ALG-TCR-HODGE-2",
        "emc_branch": "EMC-VII",
        "estimator": method,
        "n_nodes": n_nodes,
        "n_edges": m,
        "connected_component_count": len(components),
        "components": components,
        "component_of_node": component_of_node,
        "component_anchor_nodes": anchor_nodes,
        "cross_component_comparisons_identifiable": len(components) == 1,
        "node_potentials_kcal_mol": {n: float(phi_hat[node_idx[n]]) for n in nodes},
        "consistent_edge_predictions": [float(v) for v in exact_part],
        "hodge_curl_residuals_kcal_mol": [float(v) for v in residual],
        "max_abs_residual_kcal_mol": float(np.max(np.abs(residual))),
        "curl_subspace_persistence_norm": curl_persistence_norm,
        "outlier_3sigma_edge_ids": outlier_edges,
        "weighted_orthogonality_error": abs(orth_inner),
        "chi2_inconsistency_statistic": chi2,
        "globally_consistent": float(np.max(np.abs(residual))) <= 0.15,
        "applicable_rules": rules,
    }


def compare_hodge_node_potentials(
    hodge_report: dict[str, object],
    source_state: str,
    target_state: str,
) -> dict[str, object]:
    """Safely compute phi(target) - phi(source) within a single connected component; refuse cross-component pairs (`L7-009`, `SEP-110`)."""
    comp_map: dict[str, int] = dict(hodge_report["component_of_node"])  # type: ignore[arg-type]
    pot_map: dict[str, float] = dict(hodge_report["node_potentials_kcal_mol"])  # type: ignore[arg-type]
    if source_state not in comp_map or target_state not in comp_map:
        raise EpistemicInvariantError(f"Unknown state in compare_hodge_node_potentials: {source_state!r} or {target_state!r}.")
    if comp_map[source_state] != comp_map[target_state]:
        return {
            "source_state": source_state,
            "target_state": target_state,
            "identifiable": False,
            "delta_g_kcal_mol": None,
            "scientific_status": "NOT_IDENTIFIABLE",
            "obstruction": "INCOMPARABLE_DISCONNECTED_COMPONENTS",
            "applicable_rules": ["SEP-110"],
            "bar_increment": 0,
        }
    return {
        "source_state": source_state,
        "target_state": target_state,
        "identifiable": True,
        "delta_g_kcal_mol": float(pot_map[target_state]) - float(pot_map[source_state]),
        "scientific_status": "VERIFIED",
        "obstruction": None,
        "applicable_rules": [],
        "bar_increment": 0,
    }
