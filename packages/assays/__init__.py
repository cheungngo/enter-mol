"""M07 (`enter_assay`) — 12 Distinct Endpoints, Assay Host Alignment (AHA) &
Bipartite Assay Connectivity Certificate (Section 8, `SEP-071`).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError

DISTINCT_ASSAY_ENDPOINTS: frozenset[str] = frozenset(
    {
        "Kd", "Ki", "IC50", "EC50", "AC50", "GI50",
        "Emax", "kon", "koff", "residence_time", "target_engagement", "cell_response",
    }
)


@dataclass(frozen=True)
class AssayHostSpec:
    assay_id: str
    endpoint: str
    assay_class: str  # "biochemical_binding" | "functional_enzymatic" | "cellular_viability" | "biophysical_kinetics"
    species: str
    system: str
    unit: str
    conditions_tag: str = "standard_pH7.4"
    substrate_km_disclosed: bool = False


def align_assay_hosts(host_a: AssayHostSpec, host_b: AssayHostSpec) -> dict[str, object]:
    """Algorithm AHA (Section 8): Classify H_a <-> H_b into the 6 scientific compatibility levels."""
    if host_a.species != host_b.species or host_a.assay_class != host_b.assay_class:
        status = "INCOMPATIBLE"
    elif host_a.endpoint == host_b.endpoint and host_a.unit == host_b.unit and host_a.conditions_tag == host_b.conditions_tag:
        status = "EXACTLY_COMPATIBLE"
    elif host_a.endpoint == host_b.endpoint and {host_a.unit, host_b.unit} <= {"M", "mM", "uM", "nM", "pM", "pKd", "pIC50"}:
        status = "COMPATIBLE_AFTER_STANDARD_CONVERSION"
    elif {host_a.endpoint, host_b.endpoint} == {"Ki", "IC50"} and (host_a.substrate_km_disclosed and host_b.substrate_km_disclosed):
        status = "CONDITIONALLY_COMPATIBLE"
    elif {host_a.endpoint, host_b.endpoint} <= {"Kd", "Ki", "IC50"}:
        status = "EMPIRICALLY_BRIDGEABLE"
    else:
        status = "INCOMPATIBLE"

    return {
        "algorithm": "AHA",
        "assay_a": host_a.assay_id,
        "assay_b": host_b.assay_id,
        "alignment_status": status,
        "directly_poolable": status == "EXACTLY_COMPATIBLE",
    }


def compute_assay_connectivity_certificate(
    measurements: list[tuple[str, str, float]],
) -> dict[str, object]:
    """Section 8 Assay Connectivity Certificate on additive model y_{ij} = theta_i + b_j + eps_{ij}.

    Constructs the Compound --- Assay bipartite graph, connected components, shared reference compounds,
    exact design-matrix rank, null-space dimension, estimable assay contrasts, and unidentifiable pairs.
    """
    if len(measurements) < 2:
        raise EpistemicInvariantError("compute_assay_connectivity_certificate requires >= 2 measurements.")

    compounds = sorted({c for c, _, _ in measurements})
    assays = sorted({a for _, a, _ in measurements})
    c_idx = {c: i for i, c in enumerate(compounds)}
    a_idx = {a: j for j, a in enumerate(assays)}

    # Build design matrix X of shape (N_obs, N_comp + N_assay)
    n_obs = len(measurements)
    n_cols = len(compounds) + len(assays)
    x_mat = np.zeros((n_obs, n_cols), dtype=float)
    y_vec = np.zeros(n_obs, dtype=float)
    adj: dict[str, set[str]] = defaultdict(set)
    assays_per_comp: dict[str, set[str]] = defaultdict(set)

    for row_i, (comp, asy, val) in enumerate(measurements):
        x_mat[row_i, c_idx[comp]] = 1.0
        x_mat[row_i, len(compounds) + a_idx[asy]] = 1.0
        y_vec[row_i] = float(val)
        c_node = f"C:{comp}"
        a_node = f"A:{asy}"
        adj[c_node].add(a_node)
        adj[a_node].add(c_node)
        assays_per_comp[comp].add(asy)

    # Connected components of assays
    visited: set[str] = set()
    assay_components: list[list[str]] = []
    for asy in assays:
        start = f"A:{asy}"
        if start in visited:
            continue
        q: deque[str] = deque([start])
        visited.add(start)
        comp_assays: list[str] = []
        while q:
            curr = q.popleft()
            if curr.startswith("A:"):
                comp_assays.append(curr[2:])
            for nxt in adj[curr]:
                if nxt not in visited:
                    visited.add(nxt)
                    q.append(nxt)
        assay_components.append(sorted(comp_assays))

    rank = int(np.linalg.matrix_rank(x_mat))
    null_dim = n_cols - rank
    # Recall: in each connected component, sum(theta) - sum(b) has 1 gauge degree of freedom -> null_dim == len(components)!
    shared_refs = sorted([c for c, asys in assays_per_comp.items() if len(asys) >= 2])

    estimable_contrasts: list[tuple[str, str]] = []
    unidentifiable_contrasts: list[tuple[str, str]] = []
    comp_of_assay = {a: comp_id for comp_id, group in enumerate(assay_components) for a in group}
    for i, a1 in enumerate(assays):
        for a2 in assays[i + 1 :]:
            if comp_of_assay[a1] == comp_of_assay[a2]:
                estimable_contrasts.append((a1, a2))
            else:
                unidentifiable_contrasts.append((a1, a2))

    # Minimum-norm least-squares fit gives identifiable within-component contrasts b_{a1} - b_{a2}
    theta_b_hat, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    b_hat = theta_b_hat[len(compounds) :]
    estimated_pairwise_offsets = {
        f"{a1}_minus_{a2}": round(float(b_hat[a_idx[a1]] - b_hat[a_idx[a2]]), 6)
        for a1, a2 in estimable_contrasts
    }

    return {
        "algorithm": "ASSAY_CONNECTIVITY_CERTIFICATE",
        "n_observations": n_obs,
        "n_compounds": len(compounds),
        "n_assays": len(assays),
        "connected_component_count": len(assay_components),
        "assay_components": assay_components,
        "shared_reference_compounds": shared_refs,
        "design_matrix_rank": rank,
        "null_space_dimension": null_dim,
        "estimable_contrast_count": len(estimable_contrasts),
        "unidentifiable_contrast_count": len(unidentifiable_contrasts),
        "estimable_contrasts": [list(p) for p in estimable_contrasts],
        "unidentifiable_contrasts": [list(p) for p in unidentifiable_contrasts],
        "estimated_identifiable_assay_offsets": estimated_pairwise_offsets,
        "globally_connected": len(assay_components) == 1,
        "applicable_rules": [] if len(assay_components) == 1 else ["SEP-071"],
    }
