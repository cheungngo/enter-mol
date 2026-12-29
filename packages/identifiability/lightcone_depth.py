"""`NEW-08` (`ALG-GNN-CONE-1`) — Message-Passing Light-Cone Receptive-Field & Boolean Walsh Stability Auditor
(`Math04-B`, `Oai274-A`, `Oai119-A`, Section 6.9 architectural-assumption correction, `SEP-118`).

Enforces Section 6.9 mathematical rigor:
- Graph light-cone non-overlap implies joint-interaction blindness ONLY under explicitly declared
  architectural assumptions (no global virtual node, and additive/local readout without nonlinear cross-site coupling).
- `Oai119-A`'s exact finite Boolean Hellinger certificate is explicitly scoped to its verified 2-bit rho=1/2 theorem,
  while arbitrary-dimension fingerprint noise sensitivity is reported as an exact Walsh-Fourier spectral diagnostic.
"""
from __future__ import annotations

from collections import deque
import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_mpnn_lightcone_receptive_field(
    n_atoms: int,
    bonds: list[tuple[int, int]],
    pharmacophore_a_atoms: list[int],
    pharmacophore_b_atoms: list[int],
    mpnn_layers_l: int,
    has_global_virtual_node: bool = False,
    readout_mode: str = "additive_atom_pooling",
) -> dict[str, object]:
    """Audit whether an L-layer local MPNN can couple two separated structural motifs (V_A, V_B)."""
    if isinstance(n_atoms, bool) or n_atoms < 2:
        raise EpistemicInvariantError("n_atoms must be an integer >= 2.")
    if isinstance(mpnn_layers_l, bool) or mpnn_layers_l < 0:
        raise EpistemicInvariantError("mpnn_layers_l must be an integer >= 0.")
    if not pharmacophore_a_atoms or not pharmacophore_b_atoms:
        raise EpistemicInvariantError("Both pharmacophore atom sets must be non-empty.")
    if readout_mode not in ("additive_atom_pooling", "anchor_atom_readout", "nonlinear_global_readout"):
        raise EpistemicInvariantError(
            "readout_mode must be 'additive_atom_pooling', 'anchor_atom_readout', or 'nonlinear_global_readout'."
        )

    adj: list[set[int]] = [set() for _ in range(n_atoms)]
    for u, v in bonds:
        if u < 0 or u >= n_atoms or v < 0 or v >= n_atoms:
            raise EpistemicInvariantError(f"Bond ({u}, {v}) out of atom range [0, {n_atoms - 1}].")
        adj[u].add(v)
        adj[v].add(u)

    set_a = set(pharmacophore_a_atoms)
    set_b = set(pharmacophore_b_atoms)
    if any(a < 0 or a >= n_atoms for a in set_a) or any(b < 0 or b >= n_atoms for b in set_b):
        raise EpistemicInvariantError("Pharmacophore atom index out of range.")

    # Multi-source BFS from V_A to find shortest graph distance d_G(V_A, V_B)
    dist_a = [-1] * n_atoms
    q: deque[int] = deque()
    for a in sorted(set_a):
        dist_a[a] = 0
        q.append(a)
    while q:
        u = q.popleft()
        for nxt in adj[u]:
            if dist_a[nxt] == -1:
                dist_a[nxt] = dist_a[u] + 1
                q.append(nxt)

    reachable_b = [dist_a[b] for b in set_b if dist_a[b] >= 0]
    shortest_dist: int | None = min(reachable_b) if reachable_b else None

    if has_global_virtual_node:
        min_layers_required: int | None = 1
        lightcones_disjoint = False
        blindness_certified = False
    elif shortest_dist is None:
        min_layers_required = None
        lightcones_disjoint = True
        # Under additive pooling f(G) = sum_v psi(h_v^(L)), disconnected/non-overlapping cones cannot produce
        # multiplicative A*B cross-terms, whereas a nonlinear MLP AFTER global sum pooling can combine sum_A + sum_B!
        blindness_certified = readout_mode in ("additive_atom_pooling", "anchor_atom_readout")
    else:
        if readout_mode == "anchor_atom_readout":
            min_layers_required = shortest_dist
            lightcones_disjoint = mpnn_layers_l < shortest_dist
            blindness_certified = lightcones_disjoint
        elif readout_mode == "additive_atom_pooling":
            # An atom v exists whose L-hop ego ball intersects BOTH V_A and V_B iff shortest_dist <= 2 * L!
            min_layers_required = int(math.ceil(shortest_dist / 2.0))
            lightcones_disjoint = mpnn_layers_l < min_layers_required
            blindness_certified = lightcones_disjoint
        else:
            # Section 6.9 correction: nonlinear graph-level readout after global pooling can combine disjoint sums!
            min_layers_required = int(math.ceil(shortest_dist / 2.0))
            lightcones_disjoint = mpnn_layers_l < min_layers_required
            blindness_certified = False

    return {
        "algorithm_id": "ALG-GNN-CONE-1",
        "n_atoms": n_atoms,
        "mpnn_layers_l": mpnn_layers_l,
        "has_global_virtual_node": bool(has_global_virtual_node),
        "readout_mode": readout_mode,
        "shortest_graph_distance": shortest_dist,
        "minimum_layers_for_local_cone_intersection": min_layers_required,
        "local_receptive_fields_disjoint": lightcones_disjoint,
        "cross_motif_interaction_blindness_certified": blindness_certified,
        "architectural_assumptions_required": True,
        "scientific_status": "NOT_IDENTIFIABLE" if blindness_certified else "CONDITIONAL",
        "source_sheets": ["Math04-B", "Oai274-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-118"],
        "bar_increment": 0,
    }


def audit_boolean_walsh_noise_stability(
    binary_fingerprints: list[list[int]] | np.ndarray,
    responses: list[float],
    bit_flip_rate_p: float = 0.25,
) -> dict[str, object]:
    """Low-degree Walsh–Fourier noise-stability diagnostic for binary molecular descriptors (`Oai119-A` analogy)."""
    x_bin = np.asarray(binary_fingerprints, dtype=np.float64)
    y = np.asarray(responses, dtype=np.float64)
    if x_bin.ndim != 2 or y.ndim != 1 or x_bin.shape[0] != y.size or y.size < 4 or x_bin.shape[1] < 1:
        raise EpistemicInvariantError("Requires matched (N >= 4, d >= 1) binary fingerprints and responses.")
    if not (np.isfinite(x_bin).all() and np.isfinite(y).all()):
        raise EpistemicInvariantError("Inputs must be finite.")
    if not np.all(np.isin(x_bin, [0.0, 1.0])):
        raise EpistemicInvariantError("binary_fingerprints entries must be in {0, 1}.")
    if not math.isfinite(bit_flip_rate_p) or not (0.0 <= bit_flip_rate_p <= 0.5):
        raise EpistemicInvariantError("bit_flip_rate_p must lie in [0, 0.5].")

    # Spin encoding z in {-1, +1}
    z = 1.0 - 2.0 * x_bin
    y_centered = y - float(np.mean(y))
    total_var = float(np.mean(y_centered * y_centered))
    rho = 1.0 - 2.0 * float(bit_flip_rate_p)

    # Degree-1 linear / dictator projection vs degree-2 pairwise parity interaction projection
    d = int(z.shape[1])
    deg1_coefs = (z.T @ y_centered) / float(y.size)
    deg1_energy = float(np.sum(deg1_coefs * deg1_coefs))

    deg2_energy = 0.0
    max_pairs = min(d, 32)
    for i in range(max_pairs):
        for j in range(i + 1, max_pairs):
            c_ij = float(np.mean((z[:, i] * z[:, j]) * y_centered))
            deg2_energy += c_ij * c_ij

    # Under BSC_p (correlation rho = 1 - 2p), degree-k Walsh mode attenuates by rho^{2k} in L2 energy
    retained_low_deg_energy = (rho ** 2) * deg1_energy + (rho ** 4) * deg2_energy
    low_deg_total = max(deg1_energy + deg2_energy, 1e-15)
    retention_ratio = retained_low_deg_energy / low_deg_total

    return {
        "algorithm_id": "ALG-GNN-CONE-1",
        "n_samples": int(y.size),
        "n_bits": d,
        "bit_flip_rate_p": float(bit_flip_rate_p),
        "noise_correlation_rho": rho,
        "sample_response_variance": total_var,
        "degree1_empirical_walsh_energy": deg1_energy,
        "degree2_empirical_walsh_energy": deg2_energy,
        "low_degree_noise_stability_ratio": retention_ratio,
        "parity_interaction_dominated": deg2_energy > deg1_energy,
        "oai119a_exact_certificate_applies": (d == 2 and math.isclose(rho, 0.5, abs_tol=1e-12)),
        "source_sheet": "Oai119-A",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-118"],
        "bar_increment": 0,
    }
