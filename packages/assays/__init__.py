"""M07 (`enter_assay`) — 12 Distinct Endpoints, Assay Host Alignment (AHA),
Coercivity- & Target-Conditioned Bipartite Assay Connectivity Certificate (`ALG-ASSAY-CONN-2`, `UPG-08`, `UPG-23`),
and `Coeff-Supply-A` Minimal Hitting-Set Reference-Compound Anchor Designer (`SEP-071`, `SEP-108`, `SEP-123`).
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
import itertools
import math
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
    assay_class: str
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
    noise_radius: float = 0.0,
    contrast_target_tolerance: float | None = None,
) -> dict[str, object]:
    """Section 8 & Λ7 (`ALG-ASSAY-CONN-2`, `UPG-08`, `UPG-23`) Assay Connectivity & Target-Specific Coercivity Certificate.

    Reports bipartite components, smallest positive singular value sigma_min^+(X) (`Math05-B`, `Oai282-C`),
    AND per-contrast target-specific conditioning ||c_{a1,a2}^T X^+||_2 (`UPG-23`, `SEP-123`) so well-conditioned
    sub-contrasts are distinguished from weakly bridged contrasts.
    """
    if len(measurements) < 2:
        raise EpistemicInvariantError("compute_assay_connectivity_certificate requires >= 2 measurements.")
    if not math.isfinite(noise_radius) or noise_radius < 0.0:
        raise EpistemicInvariantError("noise_radius must be finite and >= 0.")
    if contrast_target_tolerance is not None and (not math.isfinite(contrast_target_tolerance) or contrast_target_tolerance <= 0.0):
        raise EpistemicInvariantError("contrast_target_tolerance must be finite and > 0 when provided.")

    compounds = sorted({c for c, _, _ in measurements})
    assays = sorted({a for _, a, _ in measurements})
    c_idx = {c: i for i, c in enumerate(compounds)}
    a_idx = {a: j for j, a in enumerate(assays)}

    n_obs = len(measurements)
    n_cols = len(compounds) + len(assays)
    x_mat = np.zeros((n_obs, n_cols), dtype=np.float64)
    y_vec = np.zeros(n_obs, dtype=np.float64)
    adj: dict[str, set[str]] = defaultdict(set)
    assays_per_comp: dict[str, set[str]] = defaultdict(set)

    for row_i, (comp, asy, val) in enumerate(measurements):
        fv = float(val)
        if not math.isfinite(fv):
            raise EpistemicInvariantError("Non-finite measurement in compute_assay_connectivity_certificate.")
        x_mat[row_i, c_idx[comp]] = 1.0
        x_mat[row_i, len(compounds) + a_idx[asy]] = 1.0
        y_vec[row_i] = fv
        c_node = f"C:{comp}"
        a_node = f"A:{asy}"
        adj[c_node].add(a_node)
        adj[a_node].add(c_node)
        assays_per_comp[comp].add(asy)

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

    svals = np.linalg.svd(x_mat, compute_uv=False)
    tol = 1e-10 * float(svals[0]) if float(svals[0]) > 0.0 else 1e-12
    pos_svals = svals[svals > tol]
    rank = int(pos_svals.size)
    null_dim = n_cols - rank
    sigma_min_pos = float(pos_svals[-1]) if pos_svals.size > 0 else 0.0
    x_pinv = np.linalg.pinv(x_mat, rcond=1e-10)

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

    theta_b_hat = x_pinv @ y_vec
    b_hat = theta_b_hat[len(compounds) :]
    estimated_pairwise_offsets: dict[str, float] = {}
    contrast_conditioning: dict[str, dict[str, object]] = {}

    for a1, a2 in estimable_contrasts:
        key = f"{a1}_minus_{a2}"
        estimated_pairwise_offsets[key] = float(b_hat[a_idx[a1]] - b_hat[a_idx[a2]])
        c_vec = np.zeros(n_cols, dtype=np.float64)
        c_vec[len(compounds) + a_idx[a1]] = 1.0
        c_vec[len(compounds) + a_idx[a2]] = -1.0
        amp = float(np.linalg.norm(c_vec @ x_pinv, ord=2))
        rad = noise_radius * amp
        stable = (rad <= contrast_target_tolerance) if contrast_target_tolerance is not None else None
        contrast_conditioning[key] = {
            "noise_amplification_constant": amp,
            "minimax_recovery_radius": rad,
            "stably_recoverable": stable,
        }

    rules: list[str] = []
    if len(assay_components) > 1:
        rules.append("SEP-071")
    if contrast_conditioning:
        rules.extend(["SEP-108", "SEP-123"])

    return {
        "algorithm": "ASSAY_CONNECTIVITY_CERTIFICATE",
        "algorithm_id": "ALG-ASSAY-CONN-2",
        "n_observations": n_obs,
        "n_compounds": len(compounds),
        "n_assays": len(assays),
        "connected_component_count": len(assay_components),
        "assay_components": assay_components,
        "shared_reference_compounds": shared_refs,
        "design_matrix_rank": rank,
        "null_space_dimension": null_dim,
        "smallest_positive_singular_value": sigma_min_pos,
        "estimable_contrast_count": len(estimable_contrasts),
        "unidentifiable_contrast_count": len(unidentifiable_contrasts),
        "estimable_contrasts": [list(p) for p in estimable_contrasts],
        "unidentifiable_contrasts": [list(p) for p in unidentifiable_contrasts],
        "estimated_identifiable_assay_offsets": estimated_pairwise_offsets,
        "contrast_target_conditioning": contrast_conditioning,
        "globally_connected": len(assay_components) == 1,
        "applicable_rules": rules,
    }


def design_minimal_assay_anchor_bridges(
    measurements: list[tuple[str, str, float]],
    candidate_compound_assay_tests: list[tuple[str, set[str], float]],
) -> dict[str, object]:
    """`Coeff-Supply-A` (`cs:thm:supply`): Minimum-cost hitting-set reference-compound bridge designer
    connecting disconnected assay components.

    Each candidate is `(compound_id, compatible_assays_set, cost)` specifying which assays that anchor
    standard can be tested across in a bridging run.
    """
    base = compute_assay_connectivity_certificate(measurements)
    comps: list[list[str]] = list(base["assay_components"])  # type: ignore[arg-type]
    k_comps = len(comps)
    if k_comps <= 1:
        return {
            "algorithm_id": "ALG-ASSAY-CONN-2",
            "already_globally_connected": True,
            "selected_anchor_compounds": [],
            "total_bridge_cost": 0.0,
            "scientific_status": "VERIFIED",
            "source_sheet": "Coeff-Supply-A",
            "bar_increment": 0,
        }

    comp_of = {a: idx for idx, grp in enumerate(comps) for a in grp}
    cand_comp_sets: list[tuple[str, set[int], float]] = []
    for cid, asys, cost in candidate_compound_assay_tests:
        if cost < 0.0 or not math.isfinite(cost):
            raise EpistemicInvariantError(f"Invalid cost on candidate anchor {cid!r}.")
        touched = {comp_of[a] for a in asys if a in comp_of}
        if len(touched) >= 2:
            cand_comp_sets.append((cid, touched, float(cost)))

    def _connects_all(chosen_sets: list[set[int]]) -> bool:
        parent = list(range(k_comps))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for s in chosen_sets:
            it = sorted(s)
            r0 = _find(it[0])
            for other in it[1:]:
                parent[_find(other)] = r0
        roots = {_find(i) for i in range(k_comps)}
        return len(roots) == 1

    if not _connects_all([s for _, s, _ in cand_comp_sets]):
        return {
            "algorithm_id": "ALG-ASSAY-CONN-2",
            "already_globally_connected": False,
            "selected_anchor_compounds": None,
            "total_bridge_cost": None,
            "scientific_status": "NOT_IDENTIFIABLE",
            "obstruction": "CANDIDATE_ANCHORS_CANNOT_SPAN_ASSAY_COMPONENTS",
            "source_sheet": "Coeff-Supply-A",
            "applicable_rules": ["SEP-071", "SEP-108", "SEP-124"],
            "bar_increment": 0,
        }

    m = len(cand_comp_sets)
    if m <= 16:
        best_cost = math.inf
        best_ids: list[str] = []
        for r in range(1, m + 1):
            for comb in itertools.combinations(range(m), r):
                c_sum = sum(cand_comp_sets[i][2] for i in comb)
                if c_sum < best_cost - 1e-12 and _connects_all([cand_comp_sets[i][1] for i in comb]):
                    best_cost = c_sum
                    best_ids = [cand_comp_sets[i][0] for i in comb]
        exact = True
    else:
        # Greedy hypergraph component-merging heuristic
        parent = list(range(k_comps))

        def _find_g(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        best_ids = []
        best_cost = 0.0
        used: set[int] = set()
        while len({_find_g(i) for i in range(k_comps)}) > 1:
            best_idx = -1
            best_ratio = -1.0
            for idx, (_, touched, cost) in enumerate(cand_comp_sets):
                if idx in used:
                    continue
                distinct_roots = {_find_g(c_i) for c_i in touched}
                merges = len(distinct_roots) - 1
                if merges > 0:
                    ratio = merges / max(cost, 1e-9)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_idx = idx
            used.add(best_idx)
            cid, touched, cost = cand_comp_sets[best_idx]
            best_ids.append(cid)
            best_cost += cost
            roots_l = sorted({_find_g(c_i) for c_i in touched})
            for r_o in roots_l[1:]:
                parent[r_o] = roots_l[0]
        exact = False

    return {
        "algorithm_id": "ALG-ASSAY-CONN-2",
        "already_globally_connected": False,
        "selected_anchor_compounds": best_ids,
        "total_bridge_cost": best_cost,
        "exact_minimum_certified": exact,
        "scientific_status": "VERIFIED" if exact else "CONDITIONAL",
        "source_sheet": "Coeff-Supply-A",
        "applicable_rules": ["SEP-071", "SEP-108"],
        "bar_increment": 0,
    }
