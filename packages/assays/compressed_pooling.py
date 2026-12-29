"""`NEW-07` (`ALG-POOL-LP-1`) — Fractional-Cover LP & Integer MILP Multiplexed Assay Pooling Designer
(`Math01-C`, `Math01-B`, `Oai380-A`).

Designs multiplexed AS-MS or pooled chemical screens over d compounds with maximum per-pool capacity k:
- Certifies the `Math01-C` fractional covering LP lower bound d / k and cyclic tight-frame schedule (<= d pools).
- Solves the integer covering MIP (`Oai380-A`) on candidate pool families to report exact integrality gap.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy.optimize import LinearConstraint, linprog, milp

from entermol.core.schemas.lifted import EpistemicInvariantError


def design_fractional_and_integer_assay_pools(
    n_compounds_d: int,
    max_pool_capacity_k: int,
    candidate_pools: list[list[int]] | None = None,
) -> dict[str, object]:
    """Compute fractional LP covering optimum, integer pool minimum, integrality gap, and cyclic tight-frame pools."""
    if isinstance(n_compounds_d, bool) or isinstance(max_pool_capacity_k, bool):
        raise EpistemicInvariantError("n_compounds_d and max_pool_capacity_k must be positive integers.")
    if n_compounds_d < 2 or max_pool_capacity_k < 1 or max_pool_capacity_k > n_compounds_d:
        raise EpistemicInvariantError("Require 1 <= max_pool_capacity_k <= n_compounds_d with n_compounds_d >= 2.")

    d = n_compounds_d
    k = max_pool_capacity_k
    theoretical_lp_floor = d / float(k)
    branch_ceil_floor = int(math.ceil(theoretical_lp_floor))

    if candidate_pools is not None:
        pools = [sorted(set(int(i) for i in p)) for p in candidate_pools]
        if not pools or any(len(p) == 0 or len(p) > k or any(i < 0 or i >= d for i in p) for p in pools):
            raise EpistemicInvariantError("Invalid candidate_pools for (d, k).")
    elif math.comb(d, k) <= 250:
        pools = [list(c) for c in itertools.combinations(range(d), k)]
    else:
        # Cyclic contiguous blocks + stride shifts guaranteeing full symmetric coverage in <= 2d pools
        pools = []
        seen: set[tuple[int, ...]] = set()
        # Partition cover of ceil(d/k) blocks + d cyclic tight-frame blocks
        for start in range(0, d, k):
            blk = tuple(sorted((start + offset) % d for offset in range(k)))
            if blk not in seen:
                seen.add(blk)
                pools.append(list(blk))
        for shift in range(d):
            blk = tuple(sorted((shift + offset) % d for offset in range(k)))
            if blk not in seen:
                seen.add(blk)
                pools.append(list(blk))

    m_pools = len(pools)
    inc = np.zeros((d, m_pools), dtype=np.float64)
    for j, p in enumerate(pools):
        for comp_i in p:
            inc[comp_i, j] = 1.0

    if np.any(np.sum(inc, axis=1) == 0.0):
        raise EpistemicInvariantError("Candidate pools do not cover every compound in 0..d-1.")

    c_obj = np.ones(m_pools, dtype=np.float64)
    lp_res = linprog(c_obj, A_ub=-inc, b_ub=-np.ones(d, dtype=np.float64), bounds=(0.0, None), method="highs")
    if not lp_res.success:
        raise EpistemicInvariantError("Fractional-cover LP failed to converge.")
    lp_val = float(lp_res.fun)

    constraint = LinearConstraint(inc, lb=np.ones(d, dtype=np.float64), ub=np.full(d, np.inf, dtype=np.float64))
    mip_res = milp(c=c_obj, integrality=np.ones(m_pools, dtype=int), constraints=constraint)
    if not mip_res.success:
        raise EpistemicInvariantError("Integer pool-covering MILP failed to converge.")
    mip_val = int(round(float(mip_res.fun)))
    selected_idx = [j for j, val in enumerate(mip_res.x) if val > 0.5]

    # Cyclic tight-frame uniform-weight design of size d (or d/gcd(d,k) blocks): each compound appears in k/gcd pools!
    g = math.gcd(d, k)
    cyclic_blocks: list[list[int]] = []
    if g == 1:
        for s in range(d):
            cyclic_blocks.append([int((s + r) % d) for r in range(k)])
        tight_weight = 1.0 / float(k)
    else:
        for b_idx in range(d // k if d % k == 0 else d):
            if d % k == 0:
                cyclic_blocks.append(list(range(b_idx * k, (b_idx + 1) * k)))
            else:
                cyclic_blocks.append([int((b_idx + r) % d) for r in range(k)])
        tight_weight = 1.0 if (d % k == 0) else (1.0 / float(k))

    return {
        "algorithm_id": "ALG-POOL-LP-1",
        "n_compounds_d": d,
        "max_pool_capacity_k": k,
        "theoretical_fractional_lp_lower_bound": theoretical_lp_floor,
        "universal_branch_count_floor": branch_ceil_floor,
        "evaluated_pool_family_size": m_pools,
        "fractional_lp_optimum": lp_val,
        "integer_mip_minimum_pools": mip_val,
        "integrality_gap": float(mip_val) - lp_val,
        "selected_integer_pools": [pools[j] for j in selected_idx],
        "cyclic_tight_frame_pool_count": len(cyclic_blocks),
        "cyclic_tight_frame_weight": tight_weight,
        "source_sheets": ["Math01-C", "Math01-B", "Oai380-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }
