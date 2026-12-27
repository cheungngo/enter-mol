"""Group-Aware Paired Bootstrap (EQ-0109), Kendall Ranking Instability (EQ-0113),
and Shared-Lineage Effective Sample Size (EQ-0114)."""
from __future__ import annotations

import math
import random
from statistics import mean
from typing import Literal

from entermol.core.schemas.lifted import EpistemicInvariantError


def grouped_paired_bootstrap(
    differences_by_group: dict[str, list[float]],
    repetitions: int = 2000,
    seed: int = 42,
    estimand: Literal["EQUAL_WEIGHT_GROUP_MEAN", "RECORD_WEIGHTED_MEAN"] = "EQUAL_WEIGHT_GROUP_MEAN",
) -> dict[str, object]:
    """Section 16.5 / EQ-0109 group-level paired bootstrap avoiding pseudo-replication across target families."""
    non_empty = {
        gid: [float(v) for v in vals]
        for gid, vals in sorted(differences_by_group.items())
        if vals
    }
    for gid, vals in non_empty.items():
        if not all(math.isfinite(v) for v in vals):
            raise EpistemicInvariantError(f"Non-finite paired error difference in group {gid!r}.")

    if len(non_empty) < 2:
        return {"status": "INSUFFICIENT_GROUPS", "group_count": len(non_empty)}

    rng = random.Random(seed)
    group_keys = list(non_empty.keys())
    g_count = len(group_keys)

    if estimand == "EQUAL_WEIGHT_GROUP_MEAN":
        group_means = [mean(non_empty[k]) for k in group_keys]
        point_est = mean(group_means)
        samples: list[float] = []
        for _ in range(repetitions):
            draw = rng.choices(group_means, k=g_count)
            samples.append(mean(draw))
    elif estimand == "RECORD_WEIGHTED_MEAN":
        all_vals = [v for k in group_keys for v in non_empty[k]]
        point_est = mean(all_vals)
        samples = []
        for _ in range(repetitions):
            drawn_keys = rng.choices(group_keys, k=g_count)
            pooled = [v for k in drawn_keys for v in non_empty[k]]
            samples.append(mean(pooled))
    else:
        raise EpistemicInvariantError(f"Unsupported estimand: {estimand!r}")

    samples.sort()
    lo_idx = min(max(int(0.025 * repetitions), 0), repetitions - 1)
    hi_idx = min(max(int(0.975 * repetitions), 0), repetitions - 1)

    return {
        "status": "OK",
        "estimate": round(point_est, 6),
        "lower": round(samples[lo_idx], 6),
        "upper": round(samples[hi_idx], 6),
        "group_count": g_count,
        "estimand": estimand,
        "seed": seed,
        "repetitions": repetitions,
    }


def kendall_ranking_instability(
    ranking_all: list[str],
    ranking_restricted: list[str],
) -> dict[str, object]:
    """EQ-0113: Delta_rank = 1 - tau(R_all, R_restricted) over shared evaluated models."""
    shared = [m for m in ranking_all if m in set(ranking_restricted)]
    n = len(shared)
    if n < 2:
        raise EpistemicInvariantError("kendall_ranking_instability requires >= 2 shared models.")

    pos_restricted = {m: idx for idx, m in enumerate(ranking_restricted)}
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            mi, mj = shared[i], shared[j]
            if pos_restricted[mi] < pos_restricted[mj]:
                concordant += 1
            elif pos_restricted[mi] > pos_restricted[mj]:
                discordant += 1
    total_pairs = n * (n - 1) // 2
    tau = (concordant - discordant) / total_pairs
    return {
        "shared_models": shared,
        "kendall_tau": round(tau, 6),
        "ranking_instability": round(1.0 - tau, 6),
        "order_changed": tau < 1.0,
    }


def effective_sample_size_shared_lineage(n_records: int, assumed_rho: float) -> float:
    """EQ-0114: Illustrative effective evidence size n_eff = n / (1 + (n - 1) * rho)."""
    if n_records < 1 or not (0.0 <= assumed_rho <= 1.0):
        raise EpistemicInvariantError("Requires n_records >= 1 and assumed_rho in [0, 1].")
    return n_records / (1.0 + (n_records - 1) * assumed_rho)
