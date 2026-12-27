"""Exact 2^n Sign-Flip Enumeration vs Seeded Monte Carlo Permutation Testing (Section 13.4)."""
from __future__ import annotations

import itertools
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def paired_sign_flip_test(
    paired_differences: list[float],
    alternative: str = "two-sided",  # "two-sided" | "greater" | "less"
    exchangeability_unit: str = "target",
    exact_max_n: int = 16,
    n_monte_carlo: int = 10000,
    seed: int = 42,
) -> dict[str, object]:
    """Enumerate all 2^n sign assignments exactly when n <= exact_max_n (e.g. 2^8 = 256 for 8 targets)."""
    diffs = np.asarray(paired_differences, dtype=float)
    n = int(diffs.size)
    if n < 2 or not np.isfinite(diffs).all():
        raise EpistemicInvariantError("paired_sign_flip_test requires >= 2 finite paired differences.")
    if alternative not in ("two-sided", "greater", "less"):
        raise EpistemicInvariantError(f"Unsupported alternative: {alternative!r}")

    obs_mean = float(np.mean(diffs))

    if n <= exact_max_n:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=float)
        null_means = (signs @ diffs) / float(n)
        total_assign = int(signs.shape[0])
        if alternative == "two-sided":
            extreme = int(np.sum(np.abs(null_means) >= (abs(obs_mean) - 1e-12)))
        elif alternative == "greater":
            extreme = int(np.sum(null_means >= (obs_mean - 1e-12)))
        else:
            extreme = int(np.sum(null_means <= (obs_mean + 1e-12)))
        p_val = extreme / float(total_assign)
        return {
            "permutation_method": "exact_sign_flip",
            "exchangeability_unit": exchangeability_unit,
            "n_units": n,
            "possible_assignments": total_assign,
            "alternative": alternative,
            "observed_mean_difference": round(obs_mean, 6),
            "extreme_assignments": extreme,
            "p_value": round(p_val, 8),
        }

    rng = np.random.default_rng(seed)
    signs_mc = rng.choice((-1.0, 1.0), size=(n_monte_carlo, n))
    null_means_mc = (signs_mc @ diffs) / float(n)
    if alternative == "two-sided":
        extreme_mc = int(np.sum(np.abs(null_means_mc) >= (abs(obs_mean) - 1e-12)))
    elif alternative == "greater":
        extreme_mc = int(np.sum(null_means_mc >= (obs_mean - 1e-12)))
    else:
        extreme_mc = int(np.sum(null_means_mc <= (obs_mean + 1e-12)))
    p_val_mc = (1 + extreme_mc) / float(n_monte_carlo + 1)
    return {
        "permutation_method": "monte_carlo_sign_flip",
        "exchangeability_unit": exchangeability_unit,
        "n_units": n,
        "possible_assignments": 2**n,
        "sampled_assignments": n_monte_carlo,
        "seed": seed,
        "alternative": alternative,
        "observed_mean_difference": round(obs_mean, 6),
        "p_value": round(p_val_mc, 8),
    }
