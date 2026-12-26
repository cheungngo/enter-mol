"""Seeded paired bootstrap confidence intervals and survivorship-bias denominator guard."""
from __future__ import annotations

import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def paired_bootstrap_delta(
    model_a_scores: list[float],
    model_b_scores: list[float],
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired mean delta (A - B) and 95% non-parametric bootstrap confidence interval."""
    a = np.asarray(model_a_scores, dtype=float)
    b = np.asarray(model_b_scores, dtype=float)
    if a.shape != b.shape or a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise EpistemicInvariantError("paired_bootstrap_delta requires matched finite arrays of length >= 2.")
    rng = np.random.default_rng(seed)
    diffs = a - b
    n = diffs.size
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [0.025, 0.975])
    # Two-sided sign-flip p-value approximation
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, n))
    null_means = (diffs[None, :] * signs).mean(axis=1)
    obs = float(diffs.mean())
    p_val = float((1 + np.sum(np.abs(null_means) >= abs(obs))) / (n_resamples + 1))
    return {
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "mean_delta_a_minus_b": round(obs, 5),
        "ci95_lower": round(float(ci_low), 5),
        "ci95_upper": round(float(ci_high), 5),
        "paired_permutation_pvalue": round(p_val, 5),
    }


def audit_benchmark_denominator(
    total_manifest_targets: int,
    succeeded_poses: int,
    passing_accuracy_and_validity: int,
) -> dict[str, object]:
    """Prevent survivorship bias when models crash or timeout on large complexes.

    Reports both conditional pass rate (among succeeded runs) and true end-to-end denominator pass rate.
    """
    if total_manifest_targets <= 0 or succeeded_poses < 0 or passing_accuracy_and_validity < 0:
        raise EpistemicInvariantError("Invalid counts in audit_benchmark_denominator.")
    if succeeded_poses > total_manifest_targets or passing_accuracy_and_validity > succeeded_poses:
        raise EpistemicInvariantError("Subset counts exceed total_manifest_targets.")
    failed = total_manifest_targets - succeeded_poses
    true_rate = passing_accuracy_and_validity / total_manifest_targets
    cond_rate = (passing_accuracy_and_validity / succeeded_poses) if succeeded_poses > 0 else 0.0
    return {
        "total_manifest_targets": total_manifest_targets,
        "succeeded_poses": succeeded_poses,
        "failed_or_timed_out": failed,
        "true_end_to_end_pass_rate": round(true_rate, 4),
        "conditional_pass_rate_inflated": round(cond_rate, 4),
        "survivorship_inflation_delta": round(cond_rate - true_rate, 4),
    }
