"""Multiscale & Quantile Modulus of Continuity omega_{phi, q}(delta) (Section 5.4, SEP-046)."""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError, Lifted, MissingReason


def compute_quantile_modulus_curve(
    record_ids: list[str],
    observations: np.ndarray,
    targets: list[float],
    delta_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    exhaustive: bool = True,
    max_sampled_pairs: int = 5000,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Compute median, q90, q95, and supremum |y_i - y_j| conditioned on d(phi_i, phi_j) <= delta."""
    n = len(record_ids)
    if n < 2 or len(targets) != n or observations.shape[0] != n:
        raise EpistemicInvariantError("Mismatched or <2 observations in compute_quantile_modulus_curve.")

    obs = np.asarray(observations, dtype=float)
    if obs.ndim == 1:
        obs = obs[:, None]
    y = np.asarray(targets, dtype=float)
    if not (np.isfinite(obs).all() and np.isfinite(y).all()):
        raise EpistemicInvariantError("Non-finite values in compute_quantile_modulus_curve.")

    ui, uj = np.triu_indices(n, k=1)
    rng = np.random.default_rng(seed)
    approx = not exhaustive
    if not exhaustive and len(ui) > max_sampled_pairs:
        idx = rng.choice(len(ui), size=max_sampled_pairs, replace=False)
        ui, uj = ui[idx], uj[idx]

    scale = max(math.sqrt(float(obs.shape[1])), 1.0)
    dists = np.linalg.norm(obs[ui] - obs[uj], axis=-1) / scale
    diffs = np.abs(y[ui] - y[uj])

    rows: list[dict[str, object]] = []
    for delta in sorted(delta_grid):
        mask = dists <= (delta + 1e-12)
        sub = diffs[mask]
        k = int(sub.size)
        if k == 0:
            miss = Lifted.missing(MissingReason.EMPTY_NEIGHBOURHOOD, f"Zero pairs within delta <= {delta}").to_dict()
            rows.append(
                {
                    "delta": round(float(delta), 6),
                    "pair_count": 0,
                    "median_disagreement": miss,
                    "q90_disagreement": miss,
                    "q95_disagreement": miss,
                    "max_disagreement": miss,
                    "q90_ci95": None,
                    "approximation_status": "EMPTY_NEIGHBOURHOOD",
                    "exact_impossibility_certificate": False,
                }
            )
            continue

        q50, q90, q95 = np.quantile(sub, [0.50, 0.90, 0.95])
        sup_val = float(np.max(sub))
        if k >= 4 and n_bootstrap > 0:
            b_idx = rng.integers(0, k, size=(n_bootstrap, k))
            b_q90 = np.quantile(sub[b_idx], 0.90, axis=1)
            ci = [round(float(np.quantile(b_q90, 0.025)), 6), round(float(np.quantile(b_q90, 0.975)), 6)]
        else:
            ci = None

        rows.append(
            {
                "delta": round(float(delta), 6),
                "pair_count": k,
                "median_disagreement": Lifted.of(round(float(q50), 6)).to_dict(),
                "q90_disagreement": Lifted.of(round(float(q90), 6)).to_dict(),
                "q95_disagreement": Lifted.of(round(float(q95), 6)).to_dict(),
                "max_disagreement": Lifted.of(round(sup_val, 6)).to_dict(),
                "q90_ci95": ci,
                "approximation_status": "APPROXIMATE_SAMPLED_DIAGNOSTIC" if approx else "EXACT_SAMPLE_NEIGHBOURHOOD",
                "exact_impossibility_certificate": (not approx) and (delta == 0.0) and (sup_val > 0.0),
            }
        )
    return rows
