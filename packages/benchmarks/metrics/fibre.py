"""Observational Fibre Identifiability & Modulus-of-Continuity Auditor.

Directly inspired by enter.grok.me/emergence ('Observation fibres, from Landmark I'):
  'A target property is identifiable from an observation exactly when it is constant on every
   observational fibre: equal observations force equal values. Equivalently, the property
   factors through the observation map. A modulus of continuity would turn that exact
   criterion into stable reconstruction.'

In computational drug chemistry, an observation map Phi(x) might be:
  - a 2D chirality-blind fingerprint (colliding R/S stereoisomers onto the same fibre),
  - a single-frame static co-folded ipTM score (colliding strong binders and clashing decoys), or
  - a coarse pharmacophore descriptor vector.
This auditor measures exact fibre impurity (activity cliffs on identical observations) and
computes the empirical modulus of continuity omega(delta) = sup { |y_i - y_j| : d_O(Phi_i, Phi_j) <= delta }.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class FibreAuditReport:
    n_samples: int
    n_distinct_exact_fibres: int
    colliding_fibre_count: int
    identifiable_within_tolerance: bool
    tolerance: float
    max_exact_fibre_spread: float
    worst_collision_pair: tuple[str, str] | None
    modulus_of_continuity_curve: list[dict[str, float]]


class ObservationalFibreAuditor:
    """Audits whether target molecular property `y` factors cleanly through observation vectors `Phi`."""

    def audit(
        self,
        sample_ids: list[str],
        observations: np.ndarray,
        target_values: list[float],
        tolerance: float = 0.30,
        delta_grid: tuple[float, ...] = (0.0, 0.05, 0.15, 0.30, 0.50),
    ) -> FibreAuditReport:
        n = len(sample_ids)
        if n < 2 or observations.shape[0] != n or len(target_values) != n:
            raise EpistemicInvariantError("Mismatched or <2 samples in ObservationalFibreAuditor.audit().")
        obs = np.asarray(observations, dtype=float)
        if obs.ndim == 1:
            obs = obs[:, None]
        y = np.asarray(target_values, dtype=float)

        # Pairwise L2 distance in observation space (normalized by sqrt(dim) if multi-dimensional)
        scale = max(np.sqrt(float(obs.shape[1])), 1.0)
        d_obs = np.linalg.norm(obs[:, None, :] - obs[None, :, :], axis=-1) / scale
        d_y = np.abs(y[:, None] - y[None, :])

        # Group exact fibres (d_obs <= 1e-9)
        assigned: set[int] = set()
        fibres: list[list[int]] = []
        for i in range(n):
            if i in assigned:
                continue
            members = [j for j in range(n) if d_obs[i, j] <= 1e-9]
            for m in members:
                assigned.add(m)
            fibres.append(members)

        colliding = [f for f in fibres if len(f) > 1]
        max_exact_spread = 0.0
        worst_pair: tuple[str, str] | None = None

        for f in colliding:
            for a_idx in f:
                for b_idx in f:
                    if a_idx < b_idx:
                        spread = float(abs(y[a_idx] - y[b_idx]))
                        if spread > max_exact_spread:
                            max_exact_spread = spread
                            worst_pair = (sample_ids[a_idx], sample_ids[b_idx])

        # Empirical modulus of continuity omega(delta)
        upper_i, upper_j = np.triu_indices(n, k=1)
        pair_d_obs = d_obs[upper_i, upper_j]
        pair_d_y = d_y[upper_i, upper_j]

        curve: list[dict[str, float]] = []
        for delta in delta_grid:
            mask = pair_d_obs <= (delta + 1e-9)
            omega = float(np.max(pair_d_y[mask])) if np.any(mask) else 0.0
            pair_frac = float(np.mean(mask))
            curve.append(
                {
                    "delta": round(float(delta), 4),
                    "omega_sup_dy": round(omega, 4),
                    "covered_pair_fraction": round(pair_frac, 4),
                }
            )

        return FibreAuditReport(
            n_samples=n,
            n_distinct_exact_fibres=len(fibres),
            colliding_fibre_count=len(colliding),
            identifiable_within_tolerance=(max_exact_spread <= tolerance),
            tolerance=tolerance,
            max_exact_fibre_spread=round(max_exact_spread, 4),
            worst_collision_pair=worst_pair,
            modulus_of_continuity_curve=curve,
        )
