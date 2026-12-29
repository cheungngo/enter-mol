"""`NEW-23` (`ALG-TAWA-1`) — Temporal Aliasing and Winding Ambiguity Auditor (`Em10-A`, `Em10-B`, `SEP-134`).

Audits periodic phase/angular observations z_j = exp(i * omega * t_j):
- Uniform sampling interval Delta t cannot distinguish omega' = omega + 2*pi*k / Delta t unless an
  external frequency support bound |omega| < B is independently verified.
- Absence of large observed phase jumps does NOT exclude hidden full rotations (`L7-020`, `SEP-134`).
- Supports `Em10-A` two-rate bounded-spectrum dealiasing when a secondary sampling interval Delta t_2
  and explicit spectrum bound B are supplied.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_temporal_aliasing_and_winding(
    sampling_dt: float,
    observed_phases_rad: list[float] | np.ndarray,
    declared_frequency_bound_rad_s: float | None = None,
    secondary_sampling_dt: float | None = None,
    secondary_observed_phases_rad: list[float] | np.ndarray | None = None,
    n_alias_harmonics: int = 2,
) -> dict[str, object]:
    """Audit periodic sampling adequacy, candidate alias frequency classes, and winding identifiability."""
    if not math.isfinite(sampling_dt) or sampling_dt <= 0.0:
        raise EpistemicInvariantError("sampling_dt must be finite and > 0.")
    phases = np.asarray(observed_phases_rad, dtype=np.float64)
    if phases.ndim != 1 or phases.size < 2 or not np.isfinite(phases).all():
        raise EpistemicInvariantError("observed_phases_rad must be a finite 1D sequence of length >= 2.")
    if isinstance(n_alias_harmonics, bool) or n_alias_harmonics < 1:
        raise EpistemicInvariantError("n_alias_harmonics must be an integer >= 1.")

    dt1 = float(sampling_dt)
    nyquist_limit = math.pi / dt1
    alias_spacing = (2.0 * math.pi) / dt1

    raw_inc = np.diff(phases)
    wrapped_inc = ((raw_inc + math.pi) % (2.0 * math.pi)) - math.pi
    wrapped_inc = np.where(np.isclose(wrapped_inc, -math.pi) & (raw_inc > 0.0), math.pi, wrapped_inc)
    omega_base = float(np.mean(wrapped_inc)) / dt1
    large_jump = bool(np.max(np.abs(wrapped_inc)) >= 0.75 * math.pi)

    if declared_frequency_bound_rad_s is None:
        # Unbounded frequency support -> infinite family of aliases omega_base + k * (2*pi / dt1)
        candidates = [omega_base + k * alias_spacing for k in range(-n_alias_harmonics, n_alias_harmonics + 1)]
        return {
            "algorithm_id": "ALG-TAWA-1",
            "sampling_dt": dt1,
            "nyquist_half_band_rad_s": nyquist_limit,
            "declared_frequency_bound_rad_s": None,
            "principal_frequency_estimate_rad_s": omega_base,
            "candidate_alias_frequencies_rad_s": candidates,
            "large_observed_jump": large_jump,
            "aliasing_excluded": False,
            "winding_identifiable": False,
            "depends_on_external_frequency_bound": True,
            "scientific_status": "NOT_IDENTIFIABLE",
            "source_sheets": ["Em10-A", "Em10-B"],
            "transfer_status": "ANALOGY_DECLARED",
            "applicable_rules": ["SEP-134"],
            "bar_increment": 0,
        }

    b_max = float(declared_frequency_bound_rad_s)
    if not math.isfinite(b_max) or b_max <= 0.0:
        raise EpistemicInvariantError("declared_frequency_bound_rad_s must be finite and > 0 when supplied.")

    k_max = int(math.ceil((b_max + abs(omega_base)) / alias_spacing)) + 1
    admissible_1 = [
        omega_base + k * alias_spacing
        for k in range(-k_max, k_max + 1)
        if abs(omega_base + k * alias_spacing) <= b_max + 1e-12
    ]

    # Optional Em10-A two-rate intersection dealiasing under bounded spectrum [-B, B]
    if secondary_sampling_dt is not None and secondary_observed_phases_rad is not None:
        dt2 = float(secondary_sampling_dt)
        if not math.isfinite(dt2) or dt2 <= 0.0:
            raise EpistemicInvariantError("secondary_sampling_dt must be finite and > 0.")
        p2 = np.asarray(secondary_observed_phases_rad, dtype=np.float64)
        if p2.ndim != 1 or p2.size < 2 or not np.isfinite(p2).all():
            raise EpistemicInvariantError("secondary_observed_phases_rad must be finite 1D of length >= 2.")
        raw2 = np.diff(p2)
        wrap2 = ((raw2 + math.pi) % (2.0 * math.pi)) - math.pi
        wrap2 = np.where(np.isclose(wrap2, -math.pi) & (raw2 > 0.0), math.pi, wrap2)
        omega2 = float(np.mean(wrap2)) / dt2
        space2 = (2.0 * math.pi) / dt2
        k2_max = int(math.ceil((b_max + abs(omega2)) / space2)) + 1
        admissible_2 = [omega2 + k * space2 for k in range(-k2_max, k2_max + 1)]
        tol_match = 1e-4 * max(1.0, b_max)
        candidates = [
            w1 for w1 in admissible_1 if any(abs(w1 - w2) <= tol_match for w2 in admissible_2)
        ]
    else:
        candidates = admissible_1

    unique = len(candidates) == 1
    return {
        "algorithm_id": "ALG-TAWA-1",
        "sampling_dt": dt1,
        "nyquist_half_band_rad_s": nyquist_limit,
        "declared_frequency_bound_rad_s": b_max,
        "principal_frequency_estimate_rad_s": omega_base,
        "candidate_alias_frequencies_rad_s": candidates,
        "large_observed_jump": large_jump,
        "aliasing_excluded": unique,
        "winding_identifiable": unique,
        "depends_on_external_frequency_bound": True,
        "scientific_status": "CONDITIONAL" if unique else ("CONTRADICTED" if len(candidates) == 0 else "PARTIAL"),
        "source_sheets": ["Em10-A", "Em10-B"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-134"],
        "bar_increment": 0,
    }
