"""`NEW-05` (`ALG-ABBA-1`) — ABBA Quartet & Thue–Morse Octet Plate/Temporal Drift Cancellation Metrology
(`Dual-Ledger-DM-Mind-Obs-A/B`, `En01-C`, Section 6.8 sign-convention correction, `SEP-116`).

Enforces explicit `contrast_direction` (`"B_MINUS_A"` or `"A_MINUS_B"`) verified independently against
a unit reference contrast so ABBA and 8-well Thue–Morse (`ABBABAAB`) agree identically in sign while
cancelling constant+linear (ABBA) and constant+linear+quadratic (Thue–Morse) plate/instrument drift!
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_drift_cancelled_contrast(
    well_measurements: list[float],
    design: str = "ABBA",
    contrast_direction: str = "B_MINUS_A",
) -> dict[str, object]:
    """Evaluate drift-cancelled assay contrast across repeated ABBA quartets or Thue-Morse (ABBABAAB) octets."""
    y = np.asarray(well_measurements, dtype=np.float64)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise EpistemicInvariantError("well_measurements must be a non-empty finite 1-D sequence.")
    if contrast_direction not in ("B_MINUS_A", "A_MINUS_B"):
        raise EpistemicInvariantError("contrast_direction must be 'B_MINUS_A' or 'A_MINUS_B'.")

    sign_flip = 1.0 if contrast_direction == "B_MINUS_A" else -1.0

    if design == "ABBA":
        block = 4
        if y.size % block != 0:
            raise EpistemicInvariantError("ABBA design requires len(well_measurements) divisible by 4.")
        # Labels: [A, B, B, A] at t = [0, 1, 2, 3]
        # For B - A: weights [-1/2, +1/2, +1/2, -1/2] -> sum(w * [0, 1, 1, 0]) = +1; sum(w * 1) = 0; sum(w * t) = 0!
        w_contrast = sign_flip * np.array([-0.5, 0.5, 0.5, -0.5], dtype=np.float64)
        # Orthogonal linear drift slope diagnostic on [A, B, B, A]: (-y0 - y1 + y2 + y3) / 4 -> on d(t) = m*t gives (-1+2+3)/4 * m = m!
        w_drift_linear = np.array([-0.25, -0.25, 0.25, 0.25], dtype=np.float64)
        unit_b_indicator = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.float64)
        cancelled_degrees = (0, 1)
    elif design == "THUE_MORSE_8":
        block = 8
        if y.size % block != 0:
            raise EpistemicInvariantError("THUE_MORSE_8 design requires len(well_measurements) divisible by 8.")
        # Labels: [A, B, B, A, B, A, A, B] at t = 0..7 (popcount parity: 0->A, 1->B)
        # Base signs (-1)^{popcount(t)} = [+1, -1, -1, +1, -1, +1, +1, -1] estimate (A - B);
        # Negating gives [-1, +1, +1, -1, +1, -1, -1, +1] / 4 which estimates (B - A) AND cancels t^0, t^1, t^2!
        tm_a_minus_b = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0], dtype=np.float64) / 4.0
        w_contrast = (-sign_flip) * tm_a_minus_b
        # Linear drift diagnostic orthogonal to contrast across the 8 wells
        t_idx = np.arange(8, dtype=np.float64) - 3.5
        w_drift_linear = t_idx / float(np.sum(t_idx * t_idx))
        unit_b_indicator = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0], dtype=np.float64)
        cancelled_degrees = (0, 1, 2)
    else:
        raise EpistemicInvariantError(f"Unsupported drift-cancellation design {design!r}; use 'ABBA' or 'THUE_MORSE_8'.")

    # Self-verify orientation & polynomial drift annihilation (Section 6.8)
    expected_unit = 1.0 if contrast_direction == "B_MINUS_A" else -1.0
    if not math.isclose(float(w_contrast @ unit_b_indicator), expected_unit, abs_tol=1e-12):
        raise EpistemicInvariantError("Contrast orientation verification failed.")
    t_local = np.arange(block, dtype=np.float64)
    for deg in cancelled_degrees:
        if abs(float(w_contrast @ (t_local ** deg))) > 1e-12:
            raise EpistemicInvariantError(f"Polynomial drift degree {deg} cancellation verification failed.")

    blocks = y.reshape(-1, block)
    block_contrasts = blocks @ w_contrast
    block_linear_drifts = blocks @ w_drift_linear
    mean_contrast = float(np.mean(block_contrasts))
    se_contrast = (
        float(np.std(block_contrasts, ddof=1) / math.sqrt(float(blocks.shape[0])))
        if blocks.shape[0] >= 2
        else None
    )

    # Naive sequential uncancelled pair difference (first B minus first A in each block) for bias comparison
    naive_b_minus_a = blocks[:, 1] - blocks[:, 0]
    naive_est = float(np.mean(sign_flip * naive_b_minus_a))

    return {
        "algorithm_id": "ALG-ABBA-1",
        "design": design,
        "contrast_direction": contrast_direction,
        "orientation_verified": True,
        "cancelled_polynomial_drift_degrees": list(cancelled_degrees),
        "n_blocks": int(blocks.shape[0]),
        "drift_cancelled_contrast": mean_contrast,
        "between_block_standard_error": se_contrast,
        "estimated_linear_drift_slope_per_well": float(np.mean(block_linear_drifts)),
        "uncancelled_sequential_contrast": naive_est,
        "drift_bias_removed": naive_est - mean_contrast,
        "block_contrasts": block_contrasts.tolist(),
        "source_sheets": ["Dual-Ledger-DM-Mind-Obs-A", "Dual-Ledger-DM-Mind-Obs-B", "En01-C"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-116"],
        "bar_increment": 0,
    }
