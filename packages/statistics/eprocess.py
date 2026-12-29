"""`NEW-01` (`ALG-EPROC-1`) — Ville–Freedman Anytime-Valid Martingale E-Process (`Math07-A`,
`Dual-Ledger-DM-Mind-A`, `Dual-Ledger-Analogue-Metro-A`, Section 6.1 correction, `SEP-112`, `SEP-135`).

Enforces Section 6.1 mathematical correctness:
- Under a one-sided conditional null E[X_t | F_{t-1}] <= 0 (`null_hypothesis="one_sided_nonpositive"`),
  predictable betting fractions MUST satisfy 0 <= lambda_t <= 1 / (2 B). Negative bets are rejected (`L7-014`).
- Signed predictable bets in [-1 / (2 B), 1 / (2 B)] require `null_hypothesis="two_sided_exact_zero_mean"`.
- Separates predictable upper-bounded variance in Freedman's inequality from empirical historical variance plug-ins.
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def evaluate_sequential_eprocess(
    increments: list[float],
    increment_bound_b: float,
    alpha: float = 0.05,
    null_hypothesis: str = "one_sided_nonpositive",
    predictable_bets: list[float] | None = None,
    predictable_variance_bounds: list[float] | None = None,
) -> dict[str, object]:
    """Compute anytime-valid Ville supermartingale e-values E_t and predictable Freedman tail bound."""
    if not increments:
        raise EpistemicInvariantError("increments must be non-empty.")
    if not math.isfinite(increment_bound_b) or increment_bound_b <= 0.0:
        raise EpistemicInvariantError("increment_bound_b must be finite and > 0.")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("alpha must lie strictly in (0, 1).")
    if null_hypothesis not in ("one_sided_nonpositive", "two_sided_exact_zero_mean"):
        raise EpistemicInvariantError(
            "null_hypothesis must be 'one_sided_nonpositive' or 'two_sided_exact_zero_mean'."
        )

    b_val = float(increment_bound_b)
    x_arr = np.asarray(increments, dtype=np.float64)
    if x_arr.ndim != 1 or not np.isfinite(x_arr).all():
        raise EpistemicInvariantError("increments must be a finite 1-D sequence.")
    if float(np.max(np.abs(x_arr))) > b_val + 1e-12:
        raise EpistemicInvariantError("Observed increment exceeds declared increment_bound_b.")

    n_steps = int(x_arr.size)
    max_bet = 1.0 / (2.0 * b_val)
    min_bet = 0.0 if null_hypothesis == "one_sided_nonpositive" else -max_bet

    if predictable_bets is not None:
        if len(predictable_bets) != n_steps:
            raise EpistemicInvariantError("predictable_bets must match len(increments).")
        bets: list[float] = []
        for idx, lam in enumerate(predictable_bets):
            lf = float(lam)
            if not math.isfinite(lf):
                raise EpistemicInvariantError(f"Non-finite bet at step {idx}.")
            if lf < min_bet - 1e-12 or lf > max_bet + 1e-12:
                raise EpistemicInvariantError(
                    f"Invalid predictable bet {lf} at step {idx} for null {null_hypothesis!r}; "
                    f"must lie in [{min_bet}, {max_bet}] (SEP-135)."
                )
            bets.append(min(max_bet, max(min_bet, lf)))
    else:
        # Strictly F_{t-1}-predictable empirical plug-in betting sequence (uses only X_{0..t-1})
        bets = []
        for t in range(n_steps):
            if t == 0:
                bets.append(0.0)
            else:
                past = x_arr[:t]
                mu_prev = float(np.mean(past))
                var_prev = float(np.var(past, ddof=0))
                raw_lam = mu_prev / (var_prev + (b_val * b_val) / float(t + 3))
                bets.append(float(np.clip(raw_lam, min_bet, max_bet)))

    if predictable_variance_bounds is not None:
        if len(predictable_variance_bounds) != n_steps:
            raise EpistemicInvariantError("predictable_variance_bounds must match len(increments).")
        v_pred = [float(v) for v in predictable_variance_bounds]
        if any(not math.isfinite(v) or v < 0.0 for v in v_pred):
            raise EpistemicInvariantError("predictable_variance_bounds must be finite and >= 0.")
        variance_source = "DECLARED_PREDICTABLE_UPPER_BOUND"
    else:
        # Worst-case bounded predictable conditional variance Var(X_t | F_{t-1}) <= B^2
        v_pred = [b_val * b_val] * n_steps
        variance_source = "BOUNDED_ENVELOPE_B_SQUARED"

    log_e = 0.0
    e_trajectory: list[float] = []
    running_max_e = 1.0
    stopping_step: int | None = None
    threshold = 1.0 / alpha

    for t in range(n_steps):
        factor = 1.0 + bets[t] * float(x_arr[t])
        if factor <= 0.0:
            raise EpistemicInvariantError("Non-positive supermartingale factor encountered.")
        log_e += math.log(factor)
        et = math.exp(min(log_e, 700.0))
        e_trajectory.append(et)
        if et > running_max_e:
            running_max_e = et
        if stopping_step is None and et >= threshold:
            stopping_step = t + 1

    anytime_p = min(1.0, 1.0 / max(running_max_e, 1.0))

    s_sum = float(np.sum(x_arr))
    v_sum = float(sum(v_pred))
    if null_hypothesis == "one_sided_nonpositive":
        pos_s = max(0.0, s_sum)
        freedman_p = (
            1.0
            if pos_s == 0.0
            else min(1.0, math.exp(-(pos_s * pos_s) / (2.0 * v_sum + (2.0 / 3.0) * b_val * pos_s)))
        )
    else:
        abs_s = abs(s_sum)
        freedman_p = min(1.0, 2.0 * math.exp(-(abs_s * abs_s) / (2.0 * v_sum + (2.0 / 3.0) * b_val * abs_s)))

    return {
        "algorithm_id": "ALG-EPROC-1",
        "n_steps": n_steps,
        "null_hypothesis": null_hypothesis,
        "increment_bound_b": b_val,
        "admissible_bet_interval": [min_bet, max_bet],
        "predictable_bets": bets,
        "e_value_trajectory": e_trajectory,
        "final_e_value": e_trajectory[-1],
        "running_max_e_value": running_max_e,
        "anytime_valid_p_value": anytime_p,
        "freedman_tail_upper_bound": freedman_p,
        "freedman_variance_source": variance_source,
        "rejected_at_alpha": running_max_e >= threshold,
        "first_crossing_step": stopping_step,
        "optional_stopping_valid": True,
        "mechanistic_detection_established": False,
        "source_sheets": ["Math07-A", "Dual-Ledger-DM-Mind-A", "Dual-Ledger-Analogue-Metro-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-112", "SEP-135"],
        "bar_increment": 0,
    }
