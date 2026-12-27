"""Two One-Sided Tests (TOST) Practical Equivalence Engine enforcing SEP-063 & SEP-064."""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import t as student_t

from entermol.core.schemas.lifted import EpistemicInvariantError


def tost_paired_equivalence(
    paired_differences: list[float],
    equivalence_margin: float,
    alpha: float = 0.05,
) -> dict[str, object]:
    """Evaluate practical equivalence within [-equivalence_margin, +equivalence_margin].

    Separates:
      - PRACTICALLY_EQUIVALENT (90% CI strictly inside [-Delta, +Delta])
      - STATISTICALLY_SIGNIFICANT_BUT_TRIVIAL (excludes 0 yet lies strictly inside [-Delta, +Delta] -> SEP-064)
      - PRACTICAL_DIFFERENCE_SUPPORTED (exceeds margin)
      - INCONCLUSIVE_UNDERPOWERED (nonsignificant vs 0 AND crosses margin -> SEP-063)
    """
    diffs = np.asarray(paired_differences, dtype=float)
    n = int(diffs.size)
    if n < 3 or not np.isfinite(diffs).all() or equivalence_margin <= 0.0:
        raise EpistemicInvariantError("tost_paired_equivalence requires >= 3 finite differences and margin > 0.")

    mean_d = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(float(n))
    df = n - 1

    if se <= 1e-15:
        inside = abs(mean_d) < equivalence_margin
        return {
            "mean_difference": round(mean_d, 6),
            "equivalence_margin": equivalence_margin,
            "tost_p_value": 0.0 if inside else 1.0,
            "null_zero_p_value": 0.0 if abs(mean_d) > 0.0 else 1.0,
            "equivalent": inside,
            "classification": "PRACTICALLY_EQUIVALENT" if inside else "PRACTICAL_DIFFERENCE_SUPPORTED",
            "applicable_rules": ["SEP-063", "SEP-064"],
        }

    # H01: mean_d <= -margin  vs H11: mean_d > -margin
    t_lower = (mean_d - (-equivalence_margin)) / se
    p_lower = float(1.0 - student_t.cdf(t_lower, df=df))
    # H02: mean_d >= +margin  vs H12: mean_d < +margin
    t_upper = (mean_d - equivalence_margin) / se
    p_upper = float(student_t.cdf(t_upper, df=df))
    p_tost = max(p_lower, p_upper)

    t_zero = abs(mean_d) / se
    p_zero = float(2.0 * (1.0 - student_t.cdf(t_zero, df=df)))

    t_crit_equiv = float(student_t.ppf(1.0 - alpha, df=df))
    ci_90 = (mean_d - t_crit_equiv * se, mean_d + t_crit_equiv * se)

    is_equiv = p_tost < alpha
    is_sig_zero = p_zero < alpha

    if is_equiv and is_sig_zero:
        cls = "STATISTICALLY_SIGNIFICANT_BUT_TRIVIAL"
    elif is_equiv:
        cls = "PRACTICALLY_EQUIVALENT"
    elif is_sig_zero:
        cls = "PRACTICAL_DIFFERENCE_SUPPORTED"
    else:
        cls = "INCONCLUSIVE_UNDERPOWERED"

    return {
        "n_pairs": n,
        "mean_difference": round(mean_d, 6),
        "ci_1_minus_2alpha": [round(ci_90[0], 6), round(ci_90[1], 6)],
        "equivalence_margin": equivalence_margin,
        "tost_p_value": round(p_tost, 8),
        "null_zero_p_value": round(p_zero, 8),
        "equivalent": is_equiv,
        "classification": cls,
        "applicable_rules": ["SEP-063", "SEP-064"],
    }
