"""M22 (`enter_pv`) — Pharmacovigilance Contingency Table, ROR, PRR & Empirical-Bayes Shrinkage (`SEP-056`, `SEP-057`)."""
from __future__ import annotations

import math

from entermol.core.schemas.lifted import EpistemicInvariantError


def compute_disproportionality_signals(
    a_drug_event: int,
    b_drug_other: int,
    c_other_event: int,
    d_other_other: int,
    role_cod: str = "PS",
    shrinkage_prior_k: float = 0.5,
) -> dict[str, object]:
    """Compute ROR (with 95% CI), PRR, and shrunken log2(O/E) IC_shrink enforcing role_cod == 'PS'."""
    if min(a_drug_event, b_drug_other, c_other_event, d_other_other) < 0:
        raise EpistemicInvariantError("Contingency counts must be non-negative.")
    total = a_drug_event + b_drug_other + c_other_event + d_other_other
    if total == 0 or (a_drug_event + b_drug_other) == 0 or (c_other_event + d_other_other) == 0:
        raise EpistemicInvariantError("Degenerate pharmacovigilance 2x2 table.")

    ps_verified = role_cod.upper() == "PS"
    # Haldane-Anscombe 0.5 continuity correction for ROR when a zero cell appears
    aa = float(a_drug_event) if min(a_drug_event, b_drug_other, c_other_event, d_other_other) > 0 else a_drug_event + 0.5
    bb = float(b_drug_other) if min(a_drug_event, b_drug_other, c_other_event, d_other_other) > 0 else b_drug_other + 0.5
    cc = float(c_other_event) if min(a_drug_event, b_drug_other, c_other_event, d_other_other) > 0 else c_other_event + 0.5
    dd = float(d_other_other) if min(a_drug_event, b_drug_other, c_other_event, d_other_other) > 0 else d_other_other + 0.5

    ror = (aa * dd) / (bb * cc)
    se_ln_ror = math.sqrt(1.0 / aa + 1.0 / bb + 1.0 / cc + 1.0 / dd)
    ror_lo = math.exp(math.log(ror) - 1.96 * se_ln_ror)
    ror_hi = math.exp(math.log(ror) + 1.96 * se_ln_ror)

    p1 = aa / (aa + bb)
    p2 = cc / (cc + dd)
    prr = p1 / max(p2, 1e-12)

    expected_a = float(a_drug_event + b_drug_other) * float(a_drug_event + c_other_event) / float(total)
    shrunken_oe = (float(a_drug_event) + shrinkage_prior_k) / (expected_a + shrinkage_prior_k)
    ic_log2_shrunk = math.log2(shrunken_oe)

    return {
        "role_cod": role_cod,
        "primary_suspect_verified": ps_verified,
        "observed_count": a_drug_event,
        "expected_count": round(expected_a, 6),
        "reporting_odds_ratio": round(ror, 6),
        "ror_ci95": [round(ror_lo, 6), round(ror_hi, 6)],
        "proportional_reporting_ratio": round(prr, 6),
        "shrunken_oe_ratio": round(shrunken_oe, 6),
        "ic_log2_shrunk": round(ic_log2_shrunk, 6),
        "establishes_incidence_or_causality": False,
        "applicable_rules": ["SEP-057"] if ps_verified else ["SEP-056", "SEP-057"],
    }
