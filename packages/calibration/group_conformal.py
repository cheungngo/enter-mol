"""Group-Conditional & Scaffold-Group Conformal Calibration Deficit Auditor (Sections 7.2 & 7.3)."""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from entermol.calibration.split_conformal import finite_sample_conformal_quantile
from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.statistics.uncertainty import wilson_proportion_interval


def evaluate_coverage_deficit_summary(
    nominal_coverage: float,
    observed_coverage: float,
    under_shift: bool = True,
    tolerance: float = 0.03,
) -> dict[str, object]:
    """Direct Section 7.3 coverage-deficit evaluator (e.g. EMOL03vQ: 0.9000 - 0.7354 = 0.1646)."""
    if not (0.0 < nominal_coverage < 1.0) or not (0.0 <= observed_coverage <= 1.0):
        raise EpistemicInvariantError("Invalid coverage values in evaluate_coverage_deficit_summary.")
    deficit = max(0.0, nominal_coverage - observed_coverage)
    status = "FAILED_EMPIRICAL_COVERAGE" if deficit > tolerance else "CALIBRATED_WITHIN_TOLERANCE"
    return {
        "nominal_coverage": round(nominal_coverage, 6),
        "observed_coverage": round(observed_coverage, 6),
        "coverage_deficit": round(deficit, 6),
        "status": status,
        "formal_guarantee": "NOT_ESTABLISHED_UNDER_SHIFT" if under_shift else "FINITE_SAMPLE_EXCHANGEABLE",
        "blocking_gate_triggered": status == "FAILED_EMPIRICAL_COVERAGE",
        "applicable_rules": ["SEP-050", "SEP-051", "SEP-052"],
    }


def audit_group_conformal_coverage(
    cal_residuals: list[float],
    cal_groups: list[str] | None,
    eval_residuals: list[float],
    eval_groups: list[str],
    alpha: float = 0.10,
    group_calibrated: bool = False,
    tolerance: float = 0.03,
) -> dict[str, object]:
    """Compute per-group coverage C_hat_g and worst-group deficit D_max = max_g max(0, (1 - alpha) - C_hat_g)."""
    cr = np.abs(np.asarray(cal_residuals, dtype=float))
    er = np.abs(np.asarray(eval_residuals, dtype=float))
    if er.size != len(eval_groups) or cr.size < 4 or er.size < 1:
        raise EpistemicInvariantError("Invalid inputs to audit_group_conformal_coverage.")
    if group_calibrated and (cal_groups is None or len(cal_groups) != cr.size):
        raise EpistemicInvariantError("group_calibrated=True requires matching cal_groups.")

    global_q = finite_sample_conformal_quantile(cr, alpha=alpha)
    group_q: dict[str, float] = {}
    if group_calibrated and cal_groups is not None:
        by_cg: dict[str, list[float]] = defaultdict(list)
        for val, g in zip(cr, cal_groups):
            by_cg[g].append(float(val))
        for g, vals in by_cg.items():
            if len(vals) >= 5:
                group_q[g] = finite_sample_conformal_quantile(np.asarray(vals, dtype=float), alpha=alpha)

    nominal = 1.0 - alpha
    eval_by_g: dict[str, list[tuple[float, float]]] = defaultdict(list)
    total_hits = 0
    for val, g in zip(er, eval_groups):
        q_use = group_q.get(g, global_q)
        if float(val) <= q_use:
            total_hits += 1
        eval_by_g[g].append((float(val), q_use))

    per_group: dict[str, dict[str, object]] = {}
    worst_deficit = 0.0
    worst_group = None

    for g in sorted(eval_by_g.keys()):
        pairs = eval_by_g[g]
        hits_g = sum(1 for v, q in pairs if v <= q)
        cov_g = hits_g / float(len(pairs))
        def_g = max(0.0, nominal - cov_g)
        ci_g = wilson_proportion_interval(hits_g, len(pairs))
        if def_g >= worst_deficit:
            worst_deficit = def_g
            worst_group = g
        per_group[g] = {
            "n": len(pairs),
            "observed_coverage": round(cov_g, 6),
            "ci95": [round(ci_g[0], 6), round(ci_g[1], 6)],
            "coverage_deficit": round(def_g, 6),
            "quantile_used": round(pairs[0][1], 6),
            "underpowered": len(pairs) < 20,
        }

    marginal_cov = total_hits / float(er.size)
    marginal_def = max(0.0, nominal - marginal_cov)
    status = "FAILED_EMPIRICAL_COVERAGE" if worst_deficit > tolerance else "CALIBRATED_WITHIN_TOLERANCE"

    return {
        "method": "group_conditional_conformal" if group_calibrated else "marginal_conformal_group_audited",
        "nominal_coverage": round(nominal, 6),
        "marginal_observed_coverage": round(marginal_cov, 6),
        "marginal_coverage_deficit": round(marginal_def, 6),
        "worst_group": worst_group,
        "worst_group_coverage_deficit": round(worst_deficit, 6),
        "groups": per_group,
        "status": status,
        "applicable_rules": ["SEP-050", "SEP-051"],
    }
