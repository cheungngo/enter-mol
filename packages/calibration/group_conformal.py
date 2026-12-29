"""Group-Conditional & Scaffold-Group Conformal Calibration Deficit Auditor (`ALG-CAL-3`, `UPG-05`, `UPG-15`).

Enforces `Oai265-B` exact Mondrian order-statistic shot gate `n_g >= ceil(1 / alpha) - 1`
(refusing silent global quantile substitution on underpowered strata, `SEP-105`) and optional
Kish scaffold-cluster effective-sample-size deflation.
"""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
import math
import numpy as np

from entermol.calibration.split_conformal import (
    conformal_quantile_certificate,
    finite_sample_conformal_quantile,
)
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
        "nominal_coverage": nominal_coverage,
        "observed_coverage": observed_coverage,
        "coverage_deficit": deficit,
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
    scaffold_intraclass_corr: float = 0.0,
    mean_cluster_size: float = 1.0,
) -> dict[str, object]:
    """Compute per-group coverage C_hat_g, `Oai265-B` Mondrian shot feasibility, and worst-group deficit D_max."""
    cr = np.abs(np.asarray(cal_residuals, dtype=np.float64))
    er = np.abs(np.asarray(eval_residuals, dtype=np.float64))
    if er.size != len(eval_groups) or cr.size < 4 or er.size < 1:
        raise EpistemicInvariantError("Invalid inputs to audit_group_conformal_coverage.")
    if group_calibrated and (cal_groups is None or len(cal_groups) != cr.size):
        raise EpistemicInvariantError("group_calibrated=True requires matching cal_groups.")
    if not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("alpha must lie strictly in (0, 1).")
    if not (math.isfinite(scaffold_intraclass_corr) and -1.0 <= scaffold_intraclass_corr <= 1.0) or mean_cluster_size < 1.0:
        raise EpistemicInvariantError("Invalid scaffold_intraclass_corr or mean_cluster_size.")

    min_mondrian_shots = int(math.ceil(1 / Fraction(str(alpha)))) - 1
    global_q = finite_sample_conformal_quantile(cr, alpha=alpha)

    group_q: dict[str, float | None] = {}
    group_cal_counts: dict[str, int] = {}
    underpowered_mondrian_groups: list[str] = []

    if group_calibrated and cal_groups is not None:
        by_cg: dict[str, list[float]] = defaultdict(list)
        for val, g in zip(cr, cal_groups):
            by_cg[g].append(float(val))
        for g, vals in by_cg.items():
            group_cal_counts[g] = len(vals)
            cert_g = conformal_quantile_certificate(vals, alpha=alpha)
            if bool(cert_g["finite_quantile_available"]):
                group_q[g] = float(cert_g["quantile"])  # type: ignore[arg-type]
            else:
                # Oai265-B & SEP-105: NEVER silently substitute global_q when Mondrian stratum has k > n_g!
                group_q[g] = None
                underpowered_mondrian_groups.append(g)

    nominal = 1.0 - alpha
    eval_by_g: dict[str, list[tuple[float, float | None]]] = defaultdict(list)
    total_hits = 0
    total_finite_evaluated = 0
    for val, g in zip(er, eval_groups):
        if group_calibrated:
            q_use = group_q.get(g, None)
            if g not in group_cal_counts and g not in underpowered_mondrian_groups:
                underpowered_mondrian_groups.append(g)
        else:
            q_use = global_q

        if q_use is not None and math.isfinite(q_use):
            total_finite_evaluated += 1
            if float(val) <= q_use:
                total_hits += 1
        eval_by_g[g].append((float(val), q_use))

    design_effect = 1.0 + (mean_cluster_size - 1.0) * max(0.0, scaffold_intraclass_corr)
    per_group: dict[str, dict[str, object]] = {}
    worst_deficit = 0.0
    worst_group = None

    for g in sorted(eval_by_g.keys()):
        pairs = eval_by_g[g]
        n_eval_g = len(pairs)
        n_eff_g = max(1, int(round(n_eval_g / design_effect)))
        q_g = pairs[0][1]
        if q_g is None or not math.isfinite(q_g):
            per_group[g] = {
                "n": n_eval_g,
                "n_calibration": group_cal_counts.get(g),
                "required_mondrian_shots": min_mondrian_shots,
                "n_eff_kish_cluster": float(n_eval_g) / design_effect,
                "observed_coverage": None,
                "ci95": None,
                "coverage_deficit": None,
                "quantile_used": None,
                "group_status": "INSUFFICIENT_MONDRIAN_SHOTS",
                "scientific_status": "UNEVALUATED",
                "global_fallback_substituted": False,
                "underpowered": True,
            }
            continue

        hits_g = sum(1 for v, q in pairs if q is not None and v <= q)
        cov_g = hits_g / float(n_eval_g)
        def_g = max(0.0, nominal - cov_g)
        eff_hits = min(n_eff_g, int(round(cov_g * n_eff_g)))
        ci_g = wilson_proportion_interval(eff_hits, n_eff_g)
        if def_g >= worst_deficit:
            worst_deficit = def_g
            worst_group = g
        per_group[g] = {
            "n": n_eval_g,
            "n_calibration": group_cal_counts.get(g) if group_calibrated else int(cr.size),
            "required_mondrian_shots": min_mondrian_shots,
            "n_eff_kish_cluster": float(n_eval_g) / design_effect,
            "observed_coverage": cov_g,
            "ci95": [ci_g[0], ci_g[1]],
            "coverage_deficit": def_g,
            "quantile_used": q_g,
            "group_status": "FINITE_MONDRIAN_QUANTILE" if group_calibrated else "MARGINAL_GLOBAL_QUANTILE",
            "scientific_status": "PARTIAL" if n_eval_g < 20 else "VERIFIED",
            "global_fallback_substituted": False,
            "underpowered": n_eval_g < 20,
        }

    marginal_cov = (total_hits / float(total_finite_evaluated)) if total_finite_evaluated > 0 else None
    marginal_def = max(0.0, nominal - marginal_cov) if marginal_cov is not None else None
    if underpowered_mondrian_groups and total_finite_evaluated == 0:
        status = "INSUFFICIENT_MONDRIAN_SHOTS"
    elif worst_deficit > tolerance:
        status = "FAILED_EMPIRICAL_COVERAGE"
    elif underpowered_mondrian_groups:
        status = "PARTIAL_INSUFFICIENT_MONDRIAN_STRATA"
    else:
        status = "CALIBRATED_WITHIN_TOLERANCE"

    rules = ["SEP-050", "SEP-051"]
    if group_calibrated:
        rules.append("SEP-105")

    return {
        "method": "group_conditional_conformal" if group_calibrated else "marginal_conformal_group_audited",
        "nominal_coverage": nominal,
        "minimum_mondrian_shots": min_mondrian_shots,
        "marginal_observed_coverage": marginal_cov,
        "marginal_coverage_deficit": marginal_def,
        "worst_group": worst_group,
        "worst_group_coverage_deficit": worst_deficit,
        "underpowered_mondrian_groups": sorted(set(underpowered_mondrian_groups)),
        "groups": per_group,
        "status": status,
        "applicable_rules": rules,
    }
