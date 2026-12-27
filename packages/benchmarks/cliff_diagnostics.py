"""Activity-Cliff Intelligence Engine (Algorithm 2, Section 6) with Prospective Label Firewall (SEP-067)."""
from __future__ import annotations

from collections import defaultdict
import math
import numpy as np
from scipy.stats import spearmanr

from entermol.core.schemas.lifted import EpistemicInvariantError

FORBIDDEN_PROSPECTIVE_CLIFF_FEATURES = frozenset(
    {
        "is_cliff",
        "cliff_flag",
        "activity_cliff_label",
        "y_true",
        "measured_potency",
        "test_residual",
        "heldout_delta_y",
    }
)


def verify_prospective_cliff_firewall(prospective_feature_names: list[str]) -> bool:
    """Section 6.3 guard: prospective reliability estimation MUST NOT inspect outcome-derived cliff labels."""
    leaked = [f for f in prospective_feature_names if f.lower() in FORBIDDEN_PROSPECTIVE_CLIFF_FEATURES]
    if leaked:
        raise EpistemicInvariantError(
            f"SEP-067 violation: prospective reliability estimator used outcome-derived features: {leaked}"
        )
    return True


def evaluate_activity_cliff_diagnostics(
    y_true: list[float],
    y_pred: list[float],
    is_cliff: list[bool],
    uncertainties: list[float] | None = None,
    nearest_train_similarity: list[float] | None = None,
    subgroups: list[str] | None = None,
    interval_half_widths: list[float] | None = None,
    abstention_fraction: float = 0.20,
) -> dict[str, object]:
    """Compute all 10 Section 6.2 retrospective activity-cliff failure diagnostics."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    cf = np.asarray(is_cliff, dtype=bool)
    n = int(yt.size)
    if yp.size != n or cf.size != n or n < 3 or not (np.isfinite(yt).all() and np.isfinite(yp).all()):
        raise EpistemicInvariantError("Invalid inputs to evaluate_activity_cliff_diagnostics.")
    if not (np.any(cf) and np.any(~cf)):
        raise EpistemicInvariantError("Requires at least one cliff and one non-cliff observation.")

    residuals = yt - yp
    abs_err = np.abs(residuals)
    sq_err = residuals * residuals

    cliff_rmse = math.sqrt(float(np.mean(sq_err[cf])))
    non_cliff_rmse = math.sqrt(float(np.mean(sq_err[~cf])))
    abs_penalty = cliff_rmse - non_cliff_rmse
    rel_penalty = abs_penalty / max(non_cliff_rmse, 1e-9)

    # Pairwise ordering concordance over cliff subset
    cliff_yt = yt[cf]
    cliff_yp = yp[cf]
    concordant = 0
    comparable_pairs = 0
    for i in range(len(cliff_yt)):
        for j in range(i + 1, len(cliff_yt)):
            if abs(cliff_yt[i] - cliff_yt[j]) > 1e-9:
                comparable_pairs += 1
                if (cliff_yt[i] - cliff_yt[j]) * (cliff_yp[i] - cliff_yp[j]) > 0.0:
                    concordant += 1
    pairwise_acc = (concordant / float(comparable_pairs)) if comparable_pairs > 0 else None

    local_res_var = float(np.var(residuals[cf], ddof=1)) if int(np.sum(cf)) >= 2 else 0.0

    err_sim_slope: float | None = None
    if nearest_train_similarity is not None:
        sim = np.asarray(nearest_train_similarity, dtype=float)
        if sim.size == n and float(np.std(sim)) > 1e-12:
            err_sim_slope = float(np.polyfit(sim, abs_err, 1)[0])

    unc_err_rho: float | None = None
    abstention_eff: float | None = None
    if uncertainties is not None:
        u = np.asarray(uncertainties, dtype=float)
        if u.size == n:
            sp = spearmanr(u, abs_err)
            unc_err_rho = float(sp.statistic) if np.isfinite(sp.statistic) else 0.0
            keep_k = max(1, int(round((1.0 - abstention_fraction) * n)))
            keep_idx = np.argsort(u, kind="mergesort")[:keep_k]
            full_rmse = math.sqrt(float(np.mean(sq_err)))
            kept_rmse = math.sqrt(float(np.mean(sq_err[keep_idx])))
            abstention_eff = full_rmse - kept_rmse

    cliff_cov: float | None = None
    if interval_half_widths is not None:
        hw = np.asarray(interval_half_widths, dtype=float)
        if hw.size == n:
            cliff_cov = float(np.mean(abs_err[cf] <= hw[cf]))

    worst_group_rmse = max(cliff_rmse, non_cliff_rmse)
    if subgroups is not None and len(subgroups) == n:
        by_g: dict[str, list[float]] = defaultdict(list)
        for se, g in zip(sq_err, subgroups):
            by_g[g].append(float(se))
        for vals in by_g.values():
            worst_group_rmse = max(worst_group_rmse, math.sqrt(sum(vals) / len(vals)))

    return {
        "n_total": n,
        "n_cliff": int(np.sum(cf)),
        "n_non_cliff": int(np.sum(~cf)),
        "cliff_rmse": round(cliff_rmse, 6),
        "non_cliff_rmse": round(non_cliff_rmse, 6),
        "absolute_cliff_penalty": round(abs_penalty, 6),
        "relative_cliff_penalty": round(rel_penalty, 6),
        "pairwise_ordering_accuracy": round(pairwise_acc, 6) if pairwise_acc is not None else None,
        "local_residual_variance": round(local_res_var, 6),
        "error_vs_similarity_slope": round(err_sim_slope, 6) if err_sim_slope is not None else None,
        "uncertainty_error_spearman": round(unc_err_rho, 6) if unc_err_rho is not None else None,
        "cliff_interval_coverage": round(cliff_cov, 6) if cliff_cov is not None else None,
        "worst_group_rmse": round(worst_group_rmse, 6),
        "abstention_efficiency_rmse_gain": round(abstention_eff, 6) if abstention_eff is not None else None,
    }


def evaluate_cliff_candidate_vs_baseline(
    baseline_targets: list[dict[str, float]],
    candidate_targets: list[dict[str, float]],
    max_non_cliff_degradation_rel: float = 0.02,
) -> dict[str, object]:
    """Section 6.3 acceptance check: reject pooled improvements that degrade non-cliff performance >2%."""
    if len(baseline_targets) != len(candidate_targets) or not baseline_targets:
        raise EpistemicInvariantError("Matched non-empty target lists required.")

    base_pen = float(np.mean([t["cliff_rmse"] - t["non_cliff_rmse"] for t in baseline_targets]))
    cand_pen = float(np.mean([t["cliff_rmse"] - t["non_cliff_rmse"] for t in candidate_targets]))
    rel_pen_red = (base_pen - cand_pen) / max(abs(base_pen), 1e-9)

    degraded_targets = 0
    for bt, ct in zip(baseline_targets, candidate_targets):
        rel_deg = (ct["non_cliff_rmse"] - bt["non_cliff_rmse"]) / max(bt["non_cliff_rmse"], 1e-9)
        if rel_deg > max_non_cliff_degradation_rel:
            degraded_targets += 1

    accepted = (cand_pen <= 0.1000) and (rel_pen_red >= 0.20) and (degraded_targets == 0)
    return {
        "n_targets": len(baseline_targets),
        "baseline_mean_penalty": round(base_pen, 6),
        "candidate_mean_penalty": round(cand_pen, 6),
        "relative_penalty_reduction": round(rel_pen_red, 6),
        "degraded_non_cliff_target_count": degraded_targets,
        "meets_lambda4_research_objective": accepted,
    }
