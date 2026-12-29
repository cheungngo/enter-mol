"""EMC-X / Algorithms F & I — Enter Molecular Information Bottleneck Audit (EMIBA),
Dual-Budget Dependency-Aware Resource Allocation (EMRA 2.1, `Math03-A` & `Math03-D`),
and Exact Causal DAG Makespan Scheduler (`Math04-C`, `UPG-07`).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import numpy as np

from entermol.calculus.observations import optimal_empirical_recovery_risk
from entermol.core.schemas.lifted import EpistemicInvariantError


def _binned_plugin_mi_miller_madow(z_vals: np.ndarray, y_vals: np.ndarray, n_bins: int = 6) -> float:
    n = y_vals.size
    z_edges = np.linspace(float(np.min(z_vals)) - 1e-9, float(np.max(z_vals)) + 1e-9, n_bins + 1)
    y_edges = np.linspace(float(np.min(y_vals)) - 1e-9, float(np.max(y_vals)) + 1e-9, n_bins + 1)
    joint, _, _ = np.histogram2d(z_vals, y_vals, bins=[z_edges, y_edges])
    pxy = joint / float(n)
    px = np.sum(pxy, axis=1, keepdims=True)
    py = np.sum(pxy, axis=0, keepdims=True)
    mi = 0.0
    nonzero_cells = 0
    for i in range(n_bins):
        for j in range(n_bins):
            if pxy[i, j] > 0.0 and px[i, 0] > 0.0 and py[0, j] > 0.0:
                mi += float(pxy[i, j] * math.log(pxy[i, j] / (px[i, 0] * py[0, j])))
                nonzero_cells += 1
    kx = int(np.sum(px > 0))
    ky = int(np.sum(py > 0))
    bias = max(0, nonzero_cells - kx - ky + 1) / float(2 * n)
    return max(0.0, mi - bias)


def _cv_gaussian_log_loss_gain(z_vals: np.ndarray, y_vals: np.ndarray) -> float:
    n = y_vals.size
    idx_a = np.arange(0, n, 2)
    idx_b = np.arange(1, n, 2)
    losses_null: list[float] = []
    losses_lin: list[float] = []
    for tr, te in ((idx_a, idx_b), (idx_b, idx_a)):
        mu0 = float(np.mean(y_vals[tr]))
        var0 = max(1e-6, float(np.var(y_vals[tr])))
        losses_null.extend(0.5 * np.log(2.0 * math.pi * var0) + 0.5 * ((y_vals[te] - mu0) ** 2) / var0)

        zt = z_vals[tr]
        yt = y_vals[tr]
        vz = float(np.var(zt))
        if vz < 1e-12:
            pred = np.full_like(y_vals[te], mu0)
            var1 = var0
        else:
            slope = float(np.cov(zt, yt, bias=True)[0, 1]) / vz
            inter = float(np.mean(yt)) - slope * float(np.mean(zt))
            pred_tr = inter + slope * zt
            var1 = max(1e-6, float(np.mean((yt - pred_tr) ** 2)))
            pred = inter + slope * z_vals[te]
        losses_lin.extend(0.5 * np.log(2.0 * math.pi * var1) + 0.5 * ((y_vals[te] - pred) ** 2) / var1)
    return float(np.mean(losses_null) - np.mean(losses_lin))


def audit_information_bottleneck(
    stage_representations: dict[str, list[float]],
    targets_y: list[float],
    n_bins: int = 5,
    seed: int = 42,
) -> dict[str, object]:
    """Algorithm F (EMIBA): Compare multiple retained-information estimators at full IEEE-754 precision (`SEP-088`)."""
    y = np.asarray(targets_y, dtype=np.float64)
    if y.size < 12 or len(stage_representations) < 2:
        raise EpistemicInvariantError("audit_information_bottleneck requires >= 12 samples and >= 2 stages.")

    stage_names = list(stage_representations.keys())
    per_stage: dict[str, dict[str, float]] = {}
    rng = np.random.default_rng(seed)
    y_perm = rng.permutation(y)

    for name, vals in stage_representations.items():
        z = np.asarray(vals, dtype=np.float64)
        if z.size != y.size:
            raise EpistemicInvariantError(f"Stage {name!r} size mismatch.")
        mi_est = _binned_plugin_mi_miller_madow(z, y, n_bins=n_bins)
        mi_null = _binned_plugin_mi_miller_madow(z, y_perm, n_bins=n_bins)
        ll_gain = _cv_gaussian_log_loss_gain(z, y)
        q_keys = np.digitize(z, np.linspace(float(np.min(z)) - 1e-9, float(np.max(z)) + 1e-9, n_bins + 1)).tolist()
        cond_var = optimal_empirical_recovery_risk(q_keys, y.tolist(), loss="squared_error")
        var_explained = max(0.0, float(np.var(y)) - cond_var)
        per_stage[name] = {
            "binned_mi_nats": mi_est,
            "permutation_null_mi_nats": mi_null,
            "cv_log_loss_gain_nats": ll_gain,
            "fibre_variance_retained": var_explained,
        }

    transitions: list[dict[str, object]] = []
    any_disagreement = False
    for i in range(len(stage_names) - 1):
        s_prev, s_next = stage_names[i], stage_names[i + 1]
        d_mi = per_stage[s_prev]["binned_mi_nats"] - per_stage[s_next]["binned_mi_nats"]
        d_ll = per_stage[s_prev]["cv_log_loss_gain_nats"] - per_stage[s_next]["cv_log_loss_gain_nats"]
        d_fv = per_stage[s_prev]["fibre_variance_retained"] - per_stage[s_next]["fibre_variance_retained"]
        signs = {1 if v > 1e-4 else (-1 if v < -1e-4 else 0) for v in (d_mi, d_ll, d_fv)}
        disagrees = (1 in signs and -1 in signs)
        if disagrees:
            any_disagreement = True
        transitions.append(
            {
                "from_stage": s_prev,
                "to_stage": s_next,
                "drop_binned_mi": d_mi,
                "drop_cv_log_loss_gain": d_ll,
                "drop_fibre_variance_retained": d_fv,
                "estimators_disagree_on_sign": disagrees,
            }
        )

    return {
        "algorithm": "EMIBA",
        "emc_branch": "EMC-X",
        "per_stage_estimates": per_stage,
        "transitions": transitions,
        "estimator_disagreement_detected": any_disagreement,
        "applicable_rules": ["SEP-088", "SEP-090"],
    }


@dataclass(frozen=True)
class CandidateAnalysisTask:
    task_id: str
    cpu_hours_cost: float
    acquisition_cost: float
    uncertainty_reduction_value: float
    evidence_family_tags: frozenset[str]
    independent_support_gain: float = 1.0


def _portfolio_submodular_value(
    selected: tuple[CandidateAnalysisTask, ...],
    redundancy_discount: float = 0.25,
) -> float:
    """Lineage-discounted submodular value V(S) <= sum_{a in S} v_a (`Math03-A`)."""
    seen_families: set[str] = set()
    total = 0.0
    for task in sorted(selected, key=lambda t: t.uncertainty_reduction_value, reverse=True):
        if not task.evidence_family_tags:
            total += task.uncertainty_reduction_value
            continue
        novel_tags = task.evidence_family_tags - seen_families
        novel_frac = len(novel_tags) / float(len(task.evidence_family_tags))
        weight = novel_frac + redundancy_discount * (1.0 - novel_frac)
        total += task.uncertainty_reduction_value * weight
        seen_families |= set(task.evidence_family_tags)
    return total


def allocate_scientific_resources(
    tasks: list[CandidateAnalysisTask],
    cpu_budget_hours: float,
    redundancy_discount: float = 0.25,
    exact_max_tasks: int = 15,
    acquisition_budget_cost: float | None = None,
) -> dict[str, object]:
    """Algorithm I (EMRA 2.1, `Math03-A` & `Math03-D`): Dual-budget submodular portfolio optimization."""
    if not tasks or cpu_budget_hours <= 0.0:
        raise EpistemicInvariantError("allocate_scientific_resources requires non-empty tasks and positive budget.")
    if acquisition_budget_cost is not None and (not math.isfinite(acquisition_budget_cost) or acquisition_budget_cost < 0.0):
        raise EpistemicInvariantError("acquisition_budget_cost must be finite and >= 0 when provided.")
    for t in tasks:
        if t.cpu_hours_cost <= 0.0 or t.acquisition_cost < 0.0 or t.uncertainty_reduction_value < 0.0:
            raise EpistemicInvariantError(f"Invalid cost or value on task {t.task_id!r}.")

    def _within_budgets(comb: tuple[CandidateAnalysisTask, ...]) -> bool:
        if sum(x.cpu_hours_cost for x in comb) > cpu_budget_hours + 1e-12:
            return False
        if acquisition_budget_cost is not None and sum(x.acquisition_cost for x in comb) > acquisition_budget_cost + 1e-12:
            return False
        return True

    if len(tasks) <= exact_max_tasks:
        best_subset: tuple[CandidateAnalysisTask, ...] = ()
        best_val = 0.0
        for r in range(1, len(tasks) + 1):
            for comb in itertools.combinations(tasks, r):
                if _within_budgets(comb):
                    v = _portfolio_submodular_value(comb, redundancy_discount=redundancy_discount)
                    if v > best_val + 1e-12:
                        best_val = v
                        best_subset = comb
        method = "EXACT_SUBMODULAR_KNAPSACK"
    else:
        rem = list(tasks)
        chosen: list[CandidateAnalysisTask] = []
        curr_val = 0.0
        while rem:
            best_next = None
            best_ratio = -1.0
            best_new_val = curr_val
            for cand in rem:
                trial = tuple(chosen + [cand])
                if _within_budgets(trial):
                    nv = _portfolio_submodular_value(trial, redundancy_discount=redundancy_discount)
                    gain = nv - curr_val
                    denom = cand.cpu_hours_cost + (
                        (cand.acquisition_cost / max(acquisition_budget_cost, 1e-9)) * cpu_budget_hours
                        if acquisition_budget_cost is not None and acquisition_budget_cost > 0
                        else 0.0
                    )
                    ratio = gain / max(denom, 1e-12)
                    if ratio > best_ratio:
                        best_ratio = ratio
                        best_next = cand
                        best_new_val = nv
            if best_next is None or best_ratio <= 0.0:
                break
            chosen.append(best_next)
            rem.remove(best_next)
            curr_val = best_new_val
        best_subset = tuple(chosen)
        best_val = curr_val
        for single in tasks:
            if _within_budgets((single,)):
                sv = _portfolio_submodular_value((single,), redundancy_discount=redundancy_discount)
                if sv > best_val:
                    best_val = sv
                    best_subset = (single,)
        method = "COST_BENEFIT_SUBMODULAR_GREEDY"

    additive_naive = sum(x.uncertainty_reduction_value for x in best_subset)
    cpu_used = sum(x.cpu_hours_cost for x in best_subset)
    acq_used = sum(x.acquisition_cost for x in best_subset)
    distinct_fams = set().union(*(x.evidence_family_tags for x in best_subset)) if best_subset else set()

    return {
        "algorithm": "EMRA",
        "emc_branch": "EMC-X",
        "enter_principle": "Math03-A",
        "solver_method": method,
        "cpu_budget_hours": float(cpu_budget_hours),
        "acquisition_budget_cost": acquisition_budget_cost,
        "cpu_hours_allocated": float(cpu_used),
        "acquisition_cost_allocated": float(acq_used),
        "selected_task_ids": [x.task_id for x in best_subset],
        "dependency_adjusted_value": float(best_val),
        "naive_additive_sum": float(additive_naive),
        "redundancy_penalty_applied": max(0.0, float(additive_naive - best_val)),
        "information_efficiency_per_cpu_hour": float(best_val / max(cpu_used, 1e-9)) if cpu_used > 0 else 0.0,
        "evidence_efficiency_per_cost": float(len(distinct_fams) / max(acq_used, 1e-6)) if best_subset else 0.0,
        "applicable_rules": ["SEP-061", "SEP-088"],
    }


def schedule_dag_makespan_audit(
    unit_task_ids: list[str],
    dependency_edges: list[tuple[str, str]],
    max_parallel_width: int,
) -> dict[str, object]:
    """`Math04-C` Exact unit-job causal DAG makespan vs max(critical_path, ceil(volume / width)) lower bound."""
    if not unit_task_ids or len(set(unit_task_ids)) != len(unit_task_ids):
        raise EpistemicInvariantError("unit_task_ids must be non-empty and unique.")
    if isinstance(max_parallel_width, bool) or max_parallel_width < 1:
        raise EpistemicInvariantError("max_parallel_width must be an integer >= 1.")
    n = len(unit_task_ids)
    if n > 20:
        raise EpistemicInvariantError("Exact DAG makespan DP supports up to 20 unit tasks.")

    idx_of = {tid: i for i, tid in enumerate(unit_task_ids)}
    prereq_mask = [0] * n
    adj: list[list[int]] = [[] for _ in range(n)]
    indeg = [0] * n
    for u_id, v_id in dependency_edges:
        if u_id not in idx_of or v_id not in idx_of:
            raise EpistemicInvariantError(f"Unknown task ID in edge ({u_id!r}, {v_id!r}).")
        u, v = idx_of[u_id], idx_of[v_id]
        prereq_mask[v] |= (1 << u)
        adj[u].append(v)
        indeg[v] += 1

    # Topological critical-path check & cycle detection
    longest = [1] * n
    q = [i for i in range(n) if indeg[i] == 0]
    seen = 0
    indeg_work = list(indeg)
    while q:
        u = q.pop()
        seen += 1
        for v in adj[u]:
            longest[v] = max(longest[v], longest[u] + 1)
            indeg_work[v] -= 1
            if indeg_work[v] == 0:
                q.append(v)
    if seen != n:
        raise EpistemicInvariantError("Cycle detected in causal task DAG (Math04-C).")

    crit_path = max(longest)
    vol_lb = int(math.ceil(n / float(max_parallel_width)))
    naive_lb = max(crit_path, vol_lb)

    # Exact BFS over bitmask of completed tasks
    target_mask = (1 << n) - 1
    dist: dict[int, int] = {0: 0}
    frontier = [0]
    while frontier:
        next_frontier: list[int] = []
        for mask in frontier:
            if mask == target_mask:
                break
            d_curr = dist[mask]
            ready = [i for i in range(n) if not ((mask >> i) & 1) and (prereq_mask[i] & mask) == prereq_mask[i]]
            step_k = min(len(ready), max_parallel_width)
            for batch in itertools.combinations(ready, step_k):
                nmask = mask
                for b_i in batch:
                    nmask |= (1 << b_i)
                if nmask not in dist:
                    dist[nmask] = d_curr + 1
                    next_frontier.append(nmask)
        if target_mask in dist:
            break
        frontier = next_frontier

    opt_makespan = dist[target_mask]
    return {
        "algorithm": "EMRA_DAG_MAKESPAN",
        "n_tasks": n,
        "max_parallel_width": max_parallel_width,
        "critical_path_length": crit_path,
        "volume_lower_bound": vol_lb,
        "naive_max_lower_bound": naive_lb,
        "exact_optimal_makespan": opt_makespan,
        "strict_gap_over_lower_bound": opt_makespan > naive_lb,
        "source_sheet": "Math04-C",
        "transfer_status": "ANALOGY_DECLARED",
        "bar_increment": 0,
    }
