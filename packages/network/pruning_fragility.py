"""`NEW-10` (`ALG-POLYPHARM-1`) — Pathway Knockdown Fragility, Low-Rank Combination Rescue,
Discrete Survival Grid Separation, & Hidden-Mechanism Observability Auditor
(`Psy01-A`, `Psy03-A`, `Psy03-B` `prop:duration`, `Psy03-D` `thm:observability`, `SEP-031`, `SEP-119`).
"""
from __future__ import annotations

import math
import numpy as np

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_pathway_knockdown_fragility_and_repair(
    pathway_weight_matrix: list[list[float]] | np.ndarray,
    knockdown_mask: list[list[float]] | np.ndarray,
    therapeutic_cue: list[float] | np.ndarray,
    compensatory_resistance_cue: list[float] | np.ndarray,
    target_selectivity_retention: float = 0.90,
) -> dict[str, object]:
    """`Psy01-A` & `Psy03-A`: Quantify ReLU pathway response retention under target knockdown,
    compensatory resistance fragility, and minimal SVD rank r_min needed to restore baseline response.
    """
    w = np.asarray(pathway_weight_matrix, dtype=np.float64)
    m_mask = np.asarray(knockdown_mask, dtype=np.float64)
    c_ther = np.asarray(therapeutic_cue, dtype=np.float64)
    c_res = np.asarray(compensatory_resistance_cue, dtype=np.float64)

    if w.ndim != 2 or w.shape != m_mask.shape or w.size == 0:
        raise EpistemicInvariantError("pathway_weight_matrix and knockdown_mask must share non-empty 2D shape.")
    if c_ther.shape != (w.shape[1],) or c_res.shape != (w.shape[1],):
        raise EpistemicInvariantError("Cue vectors must match pathway input dimension.")
    if not (np.isfinite(w).all() and np.isfinite(m_mask).all() and np.isfinite(c_ther).all() and np.isfinite(c_res).all()):
        raise EpistemicInvariantError("All matrices and cues must be finite.")
    if np.any(m_mask < 0.0) or np.any(m_mask > 1.0):
        raise EpistemicInvariantError("knockdown_mask entries must lie in [0, 1].")
    if not (0.0 < target_selectivity_retention <= 1.0):
        raise EpistemicInvariantError("target_selectivity_retention must lie in (0, 1].")

    w_inhib = w * m_mask
    r_base = np.maximum(0.0, w @ c_ther)
    r_inhib = np.maximum(0.0, w_inhib @ c_ther)
    r_resist = np.maximum(0.0, w_inhib @ c_res)

    n_base = float(np.linalg.norm(r_base))
    n_inhib = float(np.linalg.norm(r_inhib))
    n_resist = float(np.linalg.norm(r_resist))

    if n_base <= 1e-15 or n_inhib <= 1e-15:
        selectivity_retained = 0.0
    else:
        selectivity_retained = float(np.dot(r_base, r_inhib)) / (n_base * n_inhib)

    denom_frag = n_inhib + n_resist
    compensatory_fragility = (n_resist / denom_frag) if denom_frag > 1e-15 else 0.0

    # Psy03-A low-rank combination rescue: minimum SVD rank of Delta W = W - W_inhib restoring cosine >= target
    delta_w = w - w_inhib
    u, svals, vt = np.linalg.svd(delta_w, full_matrices=False)
    full_rank = int(svals.size)
    min_repair_rank = 0 if selectivity_retained >= target_selectivity_retention else full_rank
    if selectivity_retained < target_selectivity_retention:
        for r in range(1, full_rank + 1):
            patch = (u[:, :r] * svals[:r][None, :]) @ vt[:r, :]
            resp_r = np.maximum(0.0, (w_inhib + patch) @ c_ther)
            nr = float(np.linalg.norm(resp_r))
            cos_r = (float(np.dot(r_base, resp_r)) / (n_base * nr)) if (n_base > 1e-15 and nr > 1e-15) else 0.0
            if cos_r >= target_selectivity_retention:
                min_repair_rank = r
                break

    return {
        "algorithm_id": "ALG-POLYPHARM-1",
        "selectivity_retention_cosine": selectivity_retained,
        "compensatory_resistance_fragility": compensatory_fragility,
        "minimum_svd_combination_rescue_rank": min_repair_rank,
        "max_possible_rank": full_rank,
        "source_sheets": ["Psy01-A", "Psy03-A"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-031", "SEP-119"],
        "bar_increment": 0,
    }


def audit_discrete_visit_survival_observability(
    visit_times: list[float],
    event_counts_by_visit: list[int],
    n_at_risk_initial: int,
) -> dict[str, object]:
    """`Psy03-B` (`prop:duration`): Separate discrete visit-checkpoint threshold fractions from
    continuous-time instantaneous Cox hazard identification (`SEP-119`).
    """
    t_arr = np.asarray(visit_times, dtype=np.float64)
    ev = np.asarray(event_counts_by_visit, dtype=int)
    if t_arr.ndim != 1 or t_arr.size == 0 or t_arr.size != ev.size:
        raise EpistemicInvariantError("visit_times and event_counts_by_visit must be non-empty equal-length 1D lists.")
    if not np.isfinite(t_arr).all() or np.any(t_arr <= 0.0) or np.any(np.diff(t_arr) <= 0.0):
        raise EpistemicInvariantError("visit_times must be strictly increasing positive finite times.")
    if isinstance(n_at_risk_initial, bool) or n_at_risk_initial < 1 or np.any(ev < 0) or int(np.sum(ev)) > n_at_risk_initial:
        raise EpistemicInvariantError("Invalid event counts or n_at_risk_initial.")

    cum_events = np.cumsum(ev)
    discrete_survival = [(n_at_risk_initial - int(c)) / float(n_at_risk_initial) for c in cum_events]
    intervals = [[0.0 if i == 0 else float(t_arr[i - 1]), float(t_arr[i])] for i in range(t_arr.size)]

    return {
        "algorithm_id": "ALG-POLYPHARM-1",
        "n_initial": n_at_risk_initial,
        "checkpoint_intervals": intervals,
        "discrete_checkpoint_survival": discrete_survival,
        "continuous_instantaneous_hazard_identified": False,
        "within_interval_trajectory_identifiable": False,
        "scientific_status": "PARTIAL",
        "source_sheet": "Psy03-B",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-119"],
        "bar_increment": 0,
    }


def audit_transcriptional_mechanism_equivalence(
    perturbation_profiles: dict[str, list[float]],
    indistinguishability_tol: float = 1e-3,
) -> dict[str, object]:
    """`Psy03-D` (`thm:observability` & `prop:duplicates`): Detect colliding steady-state transcriptional
    signatures across distinct genetic/chemical mechanisms (`BRIDGE-0003`).
    """
    if len(perturbation_profiles) < 2:
        raise EpistemicInvariantError("Requires >= 2 perturbation profiles.")
    if not math.isfinite(indistinguishability_tol) or indistinguishability_tol < 0.0:
        raise EpistemicInvariantError("indistinguishability_tol must be finite and >= 0.")

    names = sorted(perturbation_profiles.keys())
    vecs = {k: np.asarray(perturbation_profiles[k], dtype=np.float64) for k in names}
    dim = vecs[names[0]].size
    if dim == 0:
        raise EpistemicInvariantError("Perturbation profiles must be non-empty.")
    for k, v in vecs.items():
        if v.shape != (dim,) or not np.isfinite(v).all():
            raise EpistemicInvariantError(f"Invalid profile shape or non-finite values on {k!r}.")

    colliding_pairs: list[list[str]] = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if float(np.linalg.norm(vecs[a] - vecs[b])) <= indistinguishability_tol:
                colliding_pairs.append([a, b])

    unique_ident = len(colliding_pairs) == 0
    return {
        "algorithm_id": "ALG-POLYPHARM-1",
        "n_mechanisms": len(names),
        "indistinguishable_mechanism_pairs": colliding_pairs,
        "unique_mechanism_identifiable_from_steady_state": unique_ident,
        "scientific_status": "CONDITIONAL" if unique_ident else "NOT_IDENTIFIABLE",
        "source_sheet": "Psy03-D",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-029", "SEP-031", "SEP-119"],
        "bar_increment": 0,
    }
