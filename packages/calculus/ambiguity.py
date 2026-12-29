"""EMC-VI / Algorithm D — Enter Molecular Ambiguity Bounds (EMAB 2.1, `ALG-011`..`ALG-013`, `UPG-04`).

Implements:
- Equal-prior AND arbitrary imbalanced-prior (`pi_0`, `pi_1`) Neyman–Pearson / Helstrom Bayes risk (`Oai122-B`).
- Assouad d-hypercube combinatorial R-group SAR minimax site-attribution lower bound (`Math02-C`).
- Congeneric lineage tree broadcast Kesten–Stigum threshold (`Math02-B`) and common-mode ancestor assay
  noise floor (`Oai229-B`, `Oai229-D`, `SEP-104`).
- Unbinned Kolmogorov–Smirnov and 1-Wasserstein distances with DKW finite-sample confidence bands (`SEP-090`).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from entermol.core.schemas.lifted import EpistemicInvariantError


def validate_distribution(values: list[float] | np.ndarray) -> np.ndarray:
    """Strictly validate a 1-D finite non-negative probability vector summing to 1 (`ALG-012`)."""
    try:
        p = np.asarray(values, dtype=np.float64)
    except Exception as exc:
        raise EpistemicInvariantError(f"Could not convert distribution to float array: {exc}") from exc

    if p.ndim != 1 or p.size == 0:
        raise EpistemicInvariantError("Expected a non-empty 1-D probability vector.")
    if not np.isfinite(p).all():
        raise EpistemicInvariantError("Probabilities must be finite (no NaN or Inf).")
    if np.any(p < 0.0):
        raise EpistemicInvariantError("Negative probabilities are invalid.")

    total = float(np.sum(p))
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-10):
        raise EpistemicInvariantError(f"Probabilities must sum to 1.0 within 1e-10 (got {total}).")

    return p / total


def discrete_tv_ambiguity_bound(
    p0_probs: list[float],
    p1_probs: list[float],
    m_replicates: int = 1,
    prior_p0: float = 0.5,
) -> dict[str, object]:
    """Prior-weighted & equal-prior Bayes discrimination error + IID Hellinger m-replicate minimax lower bound."""
    if isinstance(m_replicates, bool) or not isinstance(m_replicates, int) or m_replicates < 1:
        raise EpistemicInvariantError("Replicate count m_replicates must be a positive integer.")
    if isinstance(prior_p0, bool) or not math.isfinite(prior_p0) or not (0.0 < prior_p0 < 1.0):
        raise EpistemicInvariantError("prior_p0 must lie strictly in (0, 1).")

    p0 = validate_distribution(p0_probs)
    p1 = validate_distribution(p1_probs)
    if p0.size != p1.size:
        raise EpistemicInvariantError(f"Distribution support size mismatch: {p0.size} != {p1.size}.")

    pi0 = float(prior_p0)
    pi1 = 1.0 - pi0
    tv = 0.5 * float(np.sum(np.abs(p0 - p1)))
    e_star_equal = 0.5 * (1.0 - tv)

    # Exact prior-weighted classical Helstrom / Neyman-Pearson Bayes risk: sum_y min(pi0*P0(y), pi1*P1(y))
    e_star_prior = float(np.sum(np.minimum(pi0 * p0, pi1 * p1)))
    majority_baseline = min(pi0, pi1)
    trivial_majority_regime = math.isclose(e_star_prior, majority_baseline, abs_tol=1e-12)

    affinity = float(np.sum(np.sqrt(p0 * p1)))
    affinity_m = min(1.0, max(0.0, affinity)) ** m_replicates
    tv_upper_m = math.sqrt(max(0.0, 1.0 - affinity_m * affinity_m))
    min_error_m_lower_bound = 0.5 * (1.0 - tv_upper_m)
    # Prior-weighted m-replicate Hellinger lower bound: pi0*pi1 * rho^{2m} <= e*_pi,m (or exact Kraft inequality)
    prior_m_lower_bound = min(majority_baseline, pi0 * pi1 * (affinity_m * affinity_m))

    is_equal = math.isclose(pi0, 0.5, abs_tol=1e-12)
    rules = ["SEP-088", "SEP-089"]
    if not is_equal:
        rules.append("SEP-104")

    return {
        "algorithm": "EMAB",
        "emc_branch": "EMC-VI",
        "enter_principles": ["Math02-B", "Math02-C", "Oai122-B"],
        "total_variation_distance": tv,
        "hellinger_affinity": affinity,
        "equal_prior_bayes_error": e_star_equal,
        "prior_p0": pi0,
        "prior_p1": pi1,
        "prior_weighted_bayes_error": e_star_prior,
        "majority_class_baseline_error": majority_baseline,
        "trivial_majority_classifier_regime": trivial_majority_regime,
        "minimax_error_lower_bound": e_star_equal,
        "exact_minimax_error": None,
        "prior_assumption": "EQUAL_PRIORS" if is_equal else "DECLARED_UNEQUAL_PRIORS",
        "single_observation_min_bayes_error": e_star_equal if is_equal else e_star_prior,
        "m_replicates": m_replicates,
        "replicate_independence_assumption": "IID_OBSERVATIONS",
        "m_replicate_min_bayes_error_lower_bound": min_error_m_lower_bound,
        "m_replicate_prior_weighted_lower_bound": prior_m_lower_bound,
        "indistinguishable": tv < 1e-12,
        "applicable_rules": rules,
    }


def assouad_hypercube_sar_lower_bound(
    neighbor_hellinger_affinities: list[float],
    dimension_d: int | None = None,
) -> dict[str, object]:
    """`Math02-C` Assouad minimax Hamming site-attribution lower bound on a d-site R-group SAR hypercube."""
    if not neighbor_hellinger_affinities:
        raise EpistemicInvariantError("neighbor_hellinger_affinities must be non-empty.")
    affs = [float(a) for a in neighbor_hellinger_affinities]
    if any(not math.isfinite(a) or not (0.0 <= a <= 1.0) for a in affs):
        raise EpistemicInvariantError("Each Hellinger affinity must lie in [0, 1].")
    d = len(affs) if dimension_d is None else int(dimension_d)
    if isinstance(dimension_d, bool) or d < 1:
        raise EpistemicInvariantError("dimension_d must be a positive integer.")

    # For adjacent vertices u ~_1 v: 1 - TV(P_u, P_v) >= 1 - sqrt(1 - Aff(P_u, P_v)^2)
    min_aff = min(affs)
    per_site_floor = 0.5 * (1.0 - math.sqrt(max(0.0, 1.0 - min_aff * min_aff)))
    hamming_minimax_floor = float(d) * per_site_floor

    return {
        "algorithm": "EMAB_ASSOUAD_HYPERCUBE",
        "dimension_d": d,
        "min_neighbor_hellinger_affinity": min_aff,
        "per_site_error_lower_bound": per_site_floor,
        "minimax_expected_hamming_error_lower_bound": hamming_minimax_floor,
        "source_sheet": "Math02-C",
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-089", "SEP-104"],
        "bar_increment": 0,
    }


def audit_lineage_tree_broadcast_ambiguity(
    branching_factor: int,
    step_correlation: float,
    root_assay_fidelity: float = 1.0,
    depth: int = 1,
    alphabet_size_q: int = 2,
) -> dict[str, object]:
    """`Math02-B`, `Oai229-B`, `Oai229-D`: Congeneric lineage tree broadcast & common-mode ancestor error floor."""
    if isinstance(branching_factor, bool) or branching_factor < 1:
        raise EpistemicInvariantError("branching_factor must be an integer >= 1.")
    if isinstance(depth, bool) or depth < 1 or isinstance(alphabet_size_q, bool) or alphabet_size_q < 2:
        raise EpistemicInvariantError("depth >= 1 and alphabet_size_q >= 2 required.")
    if not (math.isfinite(step_correlation) and -1.0 <= step_correlation <= 1.0):
        raise EpistemicInvariantError("step_correlation must lie in [-1, 1].")
    if not (math.isfinite(root_assay_fidelity) and 0.0 <= root_assay_fidelity <= 1.0):
        raise EpistemicInvariantError("root_assay_fidelity must lie in [0, 1].")

    ks_parameter = float(branching_factor) * (step_correlation ** 2)
    supercritical = ks_parameter > 1.0
    single_path_decay = (step_correlation ** 2) ** depth
    common_mode_floor = (float(alphabet_size_q - 1) / float(alphabet_size_q)) * (1.0 - root_assay_fidelity)

    abs_lam = max(abs(step_correlation), 1e-12)
    indep_leaf_query_scale = abs_lam ** (-2 * depth)
    corr_leaf_query_scale = abs_lam ** (-depth)

    return {
        "algorithm": "EMAB_LINEAGE_TREE",
        "branching_factor": branching_factor,
        "step_correlation": step_correlation,
        "depth": depth,
        "kesten_stigum_parameter": ks_parameter,
        "above_kesten_stigum_threshold": supercritical,
        "single_path_information_retention_bound": single_path_decay,
        "common_mode_ancestor_error_floor": common_mode_floor,
        "independent_leaf_sample_scaling": indep_leaf_query_scale,
        "correlated_leaf_sample_scaling": corr_leaf_query_scale,
        "source_sheets": ["Math02-B", "Oai229-B", "Oai229-D"],
        "transfer_status": "ANALOGY_DECLARED",
        "applicable_rules": ["SEP-061", "SEP-104"],
        "bar_increment": 0,
    }


def unbinned_empirical_ambiguity_audit(
    samples_h0: list[float],
    samples_h1: list[float],
    alpha: float = 0.05,
) -> dict[str, object]:
    """Binning-free 1D Kolmogorov–Smirnov & 1-Wasserstein distance audit with exact DKW finite-sample band."""
    x0 = np.asarray(samples_h0, dtype=np.float64)
    x1 = np.asarray(samples_h1, dtype=np.float64)
    if x0.ndim != 1 or x1.ndim != 1 or x0.size < 2 or x1.size < 2:
        raise EpistemicInvariantError("unbinned_empirical_ambiguity_audit requires 1-D samples of length >= 2.")
    if not (np.isfinite(x0).all() and np.isfinite(x1).all()):
        raise EpistemicInvariantError("Samples must be finite.")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise EpistemicInvariantError("alpha must lie in (0, 1).")

    ks_res = ks_2samp(x0, x1)
    d_ks = float(ks_res.statistic)
    w1 = float(wasserstein_distance(x0, x1))

    # Two-sample DKW triangle union bound at level alpha (alpha/2 per empirical CDF)
    rad0 = math.sqrt(math.log(4.0 / alpha) / (2.0 * float(x0.size)))
    rad1 = math.sqrt(math.log(4.0 / alpha) / (2.0 * float(x1.size)))
    ks_lo = max(0.0, d_ks - rad0 - rad1)
    ks_hi = min(1.0, d_ks + rad0 + rad1)
    # Since D_KS <= TV(P0, P1), 0.5*(1 - TV) <= 0.5*(1 - D_KS) gives an upper bound on threshold error
    best_threshold_error_upper = 0.5 * (1.0 - ks_lo)

    return {
        "algorithm": "EMAB_UNBINNED",
        "n_h0": int(x0.size),
        "n_h1": int(x1.size),
        "ks_distance": d_ks,
        "ks_pvalue": float(ks_res.pvalue),
        "dkw_ks_confidence_band": [ks_lo, ks_hi],
        "wasserstein_1_distance": w1,
        "threshold_classifier_error_upper_bound": best_threshold_error_upper,
        "binning_sensitive": False,
        "applicable_rules": ["SEP-089", "SEP-090", "SEP-104"],
        "bar_increment": 0,
    }


def empirical_sample_ambiguity_bound(
    samples_h0: list[float],
    samples_h1: list[float],
    n_bins: int = 12,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, object]:
    """Exploratory histogram plug-in TV ambiguity estimator paired with unbinned KS/W1 metrics (`ALG-013`, `SEP-090`)."""
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 2:
        raise EpistemicInvariantError("n_bins must be an integer >= 2.")
    if isinstance(n_bootstrap, bool) or not isinstance(n_bootstrap, int) or n_bootstrap < 1:
        raise EpistemicInvariantError("n_bootstrap must be a positive integer >= 1.")

    x0 = np.asarray(samples_h0, dtype=np.float64)
    x1 = np.asarray(samples_h1, dtype=np.float64)
    if x0.ndim != 1 or x1.ndim != 1 or x0.size < 4 or x1.size < 4:
        raise EpistemicInvariantError("empirical_sample_ambiguity_bound requires 1-D samples of length >= 4.")
    if not (np.isfinite(x0).all() and np.isfinite(x1).all()):
        raise EpistemicInvariantError("Non-finite observations in empirical_sample_ambiguity_bound.")

    unbinned = unbinned_empirical_ambiguity_audit(samples_h0, samples_h1)
    lo = float(min(np.min(x0), np.min(x1)))
    hi = float(max(np.max(x0), np.max(x1)))
    if hi <= lo:
        return {
            "algorithm": "EMAB",
            "emc_branch": "EMC-VI",
            "n_h0": int(x0.size),
            "n_h1": int(x1.size),
            "n_bins": n_bins,
            "bin_edges": [lo, hi],
            "estimated_tv": 0.0,
            "estimated_min_bayes_error": 0.5,
            "min_bayes_error_ci95": [0.5, 0.5],
            "unbinned_ks_distance": unbinned["ks_distance"],
            "unbinned_wasserstein_1": unbinned["wasserstein_1_distance"],
            "distribution_estimated": True,
            "estimation_method": "HISTOGRAM_PLUGIN",
            "observation_contract": "BINNED_SAMPLE",
            "population_guarantee": False,
            "binning_sensitive": True,
            "interval_method": "PERCENTILE_BOOTSTRAP",
            "interval_coverage_verified": False,
            "prior_assumption": "EQUAL_PRIORS",
            "applicable_rules": ["SEP-089", "SEP-090"],
        }

    edges = np.linspace(lo - 1e-9, hi + 1e-9, n_bins + 1)

    def _hist_e_star(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
        c0, _ = np.histogram(a, bins=edges)
        c1, _ = np.histogram(b, bins=edges)
        p0 = c0.astype(np.float64) / float(a.size)
        p1 = c1.astype(np.float64) / float(b.size)
        tv_hat = 0.5 * float(np.sum(np.abs(p0 - p1)))
        return tv_hat, 0.5 * (1.0 - tv_hat)

    tv_pt, err_pt = _hist_e_star(x0, x1)
    rng = np.random.default_rng(seed)
    boot_errs: list[float] = []
    for _ in range(n_bootstrap):
        b0 = rng.choice(x0, size=x0.size, replace=True)
        b1 = rng.choice(x1, size=x1.size, replace=True)
        _, eb = _hist_e_star(b0, b1)
        boot_errs.append(eb)

    ci_lo, ci_hi = float(np.quantile(boot_errs, 0.025)), float(np.quantile(boot_errs, 0.975))
    return {
        "algorithm": "EMAB",
        "emc_branch": "EMC-VI",
        "n_h0": int(x0.size),
        "n_h1": int(x1.size),
        "n_bins": n_bins,
        "bin_edges": [float(e) for e in edges.tolist()],
        "estimated_tv": tv_pt,
        "estimated_min_bayes_error": err_pt,
        "min_bayes_error_ci95": [ci_lo, ci_hi],
        "unbinned_ks_distance": unbinned["ks_distance"],
        "unbinned_wasserstein_1": unbinned["wasserstein_1_distance"],
        "distribution_estimated": True,
        "estimation_method": "HISTOGRAM_PLUGIN",
        "observation_contract": "BINNED_SAMPLE",
        "population_guarantee": False,
        "binning_sensitive": True,
        "interval_method": "PERCENTILE_BOOTSTRAP",
        "interval_coverage_verified": False,
        "prior_assumption": "EQUAL_PRIORS",
        "applicable_rules": ["SEP-089", "SEP-090"],
    }
