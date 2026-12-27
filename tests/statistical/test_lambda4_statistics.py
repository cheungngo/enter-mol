from __future__ import annotations

import numpy as np
import pytest

from entermol.core.measurement import Observation, ObservationKind
from entermol.evidence.emol03_reconciliation import MOLECULEACE_8_TARGET_EMOL03_BASELINE
from entermol.statistics.censored import (
    censored_gaussian_nll,
    compare_censoring_treatments,
    fit_censored_gaussian_mle,
)
from entermol.statistics.effect_size import (
    cliffs_delta,
    hedges_g_independent,
    paired_cohens_dz,
)
from entermol.statistics.equivalence import tost_paired_equivalence
from entermol.statistics.grouped_bootstrap import (
    effective_sample_size_shared_lineage,
    grouped_paired_bootstrap,
)
from entermol.statistics.multiplicity import (
    benjamini_hochberg_fdr,
    holm_bonferroni_fwer,
)
from entermol.statistics.permutation import paired_sign_flip_test
from entermol.statistics.uncertainty import (
    kish_effective_sample_size,
    wilson_proportion_interval,
)


@pytest.mark.parametrize("true_mu,true_sigma,censor_thresh", [
    (6.5, 1.2, 5.3),
    (7.0, 0.9, 6.0),
    (5.8, 1.5, 4.8),
    (8.0, 1.0, 7.2),
    (6.0, 1.1, 5.0),
])
def test_censored_gaussian_mle_recovers_parameters_better_than_boundary_substitution(
    true_mu: float,
    true_sigma: float,
    censor_thresh: float,
) -> None:
    rng = np.random.default_rng(1234)
    raw = rng.normal(true_mu, true_sigma, size=180)
    obs: list[Observation] = []
    for v in raw:
        if v <= censor_thresh:
            obs.append(Observation(ObservationKind.LEFT_CENSORED, None, censor_thresh, "pKd", "pKd", "S", "C"))
        else:
            obs.append(Observation(ObservationKind.EXACT, float(v), float(v), "pKd", "pKd", "S", "C"))

    mle = fit_censored_gaussian_mle(obs)
    assert abs(float(mle["mu_mle"]) - true_mu) < 0.25  # type: ignore[arg-type]
    assert abs(float(mle["sigma_mle"]) - true_sigma) < 0.25  # type: ignore[arg-type]

    heldout = rng.normal(true_mu, true_sigma, size=60).tolist()
    cmp_rep = compare_censoring_treatments(obs, heldout)
    # Boundary substitution artificially shrinks variance compared to censored likelihood
    assert abs(float(cmp_rep["naive_coercion_bias_vs_mle"])) > 0.01  # type: ignore[arg-type]


@pytest.mark.parametrize("mu,sigma", [(5.0, 1.0), (6.5, 0.8), (7.5, 1.4), (4.2, 2.0)])
def test_censored_gaussian_nll_finite_and_convex_around_truth(mu: float, sigma: float) -> None:
    obs = [
        Observation(ObservationKind.EXACT, mu - 0.3, mu - 0.3, "pKd", "pKd", "S", "C"),
        Observation(ObservationKind.EXACT, mu + 0.3, mu + 0.3, "pKd", "pKd", "S", "C"),
        Observation(ObservationKind.LEFT_CENSORED, None, mu - 0.5, "pKd", "pKd", "S", "C"),
        Observation(ObservationKind.RIGHT_CENSORED, mu + 0.5, None, "pKd", "pKd", "S", "C"),
        Observation(ObservationKind.INTERVAL, mu - 0.2, mu + 0.2, "pKd", "pKd", "S", "C"),
    ]
    nll_center = censored_gaussian_nll(obs, mu, sigma)
    nll_far = censored_gaussian_nll(obs, mu + 4.0, sigma)
    assert np.isfinite(nll_center)
    assert nll_far > nll_center


def test_exact_2_pow_8_sign_flip_on_moleculeace_8_targets() -> None:
    penalties = [
        float(r["cliff_rmse"]) - float(r["non_cliff_rmse"])  # type: ignore[arg-type]
        for r in MOLECULEACE_8_TARGET_EMOL03_BASELINE
    ]
    res_greater = paired_sign_flip_test(penalties, alternative="greater")
    assert res_greater["permutation_method"] == "exact_sign_flip"
    assert res_greater["possible_assignments"] == 256
    assert res_greater["p_value"] == pytest.approx(1.0 / 256.0, abs=1e-7)

    res_two = paired_sign_flip_test(penalties, alternative="two-sided")
    assert res_two["p_value"] == pytest.approx(2.0 / 256.0, abs=1e-7)


@pytest.mark.parametrize("n_pairs", [4, 5, 6, 7, 8, 9, 10])
def test_exact_sign_flip_enumerates_2_pow_n_assignments(n_pairs: int) -> None:
    diffs = [0.1 * (i + 1) for i in range(n_pairs)]
    out = paired_sign_flip_test(diffs, alternative="greater")
    assert out["possible_assignments"] == (1 << n_pairs)
    assert out["p_value"] == pytest.approx(1.0 / float(1 << n_pairs), abs=1e-7)


@pytest.mark.parametrize(
    "pvals",
    [
        [0.001, 0.01, 0.03, 0.20, 0.80],
        [0.04, 0.045, 0.049, 0.051],
        [0.0001, 0.002, 0.50, 0.90],
        [0.10, 0.20, 0.30, 0.40],
        [0.005, 0.005, 0.005],
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    ],
)
def test_bh_fdr_and_holm_fwer_ordering_invariants(pvals: list[float]) -> None:
    bh = benjamini_hochberg_fdr(pvals, alpha=0.05)
    holm = holm_bonferroni_fwer(pvals, alpha=0.05)
    q_bh = list(bh["q_values"])  # type: ignore[arg-type]
    p_holm = list(holm["adjusted_p_values"])  # type: ignore[arg-type]
    # Holm FWER is at least as conservative as BH FDR on every hypothesis
    for qb, ph, raw_p in zip(q_bh, p_holm, pvals):
        assert raw_p - 1e-12 <= float(qb) <= float(ph) + 1e-12 <= 1.0 + 1e-12


@pytest.mark.parametrize(
    "diffs,margin,expect_equiv",
    [
        ([0.0047, 0.0045, 0.0049, 0.0046, 0.0048, 0.0047], 0.05, True),   # EMOL03vG within 0.05 kcal/mol precision
        ([0.0047, 0.0045, 0.0049, 0.0046, 0.0048, 0.0047], 0.002, False), # Outside tight 0.002 margin
        ([-0.01, 0.01, -0.005, 0.005, 0.0, 0.002, -0.002], 0.05, True),
        ([0.12, 0.15, 0.11, 0.14, 0.13, 0.16], 0.05, False),
        ([-0.4, 0.5, -0.6, 0.4, -0.5, 0.6], 0.05, False),                 # Nonsignificant != equivalent (SEP-063)
    ],
)
def test_tost_paired_equivalence_distinguishes_equivalence_from_underpowered_noise(
    diffs: list[float],
    margin: float,
    expect_equiv: bool,
) -> None:
    res = tost_paired_equivalence(diffs, equivalence_margin=margin, alpha=0.05)
    assert bool(res["equivalent"]) is expect_equiv


@pytest.mark.parametrize(
    "a,b,expected_cliff_sign",
    [
        ([8.0, 8.5, 9.0, 9.5], [5.0, 5.5, 6.0, 6.5], 1),
        ([5.0, 5.5, 6.0, 6.5], [8.0, 8.5, 9.0, 9.5], -1),
        ([7.0, 7.0, 7.0, 7.0], [7.0, 7.0, 7.0, 7.0], 0),
        ([6.1, 6.2, 6.3, 6.4, 6.5], [5.1, 5.2, 5.3, 5.4, 5.5], 1),
    ],
)
def test_effect_sizes_cohens_dz_hedges_g_and_cliffs_delta(
    a: list[float],
    b: list[float],
    expected_cliff_sign: int,
) -> None:
    cd = cliffs_delta(a, b)
    assert -1.0 <= cd <= 1.0
    if expected_cliff_sign > 0:
        assert cd > 0.9
        assert hedges_g_independent(a, b) > 1.5
        assert paired_cohens_dz([x - y + 0.01 * i for i, (x, y) in enumerate(zip(a, b))]) > 1.0
    elif expected_cliff_sign < 0:
        assert cd < -0.9
        assert hedges_g_independent(a, b) < -1.5
    else:
        assert cd == pytest.approx(0.0)


@pytest.mark.parametrize(
    "k,n",
    [(0, 10), (10, 10), (5, 10), (735, 1000), (1, 50), (49, 50), (90, 100), (25, 40)],
)
def test_wilson_score_proportion_interval_bounds(k: int, n: int) -> None:
    lo, hi = wilson_proportion_interval(k, n, confidence=0.95)
    phat = k / float(n)
    assert 0.0 <= lo <= phat + 1e-12
    assert phat - 1e-12 <= hi <= 1.0
    assert lo < hi


@pytest.mark.parametrize(
    "weights,expected_neff",
    [
        ([1.0, 1.0, 1.0, 1.0, 1.0], 5.0),
        ([10.0, 10.0, 10.0, 10.0], 4.0),
        ([100.0, 1e-6, 1e-6, 1e-6], 1.0),
        ([1.0, 2.0, 1.0, 2.0], 36.0 / 10.0),
    ],
)
def test_kish_effective_sample_size_and_cluster_bootstrap(weights: list[float], expected_neff: float) -> None:
    assert kish_effective_sample_size(weights) == pytest.approx(expected_neff, rel=1e-4)
    neff_lin = effective_sample_size_shared_lineage(4, assumed_rho=0.5)
    assert 1.0 <= neff_lin <= 4.0
    boot = grouped_paired_bootstrap(
        {"T1": [0.20, 0.25], "T2": [0.15, 0.23], "T3": [0.17, 0.24]},
        repetitions=100,
        seed=11,
    )
    assert float(boot["estimate"]) > 0.1
