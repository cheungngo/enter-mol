"""Censoring-aware inference & Turnbull NPMLE (`ALG-CENS-2`), Ville–Freedman anytime-valid e-processes
(`ALG-EPROC-1`), temporal aliasing & winding (`ALG-TAWA-1`), exact 2^n sign-flip permutation tests,
BH-FDR/Holm-FWER multiplicity control, TOST practical equivalence, effect sizes, Wilson intervals,
and Kish effective sample sizes."""

from entermol.statistics.censored import (
    censored_gaussian_nll,
    compare_censoring_treatments,
    fit_censored_gaussian_mle,
    fit_turnbull_interval_npmle,
)
from entermol.statistics.effect_size import cliffs_delta, hedges_g_independent, paired_cohens_dz
from entermol.statistics.eprocess import evaluate_sequential_eprocess
from entermol.statistics.equivalence import tost_paired_equivalence
from entermol.statistics.grouped_bootstrap import (
    effective_sample_size_shared_lineage,
    grouped_paired_bootstrap,
    kendall_ranking_instability,
)
from entermol.statistics.multiplicity import benjamini_hochberg_fdr, holm_bonferroni_fwer
from entermol.statistics.permutation import paired_sign_flip_test
from entermol.statistics.temporal_aliasing import audit_temporal_aliasing_and_winding
from entermol.statistics.uncertainty import kish_effective_sample_size, wilson_proportion_interval

__all__ = [
    "audit_temporal_aliasing_and_winding",
    "benjamini_hochberg_fdr",
    "censored_gaussian_nll",
    "cliffs_delta",
    "compare_censoring_treatments",
    "effective_sample_size_shared_lineage",
    "evaluate_sequential_eprocess",
    "fit_censored_gaussian_mle",
    "fit_turnbull_interval_npmle",
    "grouped_paired_bootstrap",
    "hedges_g_independent",
    "holm_bonferroni_fwer",
    "kendall_ranking_instability",
    "kish_effective_sample_size",
    "paired_cohens_dz",
    "paired_sign_flip_test",
    "tost_paired_equivalence",
    "wilson_proportion_interval",
]
