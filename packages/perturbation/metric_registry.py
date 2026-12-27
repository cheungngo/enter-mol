"""Independent metric profile registry keeping cell-eval (2025) and cell-eval2 (2026) strictly separate."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.perturbation.evidence_records import PerturbationBenchmarkFamily


@dataclass(frozen=True)
class CellularMetricProfile:
    profile_id: str
    name: str
    competition_year: int
    perturbation_class: PerturbationBenchmarkFamily
    assay_platform: str
    evaluation_regime: str
    metrics: tuple[str, ...]
    notes: str


CELLULAR_METRIC_PROFILES: dict[str, CellularMetricProfile] = {
    "METRIC-PROFILE-CELL-EVAL-2025": CellularMetricProfile(
        profile_id="METRIC-PROFILE-CELL-EVAL-2025",
        name="Arc Virtual Cell Challenge cell-eval (v1, 2025)",
        competition_year=2025,
        perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
        assay_platform="Single-cell transcriptomic perturbation v1",
        evaluation_regime="2025_first_round_perturbation_split",
        metrics=("deg_overlap", "pearson_delta_over_control", "mae_expression"),
        notes="2025 competition scoring profile; not interchangeable with 2026 cell-eval2.",
    ),
    "METRIC-PROFILE-CELL-EVAL2-2026": CellularMetricProfile(
        profile_id="METRIC-PROFILE-CELL-EVAL2-2026",
        name="Arc Virtual Cell Challenge cell-eval2 (v2, 2026)",
        competition_year=2026,
        perturbation_class=PerturbationBenchmarkFamily.GENETIC_PERTURBATION,
        assay_platform="CRISPRi knockdown + 10x Flex profiling across 6 unseen cell lines",
        evaluation_regime="zero_shot_unseen_cell_line_transfer_from_basal_ntc",
        metrics=("pds_perturbation_discrimination", "des_differential_expression", "mae_flex_log1p"),
        notes="Evaluates CRISPRi genetic knockdowns in unseen cell contexts; cannot claim small-molecule drug generalization (SEP-031).",
    ),
    "METRIC-PROFILE-TAHOE-CHEM-V1": CellularMetricProfile(
        profile_id="METRIC-PROFILE-TAHOE-CHEM-V1",
        name="Tahoe-100M Chemical Dose-Response Single-Cell Profile",
        competition_year=2026,
        perturbation_class=PerturbationBenchmarkFamily.CHEMICAL_PERTURBATION,
        assay_platform="Mosaic 50 cancer cell lines x 1,100+ small molecules multi-dose",
        evaluation_regime="chemical_perturbation_holdout",
        metrics=("pathway_shift_cosine", "dose_response_concordance", "viability_phenotype_r"),
        notes="Chemical cancer cell-line perturbation profile; distinct from CRISPRi genetic knockdown and clinical efficacy (SEP-030, SEP-031).",
    ),
}
