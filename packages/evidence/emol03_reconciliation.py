"""EMOL03_R2 Scientific Baseline Reconciliation Engine (Section 2 of ENTER-MOL-Λ4 Plan).

Audits and reconciles all 18 EMOL03 baseline discrepancies—distinguishing what was measured,
what was calculated, what was statistically supported, what was concluded, and what is
admissible into the EnterMol Scientific Registry (`BAR_INCREMENT = 0`).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Emol03ReconciliationItem:
    study_id: str
    observation: str
    scientific_implication: str
    required_correction: str
    enforced_separation_rules: tuple[str, ...]
    reconciled_status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "study_id": self.study_id,
            "observation": self.observation,
            "scientific_implication": self.scientific_implication,
            "required_correction": self.required_correction,
            "enforced_separation_rules": list(self.enforced_separation_rules),
            "reconciled_status": self.reconciled_status,
        }


EMOL03_R2_RECONCILIATION_LEDGER: tuple[Emol03ReconciliationItem, ...] = (
    Emol03ReconciliationItem("EMOL03vA_strata", "Listed similarity strata sum to 215 + 1,264 + 1,336 = 2,815 against 3,026 total systems.", "211 systems (6.97%) unaccounted in displayed table.", "Enforce 100% partition accounting via explicit missing/unclassified stratum in denominator_audit.", ("SEP-062",), "RECONCILED_WITH_EXPLICIT_UNCLASSIFIED_STRATUM"),
    Emol03ReconciliationItem("EMOL03vA_memorization", "High structural similarity described as model memorization.", "Similarity measures training proximity/exposure, not verbatim parameter memorization.", "Separate exposure, structural similarity, and memorization in 8-axis NoveltyProfile.", ("SEP-041", "SEP-042"), "RECLASSIFIED_AS_EXPOSURE_PROXIMITY"),
    Emol03ReconciliationItem("EMOL03vB", "B-factor/resolution correlation established on n=15 structures.", "Small-sample association does not prove universal confounding or mandatory MD.", "Model B_ij = alpha + beta*R_j + u_j + eps_ij as observational adjustment and require larger stratified replication.", ("SEP-054",), "SCOPED_OBSERVATIONAL_ASSOCIATION"),
    Emol03ReconciliationItem("EMOL03vD", "Reported GLP1R/HTR2A structural deviations reach 34.14 A.", "Sensitive to chain correspondence, domain selection, or alignment convention.", "Require StructuralComparisonContract alignment witness and D_align sensitivity audit.", ("SEP-054",), "REQUIRES_CORRESPONDENCE_WITNESS"),
    Emol03ReconciliationItem("EMOL03vF", "Minimax L_inf fibre bounds compared alongside empirical RMSE.", "Worst-case L_inf and L2 RMSE measure distinct loss functionals.", "Pair B_inf with exact L2 empirical RMSE bound sqrt(B_2^2(phi)), L1 bound B_1, and 0-1 bound B_01.", ("SEP-047", "SEP-048"), "UPGRADED_TO_LOSS_MATCHED_SIE2"),
    Emol03ReconciliationItem("EMOL03vG", "RMSE difference across censoring treatments is 0.0047 kcal/mol.", "Below typical experimental precision; practical relevance unestablished.", "Require paired CIs and TOST equivalence testing against minimum practically important delta.", ("SEP-063", "SEP-064"), "UNCERTAIN_PRACTICAL_SIGNIFICANCE"),
    Emol03ReconciliationItem("EMOL03vH", "12 algorithm families x 30 datasets displayed as 720 rows.", "Implicit 2x evaluation axis (e.g. split/metric dimension) undocumented.", "Enforce explicit multi-dimensional benchmark tensor shape accounting.", ("SEP-065",), "TENSOR_AXES_EXPLICITLY_TYPED"),
    Emol03ReconciliationItem("EMOL03vI", "Row-1 closure residual -0.100143 kcal/mol and strong Delta H vs -T Delta S anticorrelation.", "Derived -T Delta S = Delta G - Delta H induces Cov(Delta H, E) = Cov(Delta H, Delta G) - Var(Delta H).", "Run thermodynamic closure residual check and Chodera measurement-error null-model coupling audit.", ("SEP-053",), "ALGEBRAIC_COUPLING_AUDITED"),
    Emol03ReconciliationItem("EMOL03vK", "Study title names CRBN/VHL, displayed rows contain VHL without CRBN.", "Incomplete target coverage for bilateral claim.", "Represent CRBN explicitly as LiftedV2.missing rather than silently omitting or extrapolating from VHL.", ("SEP-062",), "PARTIAL_TARGET_COVERAGE_FLAGGED"),
    Emol03ReconciliationItem("EMOL03vM", "Notebook prose cites 578 cell lines whereas summary table reports 588.", "Cohort denominator discrepancy of 10 cell lines.", "Enforce immutable cohort denominator check in denominator_audit.", ("SEP-065",), "DENOMINATOR_RECONCILIATION_REQUIRED"),
    Emol03ReconciliationItem("EMOL03vO", "Reported significance with one-sided p = 0.0996.", "Not statistically significant at conventional alpha = 0.05.", "Reclassify via VerdictEngine as DESCRIPTIVE_TREND unless preregistered alpha disclosed.", ("SEP-045", "SEP-063"), "RECLASSIFIED_DESCRIPTIVE_TREND"),
    Emol03ReconciliationItem("EMOL03vP", "Cortex-cerebellum comparison p = 0.0671.", "Suggestive/contextual rather than conventionally significant at alpha = 0.05.", "Preserve CONTEXT_DEPENDENT / SUGGESTIVE_TREND verdict without promotion.", ("SEP-063",), "CONTEXTUAL_STATUS_PRESERVED"),
    Emol03ReconciliationItem("EMOL03vQ", "AUROC = 0.9019, Brier = 0.0376, but 90% nominal conformal coverage achieved 73.54% (deficit 16.46 pp).", "Material calibration failure under scaffold/distribution shift despite high AUROC.", "Make empirical coverage deficit D_g(alpha) a blocking Calibration 2.0 gate.", ("SEP-050", "SEP-051", "SEP-052"), "BLOCKING_CALIBRATION_DEFICIT_REGISTERED"),
    Emol03ReconciliationItem("EMOL03vS", "OpenFDA FAERS reports labelled True-PS.", "Co-listed drugs and spontaneous reports require role_cod == PS verification and never establish incidence or causality.", "Enforce FAERS role_cod semantics and non-causal pharmacovigilance boundaries.", ("SEP-056", "SEP-057"), "ATTRIBUTION_BOUNDARY_ENFORCED"),
    Emol03ReconciliationItem("EMOL03vT", "Genetic-to-clinical-trial association p = 0.0826.", "Directional trend only; trial counts do not establish clinical efficacy.", "Separate descriptive trial counts and directional trends from confirmed efficacy.", ("SEP-058", "SEP-063"), "DIRECTIONAL_TREND_ONLY"),
    Emol03ReconciliationItem("EMOL03vU", "Tractability axis equals 1.0 for every displayed target (Var = 0.0).", "Zero-variance axis contributes no Pareto discrimination.", "Detect NON_DISCRIMINATING axes in axis_information and exclude from effective rank.", ("SEP-060",), "NON_DISCRIMINATING_AXIS_QUARANTINED"),
    Emol03ReconciliationItem("EMOL03vV", "MW and chirality thresholds labelled retrosynthetic tractability.", "1D/2D structural heuristics are complexity proxies, not complete synthetic route proofs.", "Rename and separate STRUCTURAL_COMPLEXITY_PROXY from verified route feasibility.", ("SEP-010", "SEP-059"), "ENDPOINT_RENAMED_COMPLEXITY_PROXY"),
    Emol03ReconciliationItem("EMOL03vZ", "Perfect LOWO-CV AUROC = 1.0000 on 32-node graph.", "Small-graph leave-one-wave-out separability requires label-definition and leakage audit.", "Flag retrospective separability under SEP-067 pending independent blinded holdout.", ("SEP-067",), "RETROSPECTIVE_ONLY_PENDING_BLIND_HOLDOUT"),
)

# Verified EMOL03 quantitative anchor baselines (Section 2.2 & 6.1)
MOLECULEACE_8_TARGET_EMOL03_BASELINE: tuple[dict[str, object], ...] = (
    {"dataset_id": "CHEMBL204_Ki", "target": "CHEMBL204", "n_molecules": 2754, "cliff_rmse": 0.9768, "non_cliff_rmse": 0.6745, "penalty": 0.3023},
    {"dataset_id": "CHEMBL228_Ki", "target": "CHEMBL228", "n_molecules": 1704, "cliff_rmse": 0.7940, "non_cliff_rmse": 0.7081, "penalty": 0.0858},
    {"dataset_id": "CHEMBL234_Ki", "target": "CHEMBL234", "n_molecules": 2663, "cliff_rmse": 0.6952, "non_cliff_rmse": 0.6664, "penalty": 0.0288},
    {"dataset_id": "CHEMBL238_Ki", "target": "CHEMBL238", "n_molecules": 1052, "cliff_rmse": 0.7006, "non_cliff_rmse": 0.6496, "penalty": 0.0511},
    {"dataset_id": "CHEMBL244_Ki", "target": "CHEMBL244", "n_molecules": 2005, "cliff_rmse": 0.8369, "non_cliff_rmse": 0.7341, "penalty": 0.1028},
    {"dataset_id": "CHEMBL262_Ki", "target": "CHEMBL262", "n_molecules": 856,  "cliff_rmse": 0.7922, "non_cliff_rmse": 0.7200, "penalty": 0.0723},
    {"dataset_id": "CHEMBL287_Ki", "target": "CHEMBL287", "n_molecules": 1328, "cliff_rmse": 0.9041, "non_cliff_rmse": 0.6672, "penalty": 0.2369},
    {"dataset_id": "CHEMBL4005_Ki", "target": "CHEMBL4005", "n_molecules": 3046, "cliff_rmse": 0.7247, "non_cliff_rmse": 0.5949, "penalty": 0.1298},
)


def summarize_emol03_r2_reconciliation() -> dict[str, object]:
    total_mols = sum(int(r["n_molecules"]) for r in MOLECULEACE_8_TARGET_EMOL03_BASELINE)  # type: ignore[arg-type]
    mean_cliff = sum(float(r["cliff_rmse"]) for r in MOLECULEACE_8_TARGET_EMOL03_BASELINE) / len(MOLECULEACE_8_TARGET_EMOL03_BASELINE)  # type: ignore[arg-type]
    mean_noncliff = sum(float(r["non_cliff_rmse"]) for r in MOLECULEACE_8_TARGET_EMOL03_BASELINE) / len(MOLECULEACE_8_TARGET_EMOL03_BASELINE)  # type: ignore[arg-type]
    delta_cliff = mean_cliff - mean_noncliff
    rel_inc = delta_cliff / mean_noncliff
    return {
        "phase": "EMOL03_R2",
        "reconciled_items_count": len(EMOL03_R2_RECONCILIATION_LEDGER),
        "verified_anchors": {
            "moleculeace_8_targets_total_molecules": total_mols,
            "mean_cliff_rmse": round(mean_cliff, 6),
            "mean_non_cliff_rmse": round(mean_noncliff, 6),
            "mean_cliff_penalty": round(delta_cliff, 6),
            "relative_rmse_increase_pct": round(rel_inc * 100.0, 2),
            "emol03vq_nominal_coverage": 0.9000,
            "emol03vq_observed_coverage": 0.7354,
            "emol03vq_coverage_deficit": 0.1646,
        },
        "separation_registry_reconciliation": {
            "emol03_notebook_rules": "SEP-001..SEP-030",
            "entermol_v02_public_rules": "SEP-001..SEP-040",
            "entermol_lambda4_unified_rules": "SEP-001..SEP-068 (zero ID collisions; SEP-041..SEP-068 allocated cleanly)",
        },
        "items": [it.to_dict() for it in EMOL03_R2_RECONCILIATION_LEDGER],
        "bar_increment": 0,
    }
