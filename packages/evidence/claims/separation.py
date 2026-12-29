"""One hundred thirty-six executable scientific separation rules (SEP-001..SEP-136) inspired by Enter Calculus Companion."""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from entermol.core.entities.models import EvidenceClass, ModelCard, Prediction, ScientificClaim


@dataclass(frozen=True)
class SeparationRule:
    rule_id: str
    axiom: str
    description: str
    version: int = 1
    severity: str = "BLOCKING"
    source_type: str = "COMPUTATIONAL_ASSERTION"
    prohibited_target: str = "UNSUPPORTED_PROMOTION"
    permitted_target: tuple[str, ...] = field(default_factory=tuple)
    tests: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.rule_id,
            "version": self.version,
            "name": self.axiom,
            "axiom": self.axiom,
            "severity": self.severity,
            "source_type": self.source_type,
            "prohibited_target": self.prohibited_target,
            "permitted_target": list(self.permitted_target),
            "explanation": self.description,
            "tests": list(self.tests),
        }


@dataclass(frozen=True)
class SeparationViolation:
    rule_id: str
    axiom: str
    detail: str
    blocking: bool = True


SEPARATION_RULES: tuple[SeparationRule, ...] = (
    # Preserved v0.1.0 SEP-001 .. SEP-010 unchanged in axiom & meaning
    SeparationRule("SEP-001", "Prediction != Measurement", "Model predictions must never be labeled MEASURED.", 1, "BLOCKING", "MODEL_PREDICTION", "EXPERIMENTAL_MEASUREMENT", ("PREDICTED",), ("test_prediction_is_not_measurement",)),
    SeparationRule("SEP-002", "Confidence != Accuracy", "pLDDT/ipTM measure structural self-consistency, not true RMSD accuracy or binding specificity.", 1, "BLOCKING", "STRUCTURAL_CONFIDENCE", "COORDINATE_ACCURACY_OR_SPECIFICITY", ("STRUCTURAL_PLAUSIBILITY",), ("test_kabsch_alignment_and_posebusters_clash_detection",)),
    SeparationRule("SEP-003", "Affinity estimate != Experimental affinity", "Predicted affinity and binary binding probability must remain separate from wet-lab Kd/IC50.", 1, "BLOCKING", "AFFINITY_HEAD_OUTPUT", "EXPERIMENTAL_KD_IC50", ("PREDICTED_AFFINITY",), ("test_adapters_preserve_boltz_dual_heads_and_license_splits",)),
    SeparationRule("SEP-004", "Structural similarity != Functional equivalence", "High TM-score or scaffold overlap does not establish identical biological activity.", 1, "BLOCKING", "STRUCTURAL_SIMILARITY", "FUNCTIONAL_EQUIVALENCE", ("STRUCTURAL_ALIGNMENT",), ("test_observational_fibre_identifiability_catches_stereoisomer_cliff",)),
    SeparationRule("SEP-005", "Physical validity != Biological activity", "Passing PoseBusters geometry checks does not imply target binding.", 1, "BLOCKING", "POSEBUSTERS_VALIDITY", "BIOLOGICAL_ACTIVITY", ("STERICALLY_VALID_POSE",), ("test_kabsch_alignment_and_posebusters_clash_detection",)),
    SeparationRule("SEP-006", "Simulation stability != Experimental validation", "Short-timescale MD pose retention does not substitute for experimental binding confirmation.", 1, "BLOCKING", "MD_POSE_RETENTION", "EXPERIMENTAL_VALIDATION", ("COMPUTATIONAL_STABILITY",), ("test_physics_conformers_mlip_and_md_drift",)),
    SeparationRule("SEP-007", "Generated explanation != Established mechanism", "Conversational LLM rationales (e.g., TxGemma-Chat) are not mechanistic evidence.", 1, "BLOCKING", "GENERATED_RATIONALE", "BIOLOGICAL_MECHANISM", ("INFERRED_EXPLANATION",), ("test_adapters_preserve_boltz_dual_heads_and_license_splits",)),
    SeparationRule("SEP-008", "Published result != Independently reproduced result", "Author-reported claims remain distinct from independent reproductions.", 1, "BLOCKING", "AUTHOR_REPORTED", "INDEPENDENTLY_REPRODUCED", ("AUTHOR_REPORTED",), ("test_registered_paper_is_not_reproduction",)),
    SeparationRule("SEP-009", "Open-source code != Unrestricted model weights", "Permissive source-code licenses do not guarantee commercial rights to weights or outputs.", 1, "BLOCKING", "OPEN_SOURCE_CODE", "UNRESTRICTED_COMMERCIAL_WEIGHTS", ("AXIS_SEPARATED_LICENSE",), ("test_unknown_license_not_unrestricted",)),
    SeparationRule("SEP-010", "Proposed synthetic route != Successful synthesis", "Template or retrosynthetic paths require wet-lab yield verification.", 1, "BLOCKING", "RETROSYNTHETIC_TEMPLATE", "ISOLATED_SYNTHESIS_YIELD", ("PROPOSED_ROUTE",), ("test_sep_prose_overclaim_detection",)),
    # Frontier 1: Conformational ensembles & dynamics (SEP-011 .. SEP-015)
    SeparationRule("SEP-011", "Generated conformational diversity != experimentally observed conformational diversity", "Model-sampled conformers represent computational hypotheses rather than experimentally observed ensembles.", 1, "BLOCKING", "GENERATED_ENSEMBLE", "EXPERIMENTAL_ENSEMBLE", ("MODEL_GENERATED_STRUCTURAL_DIVERSITY",), ("test_generated_artifact_not_experimental_evidence",)),
    SeparationRule("SEP-012", "Model sampling frequency != calibrated equilibrium probability", "Raw reverse-diffusion sample counts do not represent Boltzmann-calibrated thermodynamic populations.", 1, "BLOCKING", "RAW_SAMPLE_FREQUENCY", "BOLTZMANN_EQUILIBRIUM_PROBABILITY", ("REGISTERED_SAMPLE_STATISTICS",), ("test_sample_frequency_not_equilibrium_probability",)),
    SeparationRule("SEP-013", "Independent ensemble frames != time-ordered molecular dynamics", "Independently denoised ensemble samples carry no temporal ordering or trajectory continuity.", 1, "BLOCKING", "INDEPENDENT_ENSEMBLE_SAMPLES", "TIME_ORDERED_TRAJECTORY", ("UNORDERED_CONFORMATIONAL_SET",), ("test_independent_samples_have_no_time_order",)),
    SeparationRule("SEP-014", "Predicted dynamical behavior != experimentally measured kinetics", "Simulated or emulated transitions do not establish experimental k_on, k_off, or folding rates.", 1, "BLOCKING", "EMULATED_DYNAMICS", "MEASURED_KINETIC_RATE", ("COMPUTATIONAL_TRANSITION_HYPOTHESIS",), ("test_missing_calibration_remains_unknown",)),
    SeparationRule("SEP-015", "A structural state observed in a model output != established biological mechanism", "Sampling a cryptic pocket or rotamer state computationally does not establish allosteric biological mechanism.", 1, "BLOCKING", "SAMPLED_STRUCTURAL_STATE", "ESTABLISHED_ALLOSTERIC_MECHANISM", ("STRUCTURAL_HYPOTHESIS",), ("test_generated_artifact_not_experimental_evidence",)),
    # Frontier 2: Universal atomistic models & DFT (SEP-016 .. SEP-019)
    SeparationRule("SEP-016", "MLIP-predicted energy != DFT reference energy", "Machine-learned interatomic potential predictions remain approximations to quantum-chemical references.", 1, "BLOCKING", "MLIP_PREDICTION", "QUANTUM_CHEMICAL_REFERENCE", ("PREDICTED_POTENTIAL_ENERGY",), ("test_relative_energy_shift_invariance",)),
    SeparationRule("SEP-017", "DFT reference energy != experimental observation", "Density functional theory energies depend on functional/basis choices and are distinct from calorimetric measurements.", 1, "BLOCKING", "DFT_COMPUTATIONAL_REFERENCE", "EXPERIMENTAL_CALORIMETRY", ("COMPUTED_REFERENCE",), ("test_incompatible_reference_blocked",)),
    SeparationRule("SEP-018", "Low average energy error != universal domain validity", "Low aggregate MAE on one chemical subset does not establish accuracy on out-of-domain elements, charges, or crystals.", 1, "BLOCKING", "SUBSET_AGGREGATE_MAE", "UNIVERSAL_CHEMICAL_VALIDITY", ("DOMAIN_SCOPED_ACCURACY",), ("test_missing_reference_not_zero",)),
    SeparationRule("SEP-019", "Agreement with one computational reference != agreement with every level of theory", "Energies and forces computed under distinct DFT functionals, basis sets, or spin conventions are non-interchangeable.", 1, "BLOCKING", "SINGLE_THEORY_AGREEMENT", "CROSS_FUNCTIONAL_EQUIVALENCE", ("HOST_BOUND_AGREEMENT",), ("test_incompatible_reference_blocked",)),
    # Frontier 3: Generative binder & antibody research (SEP-020 .. SEP-023)
    SeparationRule("SEP-020", "Generated design != experimentally established function", "De novo generated binder or antibody sequences require wet-lab expression and binding assays.", 1, "BLOCKING", "GENERATED_SEQUENCE_DESIGN", "EXPERIMENTAL_BINDER_FUNCTION", ("GENERATED_PROPOSAL",), ("test_generative_denominator_incomparability",)),
    SeparationRule("SEP-021", "Agreement between computational models != independent experimental verification", "Refolding a generated design in Chai-1 or AF2 provides computational cross-checking, not experimental proof.", 1, "BLOCKING", "MULTI_MODEL_REFOLD_AGREEMENT", "EXPERIMENTAL_CONFIRMATION", ("COMPUTATIONAL_CONCORDANCE",), ("test_two_model_agreement_not_experimental",)),
    SeparationRule("SEP-022", "Published success percentage != unconditional probability of success", "Reported binder hit rates depend strictly on the evaluated denominator (generated vs filtered vs expressed).", 1, "BLOCKING", "CONDITIONAL_REPORTED_HIT_RATE", "UNCONDITIONAL_SUCCESS_PROBABILITY", ("DENOMINATOR_SCOPED_RATE",), ("test_generative_denominator_incomparability",)),
    SeparationRule("SEP-023", "Public research paper != publicly available checkpoint", "Publishing a generative design study or web demo does not imply open-weight availability.", 1, "BLOCKING", "PUBLISHED_DESIGN_MANUSCRIPT", "OPEN_CHECKPOINT_WEIGHTS", ("AVAILABILITY_SPLIT_RECORD",), ("test_design_registry_availability_split",)),
    # Frontier 4: RLVR chemical reasoning (SEP-024 .. SEP-027)
    SeparationRule("SEP-024", "Verifiable training reward != scientific truth", "Passing deterministic syntactic, formula, or heuristic RL rewards does not establish real-world chemical truth.", 1, "BLOCKING", "RLVR_REWARD_SATISFACTION", "EMPIRICAL_CHEMICAL_TRUTH", ("VERIFIED_CONSTRAINT_OUTPUT",), ("test_rlvr_verifiable_answer_accounting",)),
    SeparationRule("SEP-025", "Generated explanation != mechanistic evidence", "Chain-of-thought chemical reasoning traces are model narratives, not mechanistic or kinetic proof.", 1, "BLOCKING", "CHAIN_OF_THOUGHT_TRACE", "MECHANISTIC_EVIDENCE", ("UNVERIFIED_REASONING_TRACE",), ("test_generated_explanation_not_mechanism",)),
    SeparationRule("SEP-026", "Syntactically valid molecular representation != experimentally validated molecular behavior", "A valence-valid SMILES satisfying formula constraints does not prove stability, synthesizability, or bioactivity.", 1, "BLOCKING", "VALID_SMILES_OUTPUT", "VALIDATED_MOLECULAR_BEHAVIOR", ("SYNTACTICALLY_VALID_CANDIDATE",), ("test_rlvr_verifiable_answer_accounting",)),
    SeparationRule("SEP-027", "Correct benchmark answer != unrestricted real-world generalization", "High score on a held-out chemistry QA split does not establish prospective out-of-distribution discovery.", 1, "BLOCKING", "BENCHMARK_QA_ACCURACY", "PROSPECTIVE_DISCOVERY_VALIDITY", ("BENCHMARK_SCOPED_ACCURACY",), ("test_rlvr_verifiable_answer_accounting",)),
    # Frontier 5: Cellular evidence & virtual cell models (SEP-028 .. SEP-032)
    SeparationRule("SEP-028", "Predicted cellular response != measured cellular response", "Virtual-cell post-perturbation expression predictions remain distinct from single-cell sequencing measurements.", 1, "BLOCKING", "VIRTUAL_CELL_PREDICTION", "MEASURED_TRANSCRIPTOME", ("PREDICTED_PERTURBATION_PROFILE",), ("test_cellular_metric_profile_separation",)),
    SeparationRule("SEP-029", "Transcriptional association != established causal mechanism", "Observed or predicted differential gene expression does not by itself isolate direct molecular target mechanism.", 1, "BLOCKING", "TRANSCRIPTIONAL_SHIFT", "CAUSAL_PATHWAY_MECHANISM", ("OBSERVED_EXPRESSION_SIGNATURE",), ("test_cellular_metric_profile_separation",)),
    SeparationRule("SEP-030", "Cellular response != clinical effectiveness", "In vitro cancer cell-line perturbation shifts do not establish in vivo therapeutic efficacy or safety.", 1, "BLOCKING", "IN_VITRO_CELLULAR_RESPONSE", "CLINICAL_EFFICACY", ("PRECLINICAL_CELLULAR_EVIDENCE",), ("test_bridge_requires_declared_evidence",)),
    SeparationRule("SEP-031", "Genetic perturbation benchmark performance != chemical perturbation benchmark performance", "CRISPRi knockdown generalization (e.g., cell-eval2) cannot automatically claim small-molecule dose-response generalization.", 1, "BLOCKING", "GENETIC_PERTURBATION_BENCHMARK", "CHEMICAL_PERTURBATION_GENERALIZATION", ("MODALITY_SCOPED_CELL_BENCHMARK",), ("test_mvp007_cellular_metric_revision_separation",)),
    SeparationRule("SEP-032", "Performance in a registered cellular context != generalization to every cellular context", "Interpolation within seen cell lines does not establish zero-shot transfer to unseen lineages or primary tissues.", 1, "BLOCKING", "SEEN_CONTEXT_CELL_BENCHMARK", "UNIVERSAL_TISSUE_TRANSFER", ("CONTEXT_BOUND_CELL_EVALUATION",), ("test_mvp007_cellular_metric_revision_separation",)),
    # Frontier 6 & 7: Leakage, lineage, reproducibility, credibility & conjecture pilots (SEP-033 .. SEP-040)
    SeparationRule("SEP-033", "Post-cutoff record != guaranteed absence of training overlap", "Releasing a PDB structure after a model's training cutoff does not exclude homologous targets or analog ligands in training.", 1, "BLOCKING", "TEMPORAL_POST_CUTOFF_STATUS", "ZERO_LEAKAGE_CERTIFICATION", ("TEMPORALLY_POST_CUTOFF_ONLY",), ("test_common_temporal_cohort",)),
    SeparationRule("SEP-034", "Missing training manifest != clean training manifest", "Undisclosed or unavailable training data manifests must remain UNKNOWN rather than VERIFIED_NO_LEAKAGE.", 1, "BLOCKING", "UNKNOWN_TRAINING_INFORMATION", "VERIFIED_NO_LEAKAGE", ("LEAKAGE_STATUS_UNKNOWN",), ("test_unknown_training_cutoff_not_clean",)),
    SeparationRule("SEP-035", "Aggregate correlation != reliable individual resolution", "Moderate global Pearson r (~0.62-0.66) cannot reliably resolve close congeneric analogs within 0.5 kcal/mol.", 1, "BLOCKING", "GLOBAL_BENCHMARK_CORRELATION", "PAIRWISE_CONGENERIC_RESOLUTION", ("COARSE_TRIAGE_ENRICHMENT",), ("test_sep035_aggregate_correlation_vs_local_resolution",)),
    SeparationRule("SEP-036", "Shared model ancestry != independent evidence", "Models sharing training corpora, teacher distillation, or AF2/AF3 architectural trunks do not supply independent evidence.", 1, "BLOCKING", "SHARED_LINEAGE_CONCORDANCE", "INDEPENDENT_REPLICATION", ("CORRELATED_LINEAGE_OBSERVATION",), ("test_shared_lineage_not_independent",)),
    SeparationRule("SEP-037", "Computational reproducibility != scientific correctness", "Bitwise-reproducible execution of a model checkpoint verifies software determinism, not physical or biological truth.", 1, "BLOCKING", "DETERMINISTIC_COMPUTATIONAL_RERUN", "EMPIRICAL_SCIENTIFIC_CORRECTNESS", ("COMPUTATIONALLY_REPRODUCED",), ("test_credibility_non_compensatory_readiness",)),
    SeparationRule("SEP-038", "Context-specific credibility != unrestricted credibility", "Satisfying credibility requirements for retrospective research triage never transfers automatically to clinical or regulatory decisions.", 1, "BLOCKING", "RESEARCH_COU_CREDIBILITY", "CLINICAL_OR_UNRESTRICTED_CREDIBILITY", ("COU_SCOPED_ASSESSMENT",), ("test_research_context_not_clinical_context",)),
    SeparationRule("SEP-039", "Completed evidence checklist != regulatory approval", "Meeting internal EnterMol dossier requirements never constitutes FDA approval, EU AI Act conformity, or clinical validation.", 1, "BLOCKING", "COMPLETE_EVIDENCE_DOSSIER", "REGULATORY_APPROVAL_CLAIM", ("EVIDENCE_REQUIREMENTS_MET",), ("test_dossier_not_regulatory_approval",)),
    SeparationRule("SEP-040", "Interactive conjecture calculation != verified scientific discovery", "Recalculating a mathematical conjecture pilot never increments standing problem bars or promotes evidence status.", 1, "BLOCKING", "CONJECTURE_PILOT_EVALUATION", "VERIFIED_SCIENTIFIC_DISCOVERY", ("NON_PROMOTIONAL_PILOT_OUTPUT",), ("test_mvp009_conjecture_recalculation_zero_bar_increment",)),
    # ENTER-MOL-Λ4 (EMOL04) Separation Rules SEP-041 .. SEP-068 (Section 18)
    SeparationRule("SEP-041", "High similarity != demonstrated memorization", "Structural or sequence similarity to training examples measures proximity/exposure, not verbatim parameter memorization.", 1, "BLOCKING", "HIGH_STRUCTURAL_SIMILARITY", "DEMONSTRATED_MODEL_MEMORIZATION", ("HIGH_EXPOSURE_PROXIMITY",), ("test_novelty_profile_and_sep041_042",)),
    SeparationRule("SEP-042", "No observed training overlap != zero exposure", "Absence of detected overlap in available manifests does not guarantee zero pretraining exposure.", 1, "BLOCKING", "NO_OBSERVED_OVERLAP", "GUARANTEED_ZERO_EXPOSURE", ("NO_OBSERVED_OVERLAP_IN_MANIFEST",), ("test_novelty_profile_and_sep041_042",)),
    SeparationRule("SEP-043", "Dataset existence != dataset execution", "Confirming a dataset URL, header, or metadata checksum (H0) does not establish empirical dataset execution (H3).", 1, "BLOCKING", "H0_METADATA_CONFIRMATION", "H3_EMPIRICAL_EXECUTION", ("H0_METADATA_VERIFIED",), ("test_hardware_honest_execution_levels",)),
    SeparationRule("SEP-044", "Adapter registration != model inference", "Registering an adapter contract or parsing precomputed outputs (H1/H2) is distinct from executing underlying model inference (H3).", 1, "BLOCKING", "ADAPTER_REGISTRATION_OR_IMPORT", "LIVE_CHECKPOINT_INFERENCE", ("H1_OR_H2_ARTIFACT_AUDIT",), ("test_hardware_honest_execution_levels",)),
    SeparationRule("SEP-045", "Successful execution != supported scientific hypothesis", "Passing software pipelines and assertions without runtime errors does not establish empirical support for a scientific hypothesis.", 1, "BLOCKING", "PIPELINE_EXECUTION_PASS", "SUPPORTED_SCIENTIFIC_HYPOTHESIS", ("EXECUTION_VERIFIED_ONLY",), ("test_verdict_engine_separates_execution_from_significance",)),
    SeparationRule("SEP-046", "Exact fibre bound != approximate-neighborhood diagnostic", "Exact zero-distance fibre bounds are mathematical sample certificates, whereas delta > 0 or subsampled moduli are sensitivity diagnostics.", 1, "BLOCKING", "APPROXIMATE_NEIGHBORHOOD_MODULUS", "EXACT_IMPOSSIBILITY_CERTIFICATE", ("EMPIRICAL_SENSITIVITY_DIAGNOSTIC",), ("test_sie2_loss_bounds_and_multiscale_modulus",)),
    SeparationRule("SEP-047", "Worst-case loss != average loss", "Minimax L_infinity fibre bounds B_inf cannot be directly equated with root-mean-square error (RMSE) without L2 bound B_2.", 1, "BLOCKING", "MINIMAX_L_INF_BOUND", "AVERAGE_RMSE_BOUND", ("LOSS_MATCHED_CERTIFICATE",), ("test_sie2_loss_bounds_and_multiscale_modulus",)),
    SeparationRule("SEP-048", "Empirical lower bound != population lower bound", "Within-sample exact fibre SSE/RMSE bounds reflect observed collisions only and are not guaranteed lower bounds on future populations.", 1, "BLOCKING", "SAMPLE_EMPIRICAL_FIBRE_BOUND", "POPULATION_RISK_LOWER_BOUND", ("OBSERVED_SAMPLE_CERTIFICATE",), ("test_sie2_loss_bounds_and_multiscale_modulus",)),
    SeparationRule("SEP-049", "Reduced collisions != improved generalization", "Refining a representation into all singletons eliminates empirical fibre collisions without guaranteeing out-of-sample predictive accuracy.", 1, "BLOCKING", "SINGLETON_FIBRE_REDUCTION", "IMPROVED_TEST_GENERALIZATION", ("REPRESENTATION_REFINEMENT_ONLY",), ("test_representation_gain_flags_singleton_inflation",)),
    SeparationRule("SEP-050", "Nominal coverage != empirical coverage", "Requesting 1 - alpha = 90% conformal coverage does not establish 90% observed coverage under scaffold or covariate shift.", 1, "BLOCKING", "NOMINAL_CONFORMAL_TARGET", "ACHIEVED_EMPIRICAL_COVERAGE", ("EMPIRICALLY_AUDITED_COVERAGE",), ("test_emol03vq_coverage_deficit_and_shift_conformal",)),
    SeparationRule("SEP-051", "Marginal coverage != subgroup coverage", "Adequate pooled marginal coverage can mask severe under-coverage on activity-cliff or minority-scaffold subgroups.", 1, "BLOCKING", "POOLED_MARGINAL_COVERAGE", "WORST_GROUP_CONDITIONAL_COVERAGE", ("GROUP_STRATIFIED_COVERAGE",), ("test_group_conformal_worst_group_deficit",)),
    SeparationRule("SEP-052", "AUROC != probability calibration", "High ranking discrimination (e.g. AUROC > 0.90) does not establish calibrated probabilities or valid prediction-set coverage.", 1, "BLOCKING", "HIGH_AUROC_DISCRIMINATION", "CALIBRATED_UNCERTAINTY", ("DISCRIMINATION_ONLY",), ("test_emol03vq_coverage_deficit_and_shift_conformal",)),
    SeparationRule("SEP-053", "Derived thermodynamic correlation != independent mechanism", "Anticorrelation between Delta H and derived -T Delta S = Delta G - Delta H reflects algebraic variance coupling unless exceeding measurement-error null models.", 1, "BLOCKING", "DERIVED_ENTHALPY_ENTROPY_CORRELATION", "INDEPENDENT_COMPENSATION_MECHANISM", ("ALGEBRAIC_COUPLING_AUDITED",), ("test_thermodynamic_closure_and_chodera_coupling",)),
    SeparationRule("SEP-054", "Structural deviation != experimentally demonstrated dynamics", "Static cross-crystal RMSD or unadjusted B-factor correlations do not establish physiological conformational dynamics without alignment and resolution audits.", 1, "BLOCKING", "UNAUDITED_STATIC_RMSD_OR_BFACTOR", "DEMONSTRATED_CONFORMATIONAL_DYNAMICS", ("ALIGNMENT_WITNESSED_DISCREPANCY",), ("test_alignment_sensitivity_and_bfactor_resolution_audit",)),
    SeparationRule("SEP-055", "Structural alert != demonstrated toxicity", "PAINS or toxicophore substructure matches flag chemical hazard hypotheses rather than dose-dependent in vivo toxicity.", 1, "BLOCKING", "SUBSTRUCTURE_TOXICOPHORE_ALERT", "DEMONSTRATED_IN_VIVO_TOXICITY", ("STRUCTURAL_HAZARD_HYPOTHESIS",), ("test_sep041_to_sep068_catalogue_integrity",)),
    SeparationRule("SEP-056", "Suspect report != primary-suspect attribution", "Co-listed OpenFDA FAERS drug records must verify role_cod == PS rather than treating concomitant/secondary drugs as primary suspects.", 1, "BLOCKING", "FAERS_SUSPECT_CO_LISTING", "VERIFIED_PRIMARY_SUSPECT_ATTRIBUTION", ("ROLE_COD_AUDITED_REPORT",), ("test_transport_genomic_and_faers_boundaries",)),
    SeparationRule("SEP-057", "Drug-event co-occurrence != causal attribution", "Spontaneous adverse-event reporting frequencies or disproportionality ratios cannot establish clinical incidence or causal drug toxicity.", 1, "BLOCKING", "SPONTANEOUS_REPORT_DISPROPORTIONALITY", "CAUSAL_ADVERSE_EVENT_INCIDENCE", ("PHARMACOVIGILANCE_SIGNAL_HYPOTHESIS",), ("test_transport_genomic_and_faers_boundaries",)),
    SeparationRule("SEP-058", "Trial count != clinical efficacy", "Existence or count of registered ClinicalTrials.gov studies measures translational activity, not clinical efficacy or approval.", 1, "BLOCKING", "CLINICAL_TRIAL_COUNT", "DEMONSTRATED_CLINICAL_EFFICACY", ("TRANSLATIONAL_ACTIVITY_INDICATOR",), ("test_transport_genomic_and_faers_boundaries",)),
    SeparationRule("SEP-059", "Structural complexity proxy != demonstrated synthesis feasibility", "Molecular weight, ring, and stereocenter heuristics are structural complexity proxies, not verified multi-step synthetic routes.", 1, "BLOCKING", "MW_CHIRALITY_COMPLEXITY_PROXY", "VERIFIED_RETROSYNTHETIC_TRACTABILITY", ("STRUCTURAL_COMPLEXITY_PROXY",), ("test_emol03_r2_reconciliation_ledger",)),
    SeparationRule("SEP-060", "Pareto membership != validated superiority", "Non-dominated membership on an uncertain or discretized multi-axis frontier does not establish biological superiority.", 1, "BLOCKING", "PARETO_FRONTIER_MEMBERSHIP", "VALIDATED_THERAPEUTIC_SUPERIORITY", ("INTERVAL_NONDOMINATED_CANDIDATE",), ("test_robust_pareto_interval_dominance_and_constant_axis",)),
    SeparationRule("SEP-061", "Shared-lineage analysis != independent replication", "Multiple analyses derived from overlapping datasets, assays, or checkpoints count as correlated support rather than independent replications.", 1, "BLOCKING", "MULTI_STUDY_SHARED_DATASET", "INDEPENDENT_SCIENTIFIC_REPLICATION", ("SHARED_LINEAGE_CORRELATED_SUPPORT",), ("test_mec2_effective_evidence_and_anti_multiplication",)),
    SeparationRule("SEP-062", "Missing evidence != negative evidence", "Unmeasured targets (e.g. missing CRBN data) or absent records represent missingness, not evidence of absence or inactivity.", 1, "BLOCKING", "MISSING_TARGET_EVIDENCE", "EVIDENCE_OF_INACTIVITY", ("EXPLICIT_MISSING_EVIDENCE",), ("test_emol03_r2_reconciliation_ledger",)),
    SeparationRule("SEP-063", "Statistical nonsignificance != equivalence", "Failing to reject H_0 (p >= alpha) does not establish practical equivalence without a formal TOST equivalence bound.", 1, "BLOCKING", "NONSIGNIFICANT_P_VALUE", "ESTABLISHED_EQUIVALENCE", ("INCONCLUSIVE_WITHOUT_TOST",), ("test_tost_equivalence_and_verdict_engine",)),
    SeparationRule("SEP-064", "Statistical significance != practical importance", "Tiny p-values on negligible effect sizes (e.g. 0.0047 kcal/mol below thermal/assay precision) do not establish practical significance.", 1, "BLOCKING", "STATISTICALLY_SIGNIFICANT_TINY_DELTA", "PRACTICALLY_IMPORTANT_IMPROVEMENT", ("BELOW_MINIMUM_IMPORTANT_EFFECT",), ("test_tost_equivalence_and_verdict_engine",)),
    SeparationRule("SEP-065", "Correct arithmetic != valid scientific interpretation", "Exact numerical reproducibility of a formula does not validate an overclaimed causal or clinical narrative built atop it.", 1, "BLOCKING", "VERIFIED_ARITHMETIC_COMPUTATION", "VALID_CAUSAL_INTERPRETATION", ("COMPUTATIONALLY_VERIFIED_STATISTIC",), ("test_verdict_engine_separates_execution_from_significance",)),
    SeparationRule("SEP-066", "Hash verification != scientific reproducibility", "Matching SHA-256 or Merkle digests verifies byte integrity (R1), not independent algorithmic or empirical replication (R5/R6).", 1, "BLOCKING", "R1_CRYPTOGRAPHIC_HASH_MATCH", "R6_EMPIRICAL_SCIENTIFIC_REPLICATION", ("R1_BYTE_INTEGRITY_VERIFIED",), ("test_hardware_honest_execution_levels",)),
    SeparationRule("SEP-067", "Retrospective evaluation != prospective validation", "High performance on frozen historical splits (including LOWO-CV) does not establish prospective blinded discovery performance.", 1, "BLOCKING", "RETROSPECTIVE_CROSS_VALIDATION", "PROSPECTIVE_BLINDED_VALIDATION", ("RETROSPECTIVE_BENCHMARK_RESULT",), ("test_prospective_cliff_firewall",)),
    SeparationRule("SEP-068", "Estimated information gain != observed information gain", "Prior expected Value of Information VOI(e) is an acquisition heuristic, not an observed posterior uncertainty reduction.", 1, "BLOCKING", "EXPECTED_PRIOR_VOI", "OBSERVED_POSTERIOR_PRECISION_GAIN", ("PRIOR_ACQUISITION_PRIORITY",), ("test_information_value_discounts_redundant_lineage",)),
    SeparationRule("SEP-069", "Unmeasured target != Selective or inactive", "Absence of an assay measurement in a compound-target matrix must remain Lifted missing rather than inactive, selective, or safe.", source_type="PARTIAL_TARGET_PANEL", prohibited_target="GLOBAL_SELECTIVITY", permitted_target=("PARTIALLY_CHARACTERIZED_PANEL",)),
    SeparationRule("SEP-070", "Converged curve fit != Identifiable parameters", "High goodness-of-fit on a Hill/4PL/PK curve does not establish individual parameter identifiability when the profile fibre diameter is wide.", source_type="CURVE_FIT_CONVERGENCE", prohibited_target="PARAMETER_IDENTIFIABILITY", permitted_target=("OBSERVED_CURVE_INTERPOLATION",)),
    SeparationRule("SEP-071", "Disconnected assay network != Comparable potency offset", "Relative assay bias cannot be estimated across disconnected compound-assay bipartite components without shared reference standards.", source_type="DISCONNECTED_ASSAY_COMPONENT", prohibited_target="CROSS_ASSAY_RANKING", permitted_target=("WITHIN_COMPONENT_CONTRAST",)),
    SeparationRule("SEP-072", "Ensemble mean summary != Multimodal state recovery", "A scalar ensemble mean or static B-factor cannot recover variance, conformational entropy, or multimodal state populations.", source_type="ENSEMBLE_MEAN_SUMMARY", prohibited_target="MULTIMODAL_STATE_RECOVERY", permitted_target=("FIRST_MOMENT_OBSERVABLE",)),
    SeparationRule("SEP-073", "CYP pathway mention != Clinical phenoconversion", "Mention of a metabolic enzyme in text or a drug label does not establish substrate/inhibitor/inducer direction or clinical phenoconversion.", source_type="PATHWAY_TEXT_MENTION", prohibited_target="CLINICAL_PHENOCONVERSION", permitted_target=("CANDIDATE_INTERACTION_ANNOTATION",)),
    SeparationRule("SEP-074", "Strong genetic association != Resolved pharmacological direction", "Strong GWAS/colocalization/MR target support does not determine whether agonism, antagonism, or degradation is therapeutically beneficial.", source_type="GENETIC_TARGET_ASSOCIATION", prohibited_target="PHARMACOLOGICAL_MODULATION_DIRECTION", permitted_target=("GENETIC_DISEASE_LINK",)),
    SeparationRule("SEP-075", "Network proximity != Causal therapeutic mechanism", "Topological proximity or transitive association edges in an interactome graph do not establish causal intervention efficacy.", source_type="INTERACTOME_PROXIMITY", prohibited_target="CAUSAL_THERAPEUTIC_MECHANISM", permitted_target=("NETWORK_HYPOTHESIS",)),
    SeparationRule("SEP-076", "Unbridged modality score != Cross-modality dominance", "Small molecules, degraders, antibodies, and RNA therapeutics cannot be ranked on a shared scalar axis without an explicit projection bridge.", source_type="MODALITY_SPECIFIC_SCORE", prohibited_target="CROSS_MODALITY_RANKING", permitted_target=("WITHIN_MODALITY_PROFILE",)),
    SeparationRule("SEP-077", "Botanical extract activity != Pure-compound mechanism", "Bioactivity observed for a crude natural-product extract or mixture does not attribute activity to a single constituent without purified validation.", source_type="EXTRACT_BIOACTIVITY", prohibited_target="SINGLE_CONSTITUENT_ATTRIBUTION", permitted_target=("MIXTURE_OBSERVATION",)),
    SeparationRule("SEP-078", "Public patent overlap != Legal freedom-to-operate", "Computational structure overlap against public patent corpora provides prior-art provenance only and never constitutes legal FTO clearance.", source_type="PATENT_COMPOUND_MATCH", prohibited_target="LEGAL_FREEDOM_TO_OPERATE", permitted_target=("PRIOR_ART_PROVENANCE",)),
    SeparationRule("SEP-079", "Noncommuting pipeline order != Order-invariant benchmark", "When standardization, deduplication, censoring, or splitting fail to commute, benchmark conclusions remain pipeline-order sensitive.", source_type="NONCOMMUTING_WORKFLOW", prohibited_target="PIPELINE_INVARIANT_CLAIM", permitted_target=("ORDER_CONDITIONED_RESULT",)),
    SeparationRule("SEP-080", "Partial premise completion != Scientific closure", "High fractional premise completion (D(C) small) never substitutes for the strict Boolean conjunction Closed(C) across all required premises.", source_type="PARTIAL_PREMISE_COMPLETION", prohibited_target="STRICT_SCIENTIFIC_CLOSURE", permitted_target=("PRIORITIZED_CLOSURE_DEFICIT",)),
    # ENTER-MOL-Λ6 (v0.8.1–v0.9.0 Scientific Correctness & Evidence Integrity) SEP-081 .. SEP-100
    SeparationRule("SEP-081", "Missing input != Synthetic fixture", "Missing, misspelled, or unreadable observation files must raise an explicit error and never fall back to synthetic demonstration fixtures.", source_type="MISSING_INPUT_SOURCE", prohibited_target="EMPIRICAL_SCIENTIFIC_CERTIFICATE", permitted_target=("EXPLICIT_FILE_ERROR",)),
    SeparationRule("SEP-082", "Named host != Registered host", "Providing a non-empty host identifier string does not establish that the scientific host is registered in ScientificRegistry.", source_type="UNVERIFIED_HOST_NAME", prohibited_target="REGISTERED_SCIENTIFIC_HOST", permitted_target=("UNREGISTERED_HOST_REFERENCE",)),
    SeparationRule("SEP-083", "Conditional compatibility != Verified compatibility", "A CONDITIONAL host compatibility state cannot satisfy a strict premise check unless the required bridging conditions are explicitly verified.", source_type="CONDITIONAL_HOST_ALIGNMENT", prohibited_target="VERIFIED_HOST_COMPATIBILITY", permitted_target=("CONDITIONAL_HOST_OBSTRUCTION",)),
    SeparationRule("SEP-084", "Censored measurement != Exact measurement", "Left-, right-, or interval-censored assay records (< or > qualifiers) must not be pooled as exact point measurements in point-valued fibre bounds.", source_type="CENSORED_ASSAY_RECORD", prohibited_target="EXACT_POINT_MEASUREMENT", permitted_target=("INTERVAL_OR_EXCLUDED_CENSORED_RECORD",)),
    SeparationRule("SEP-085", "Missing representation != Unique representation", "Rows lacking an explicit representation key must be rejected rather than assigned fabricated singleton keys (K0, X0, O0) that mask collisions.", source_type="MISSING_REPRESENTATION_KEY", prohibited_target="ARTIFICIAL_SINGLETON_FIBRE", permitted_target=("INVALID_OBSERVATION_RECORD",)),
    SeparationRule("SEP-086", "Sample risk contrast != Recoverability deficit", "R*(Y|O) - R*(Y|X) is an empirical risk contrast and may only be reported as a recoverability deficit Delta_rec when sigma(O) subseteq sigma(X) is verified.", source_type="NON_NESTED_RISK_CONTRAST", prohibited_target="BAYES_RECOVERABILITY_DEFICIT", permitted_target=("EMPIRICAL_RISK_CONTRAST",)),
    SeparationRule("SEP-087", "Ordered representation != Nested information", "Assigning representations to rungs R0..R8 does not establish information refinement or non-negative information gain without partition verification.", source_type="CONVENTIONAL_RUNG_ORDER", prohibited_target="VERIFIED_INFORMATION_REFINEMENT", permitted_target=("NON_NESTED_REPRESENTATION_COMPARISON",)),
    SeparationRule("SEP-088", "Rounded display value != Computational value", "Intermediate display rounding must never be fed back into downstream variance, RMSE^2, or Pythagorean identity calculations.", source_type="DISPLAY_ROUNDED_QUANTITY", prohibited_target="DOWNSTREAM_ALGEBRAIC_OPERAND", permitted_target=("FORMATTED_DISPLAY_SUMMARY",)),
    SeparationRule("SEP-089", "Equal-prior Bayes error != Exact minimax error", "(1 - TV(P0, P1))/2 is the equal-prior optimal Bayes error and a minimax lower bound, not the exact randomized minimax error under asymmetric laws.", source_type="EQUAL_PRIOR_BAYES_ERROR", prohibited_target="EXACT_ASYMMETRIC_MINIMAX_ERROR", permitted_target=("EQUAL_PRIOR_BAYES_AND_MINIMAX_LOWER_BOUND",)),
    SeparationRule("SEP-090", "Histogram estimate != Population distribution", "Binned plug-in total-variation estimates depend on discretization boundaries and finite samples and do not establish population discrimination limits.", source_type="HISTOGRAM_PLUGIN_TV", prohibited_target="POPULATION_TV_DISCRIMINATION_LIMIT", permitted_target=("BINNED_SAMPLE_EXPLORATORY_ESTIMATE",)),
    SeparationRule("SEP-091", "Candidate witness != Verified counterexample", "Keyword or study-ID retrieval surfaces candidate counterexample records, which require domain and predicate verification before refuting a claim.", source_type="RETRIEVED_CANDIDATE_WITNESS", prohibited_target="LOGICAL_CLAIM_REFUTATION", permitted_target=("CANDIDATE_WITNESS_FOR_PREDICATE_CHECK",)),
    SeparationRule("SEP-092", "No counterexample found != Universal proof", "Absence of a matching counterexample in a finite registry never proves a universal scientific statement.", source_type="EMPTY_COUNTEREXAMPLE_SEARCH", prohibited_target="UNIVERSAL_CLAIM_PROOF", permitted_target=("NO_REGISTERED_REFUTATION_FOUND",)),
    SeparationRule("SEP-093", "Reported coverage != Verified calibration", "A bare user-supplied scalar coverage figure without provenance counts and run identifiers is USER_REPORTED, not verified calibration evidence.", source_type="UNPROVENANCED_COVERAGE_SCALAR", prohibited_target="VERIFIED_CALIBRATION_PREMISE", permitted_target=("USER_REPORTED_CALIBRATION_SUMMARY",)),
    SeparationRule("SEP-094", "Unperformed audit != Successful audit", "Skipped identity, comparability, or calibration stages must remain UNEVALUATED and never default to VERIFIED in a scientific certificate.", source_type="UNPERFORMED_AUDIT_STAGE", prohibited_target="VERIFIED_AUDIT_STATUS", permitted_target=("UNEVALUATED_STAGE_STATUS",)),
    SeparationRule("SEP-095", "Cached result != Current-input result", "Mutating problem observations or parameters invalidates prior stage caches; certificates must bind all stages to one immutable input snapshot digest.", source_type="STALE_STAGE_CACHE", prohibited_target="CURRENT_SNAPSHOT_CERTIFICATE", permitted_target=("INVALIDATED_CACHE_RECOMPUTATION",)),
    SeparationRule("SEP-096", "Zero empirical error != Zero population uncertainty", "Zero empirical fibre collision loss on a finite sample (e.g. singleton conformer coordinates) does not imply zero out-of-sample uncertainty.", source_type="ZERO_SAMPLE_FIBRE_LOSS", prohibited_target="ZERO_POPULATION_UNCERTAINTY", permitted_target=("SAMPLE_SINGLETON_OBSERVATION",)),
    SeparationRule("SEP-097", "Resolution identifier != Versioned observation contract", "Rung labels such as R1 carry distinct definitions across historical schemas (EMRL/1.0 physchem vs EMRL/2.0 connectivity) and require explicit schema versioning.", source_type="UNVERSIONED_RUNG_LABEL", prohibited_target="CROSS_SCHEMA_REPRESENTATION_EQUIVALENCE", permitted_target=("SCHEMA_VERSIONED_REPRESENTATION",)),
    SeparationRule("SEP-098", "One-minimal witness != Globally smallest witness", "Restarting single-deletion delta debugging guarantees 1-minimality under single-element removal, not global minimum-cardinality witness size.", source_type="ONE_MINIMAL_FAILING_SUBSET", prohibited_target="GLOBAL_MINIMUM_CARDINALITY_WITNESS", permitted_target=("ONE_MINIMAL_COUNTEREXAMPLE_SUBSET",)),
    SeparationRule("SEP-099", "Zero descriptive weight != Optional premise", "Assigning weight w_i = 0 in descriptive deficit D(C) removes prioritization weight only and never exempts a required premise from strict Boolean closure.", source_type="ZERO_WEIGHT_REQUIRED_PREMISE", prohibited_target="EXEMPT_OPTIONAL_PREMISE", permitted_target=("STRICT_BOOLEAN_REQUIRED_PREMISE",)),
    SeparationRule("SEP-100", "Completed computation != Established scientific conclusion", "Successful pipeline execution without runtime exceptions establishes computational completion only, not verified scientific recovery or closure.", source_type="PIPELINE_EXECUTION_COMPLETION", prohibited_target="ESTABLISHED_SCIENTIFIC_CONCLUSION", permitted_target=("TYPED_TRACE_CERTIFICATE_WITH_OBSTRUCTIONS",)),
    # ENTER-MOL-Λ7 (v1.0.0 Extended Enter Calculus Companion Crosswalk) SEP-101 .. SEP-136
    SeparationRule('SEP-101', 'Parametric censored MLE != Distribution-free unbounded-ray potency bound', 'Finite parametric Gaussian censored MLE moments do not establish distribution-free potency bounds when one-sided censored rays lack registered host bounds [a, b].', source_type='PARAMETRIC_CENSORED_MLE', prohibited_target='DISTRIBUTION_FREE_POTENCY_BOUND', permitted_target=('LOWER_FIBRE_BOUND_OR_HOST_BOUNDED_MANSKI_INTERVAL',)),
    SeparationRule('SEP-102', 'Non-nested risk difference != One-way Pythagorean recoverability deficit', 'Raw risk differences R*(Y|O) - R*(Y|X) across non-nested representations must be decomposed via the join lattice X vee O rather than treated as one-way deficits.', source_type='NON_NESTED_REPRESENTATION_PAIR', prohibited_target='ONE_WAY_PYTHAGOREAN_DEFICIT', permitted_target=('JOIN_LATTICE_BIDIRECTIONAL_DEFICIT_PAIR',)),
    SeparationRule('SEP-103', 'Noisy channel law identifiability != Polynomial finite-sample trace recovery', 'Algebraic law identifiability of a deletion or noisy channel does not guarantee practical finite-sample sequence or trace recovery when conditioning explodes.', source_type='CHANNEL_LAW_IDENTIFIABILITY', prohibited_target='POLYNOMIAL_FINITE_SAMPLE_RECOVERY', permitted_target=('CONDITIONING_GATED_STOCHASTIC_CHANNEL_BOUND',)),
    SeparationRule('SEP-104', 'Equal-prior IID replicate decay != Imbalanced-prior or common-mode lineage error', 'Equal-prior (1 - TV)/2 and IID replicate decay cannot replace prior-weighted Helstrom error on low-hit-rate screens or eliminate common-mode ancestor assay noise.', source_type='EQUAL_PRIOR_IID_BOUND', prohibited_target='IMBALANCED_OR_LINEAGE_ERROR_CERTIFICATE', permitted_target=('PRIOR_WEIGHTED_HELSTROM_AND_TREE_LINEAGE_FLOOR',)),
    SeparationRule('SEP-105', 'Global conformal fallback != Valid underpowered Mondrian group coverage', 'When a calibration stratum has n_g < ceil((n_g + 1)(1 - alpha)) feasible rank (n_g < ceil(1/alpha) - 1), silent global quantile substitution does not certify group coverage.', source_type='UNDERPOWERED_STRATUM_GLOBAL_FALLBACK', prohibited_target='VALID_GROUP_CONDITIONAL_CONFORMAL_COVERAGE', permitted_target=('INSUFFICIENT_MONDRIAN_SHOTS_OR_UNINFORMATIVE_SET',)),
    SeparationRule('SEP-106', 'Local score or midpoint check != Ancestor-gated interval Pareto dominance', 'Downstream candidates cannot claim Pareto optimality from midpoint-only axis checks or local scores when upstream DAG prerequisites fail a verification tier.', source_type='MIDPOINT_ONLY_OR_UNGATED_PARETO', prohibited_target='VERIFIED_FRONTIER_DOMINANCE', permitted_target=('ANCESTOR_PROPAGATED_ENDPOINT_AWARE_PARETO',)),
    SeparationRule('SEP-107', 'Additive per-assay VOI sum != Nuisance-projected batch experimental information', 'Summing individual assay VOI scores without projecting out shared nuisance parameters overstates batch experimental information gain.', source_type='ADDITIVE_MARGINAL_VOI_SUM', prohibited_target='NUISANCE_PROJECTED_BATCH_INFORMATION', permitted_target=('SCHUR_COMPLEMENT_FISHER_DESIGN_SCORE',)),
    SeparationRule('SEP-108', 'Topological graph connectedness != Well-conditioned assay contrast stability', 'Algebraic connectedness of a compound-assay bipartite graph does not guarantee stable cross-assay contrast estimation when singular-value coercivity is near zero.', source_type='TOPOLOGICAL_BIPARTITE_CONNECTIVITY', prohibited_target='WELL_CONDITIONED_CROSS_ASSAY_CONTRAST', permitted_target=('COERCIVITY_AND_TARGET_CONDITIONED_CONTRAST',)),
    SeparationRule('SEP-109', 'Coarse-grid Hill fit != Bounded nonlinear parameter fibre', 'Coarse grid scans on 4PL Hill or PKPD curves cannot certify bounded parameter intervals when plateau or Jacobian rank deficiency leaves an open profile ridge.', source_type='COARSE_GRID_CURVE_PROFILE', prohibited_target='BOUNDED_STRUCTURAL_PARAMETER_IDENTIFICATION', permitted_target=('CONTINUATION_PROFILE_AND_LOCAL_JACOBIAN_DIAGNOSTIC',)),
    SeparationRule('SEP-110', 'Single-node global gauge anchor != Disconnected-network potential comparability', 'Anchoring a single reference node across a disconnected perturbation network does not make free-energy potentials comparable across separate connected components.', source_type='DISCONNECTED_FEP_GLOBAL_ANCHOR', prohibited_target='CROSS_COMPONENT_FREE_ENERGY_DIFFERENCE', permitted_target=('COMPONENT_SCOPED_ROBUST_HODGE_POTENTIAL',)),
    SeparationRule('SEP-111', 'Zero-imputed hypercube vertex != Valid higher-order SAR interaction', 'Missing corners in multi-site combinatorial SAR hypercubes must never be zero-imputed to fabricate higher-order epistatic difference terms.', source_type='INCOMPLETE_SAR_HYPERCUBE', prohibited_target='IMPUTED_HIGHER_ORDER_INTERACTION', permitted_target=('OBSERVED_FACE_COCHAIN_OR_UNEVALUATED_VERTEX',)),
    SeparationRule('SEP-112', 'Anytime e-process rejection != Established biological mechanism', 'Crossing a Ville supermartingale threshold under optional stopping certifies sequential statistical rejection under the declared null, not mechanistic proof.', source_type='SEQUENTIAL_EPROCESS_THRESHOLD_CROSSING', prohibited_target='ESTABLISHED_MECHANISTIC_DETECTION', permitted_target=('ANYTIME_VALID_STATISTICAL_REJECTION_ONLY',)),
    SeparationRule('SEP-113', 'Unpaired marginal potency and toxicity != Identified joint selectivity probability', 'Target and off-target marginal distributions measured in unpaired cohorts identify only the Frechet-Hoeffding / Makarov-Ruschendorf coupling interval, not a unique joint law.', source_type='UNPAIRED_MARGINAL_COHORTS', prohibited_target='POINT_IDENTIFIED_JOINT_SELECTIVITY', permitted_target=('FRECHET_HOEFFDING_COUPLING_ENVELOPE',)),
    SeparationRule('SEP-114', 'Symmetric hollow dissimilarity != Isometric Euclidean embeddability', 'Chemical dissimilarity matrices such as raw 1 - Tanimoto cannot be assumed Euclidean-embeddable unless the double-centered Schoenberg Gram matrix is PSD.', source_type='HOLLOW_DISSIMILARITY_MATRIX', prohibited_target='ISOMETRIC_EUCLIDEAN_METRIC_EMBEDDING', permitted_target=('SCHOENBERG_GRAM_AUDITED_DISSIMILARITY',)),
    SeparationRule('SEP-115', 'Multi-exponential curve decomposition != Resolved coalescent kinetic poles', 'Matrix-pencil or multi-compartment kinetic fits do not establish distinct physiological rates when poles lie within the noise perturbation resolution radius.', source_type='NOISY_MULTI_EXPONENTIAL_TRACE', prohibited_target='RESOLVED_MULTI_COMPARTMENT_RATES', permitted_target=('PERTURBATION_GATED_HANKEL_SPECTRUM',)),
    SeparationRule('SEP-116', 'Sequential well difference != Drift-free SAR activity cliff', 'Unbalanced sequential plate or injection differences cannot be attributed to true molecular cooperativity without cancelling linear and quadratic instrument drift.', source_type='UNBALANCED_CHRONOLOGICAL_CONTRAST', prohibited_target='DRIFT_FREE_COOPERATIVE_CLIFF', permitted_target=('ABBA_OR_THUE_MORSE_DRIFT_CANCELLED_CONTRAST',)),
    SeparationRule('SEP-117', 'Low pairwise pose RMSD != Zero closed-loop alignment holonomy', 'Acceptable pairwise subdomain RMSDs across three or more poses do not guarantee global geometric consistency when closed-loop Procrustes holonomy is non-trivial.', source_type='PAIRWISE_SUBDOMAIN_ALIGNMENT', prohibited_target='GLOBALLY_CONSISTENT_MULTI_POSE_FRAME', permitted_target=('HOLONOMY_AUDITED_POSE_CYCLE',)),
    SeparationRule('SEP-118', 'Shallow local message passing != Long-range pharmacophore interaction sensitivity', 'An L-layer strictly local MPNN without global readout coupling cannot distinguish structural features separated beyond its graph light-cone radius.', source_type='BOUNDED_DEPTH_LOCAL_MPNN', prohibited_target='LONG_RANGE_TOPOLOGICAL_SENSITIVITY', permitted_target=('LIGHT_CONE_SCOPED_GRAPH_REPRESENTATION',)),
    SeparationRule('SEP-119', 'Cross-host domain bridging != Invented synthetic pooled Host C', 'Transferring evidence between biophysical Host B and cellular Host A must preserve host provenance (host_c_created=False) and discrete-vs-continuous survival boundaries.', source_type='CROSS_HOST_DOMAIN_TRANSFER', prohibited_target='SYNTHETIC_MERGED_PSEUDO_HOST_C', permitted_target=('ONE_WAY_CONE_AUDITED_HOST_TRANSFER',)),
    SeparationRule('SEP-120', 'Offline JSON certificate replay != Formal Lean 4 proof kernel compilation', 'Passing deterministic 8-check Python certificate replay verifies numerical and contract integrity only and never claims formal Lean kernel proof compilation.', source_type='OFFLINE_CERTIFICATE_REPLAY_PASS', prohibited_target='FORMAL_PROOF_ASSISTANT_COMPILATION', permitted_target=('REPLAY_VERIFIED_TRACE_CERTIFICATE',)),
    SeparationRule('SEP-121', 'Exact algebraic identifiability != Stable noisy recovery', 'Annihilating the observation nullspace (ker O subseteq ker Q) establishes noise-free identifiability only; finite-noise recovery requires bounded minimax radius delta ||Q O^+||.', source_type='EXACT_NOISE_FREE_IDENTIFIABILITY', prohibited_target='STABLE_FINITE_NOISE_RECOVERY', permitted_target=('NOISE_CONDITIONED_MINIMAX_RECOVERY_CERTIFICATE',)),
    SeparationRule('SEP-122', 'Pointwise numerical Jacobian rank deficiency != Proved structural non-identifiability', 'A rank-deficient Jacobian at a single parameter point (e.g. x^3 at 0) indicates local ill-conditioning and requires constant-rank neighborhood or explicit witness pairs to prove non-identifiability.', source_type='SINGLE_POINT_JACOBIAN_RANK_DEFICIENCY', prohibited_target='PROVED_STRUCTURAL_NON_IDENTIFIABILITY', permitted_target=('LOCAL_LINEARIZATION_DIAGNOSTIC_OR_CONSTRUCTIVE_WITNESS',)),
    SeparationRule('SEP-123', 'Small global singular value != Unidentifiability of every target contrast', 'Global ill-conditioning of an observation operator O does not invalidate a specific scientific target Q when delta ||Q O^+||_2 lies within the registered target tolerance.', source_type='GLOBAL_OPERATOR_ILL_CONDITIONING', prohibited_target='UNIVERSAL_TARGET_REFUSAL', permitted_target=('TARGET_SPECIFIC_CONDITIONING_DIAGNOSTIC',)),
    SeparationRule('SEP-124', 'Adaptive reprocessing of existing records != Supply of missing separating evidence', 'No downstream post-processing of existing observations can separate target hypotheses that collide across all available observation operators.', source_type='ADAPTIVE_RECORD_REPROCESSING', prohibited_target='MISSING_EVIDENCE_RESOLUTION', permitted_target=('MINIMUM_MISSING_EVIDENCE_SUPPLY_CERTIFICATE',)),
    SeparationRule('SEP-125', 'Replicated measurements != New structural observation dimensions', 'Repeating an existing assay reduces stochastic variance without increasing joint observation operator rank or removing structural nullspace defects.', source_type='REPLICATED_OBSERVATION_OPERATOR', prohibited_target='STRUCTURAL_NULLSPACE_DIMENSION_REDUCTION', permitted_target=('SEPARATED_STRUCTURAL_NOVELTY_AND_PRECISION',)),
    SeparationRule('SEP-126', 'Observation-preserving model repair != Identification of true underlying model', 'Finding a nullspace perturbation v in ker O so x + v satisfies consistency constraints proves repair feasibility only, not uniqueness or truth of the repaired state.', source_type='FEASIBLE_OBSERVATION_PRESERVING_REPAIR', prohibited_target='UNIQUE_TRUE_MODEL_IDENTIFICATION', permitted_target=('CONSTRAINED_FIBRE_COMPATIBLE_REPAIR',)),
    SeparationRule('SEP-127', 'Scalar ensemble expectation != Identified state probability distribution', 'Finite aggregate moment constraints identify only the linear-programming [L, U] target expectation envelope over declared state support.', source_type='AGGREGATE_ENSEMBLE_MOMENTS', prohibited_target='UNIQUE_STATE_POPULATION_VECTOR', permitted_target=('SUPPORT_CONDITIONED_LP_MOMENT_INTERVAL',)),
    SeparationRule('SEP-128', 'Finite-grid evaluation agreement != Continuum domain agreement', 'Agreement on a discrete evaluation grid extends to the continuum domain only when an explicit Lipschitz or regularity constant and covering radius are verified.', source_type='FINITE_GRID_AGREEMENT', prohibited_target='UNRESTRICTED_CONTINUUM_UNIFORM_BOUND', permitted_target=('GRID_SCOPED_OR_REGULARITY_CERTIFIED_BOUND',)),
    SeparationRule('SEP-129', 'Scalar function accuracy != Force or Hessian derivative accuracy', 'Small uniform error in energy or response values does not bound first- or second-derivative error without independent higher-order regularity verification.', source_type='SCALAR_VALUE_CONVERGENCE', prohibited_target='GRADIENT_OR_HESSIAN_STABILITY', permitted_target=('DERIVATIVE_ORDER_SEPARATED_STABILITY_CERTIFICATE',)),
    SeparationRule('SEP-130', 'Arbitrary signed edge combination != Closed thermodynamic cycle residual', 'A signed edge combination c^T g represents a thermodynamic cycle residual only after incidence balance B^T c = 0 and PSD covariance are verified.', source_type='UNVERIFIED_SIGNED_EDGE_SUM', prohibited_target='THERMODYNAMIC_CYCLE_CLOSURE_RESIDUAL', permitted_target=('INCIDENCE_BALANCED_CYCLE_CERTIFICATE',)),
    SeparationRule('SEP-131', 'Identical uncertain Pareto intervals != Decision-irrelevant removable axis', 'An objective axis carrying identical non-zero uncertainty intervals [L, U] across candidates blocks false certain dominance and cannot be dropped as constant.', source_type='EQUAL_NONZERO_WIDTH_INTERVAL_AXIS', prohibited_target='DECISION_IRRELEVANT_CONSTANT_AXIS', permitted_target=('PAIRWISE_DOMINANCE_PRESERVING_AXIS_RETENTION',)),
    SeparationRule('SEP-132', 'Nuisance-projected Fisher design != Universal submodular greedy guarantee', 'Schur-complement nuisance projection can induce complementary supermodular synergy between probes; greedy selection must not claim universal (1 - 1/e) optimality.', source_type='PROJECTED_FISHER_GREEDY_SELECTION', prohibited_target='UNIVERSAL_SUBMODULAR_APPROXIMATION_GUARANTEE', permitted_target=('EXACT_SMALL_SUBSET_OR_LABELED_HEURISTIC_DESIGN',)),
    SeparationRule('SEP-133', 'Pairwise operator commutation != Complete multi-stage workflow confluence', 'Commutation of isolated operator pairs does not prove global confluence across all admissible topological orderings of a multi-stage workflow DAG.', source_type='PAIRWISE_COMMUTATOR_CHECK', prohibited_target='GLOBAL_PIPELINE_CONFLUENCE_PROOF', permitted_target=('TOPOLOGICAL_WORKFLOW_AMBIGUITY_DIAMETER',)),
    SeparationRule('SEP-134', 'Small observed angular increments != Exclusion of temporal aliasing or winding', 'Absence of large step jumps in uniformly sampled periodic trajectories does not exclude hidden full-period rotations without declared frequency support bounds.', source_type='SMALL_SAMPLED_PHASE_INCREMENTS', prohibited_target='ALIAS_FREE_WINDING_IDENTIFICATION', permitted_target=('BANDLIMITED_OR_ALIASED_EQUIVALENCE_CLASS_REPORT',)),
    SeparationRule('SEP-135', 'One-sided supermartingale null != Unrestricted signed betting admissibility', 'Under a one-sided conditional null E[X_t | F_{t-1}] <= 0, predictable betting fractions must remain nonnegative in [0, 1/(2B)] to preserve supermartingale validity.', source_type='SIGNED_BETTING_FRACTION_UNDER_ONE_SIDED_NULL', prohibited_target='VALID_NONNEGATIVE_SUPERMARTINGALE', permitted_target=('NULL_COMPATIBLE_PREDICTABLE_BETTING_PROCESS',)),
    SeparationRule('SEP-136', 'Numerical test reproduction != Complete mathematical or formal theorem proof', 'Passing empirical regression fixtures tests implementation behavior on finite cases and remains distinct from mathematical derivation and formal kernel proof.', source_type='NUMERICAL_REGRESSION_REPRODUCTION', prohibited_target='FORMAL_THEOREM_VERIFICATION', permitted_target=('MULTI_AXIS_VERIFICATION_PROVENANCE_RECORD',)),
)

SEPARATION_RULES_BY_ID: dict[str, SeparationRule] = {r.rule_id: r for r in SEPARATION_RULES}

_OVERCLAIM_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    ("SEP-002", "Confidence != Accuracy", re.compile(r"high\s+iptm\s+proves\s+binding", re.I)),
    ("SEP-005", "Physical validity != Biological activity", re.compile(r"posebusters[- ]valid\s+therefore\s+active", re.I)),
    ("SEP-006", "Simulation stability != Experimental validation", re.compile(r"md\s+stable\s+confirms\s+clinical|md\s+proves\s+experimental\s+binding", re.I)),
    ("SEP-007", "Generated explanation != Established mechanism", re.compile(r"llm\s+explanation\s+proves\s+mechanism|chat\s+rationale\s+establishes\s+mechanism", re.I)),
    ("SEP-010", "Proposed synthetic route != Successful synthesis", re.compile(r"rxnflow\s+guarantees\s+synthesis|template\s+route\s+proves\s+yield", re.I)),
    ("SEP-012", "Model sampling frequency != calibrated equilibrium probability", re.compile(r"sampling\s+frequency\s+proves\s+boltzmann|raw\s+ensemble\s+counts\s+equal\s+equilibrium", re.I)),
    ("SEP-013", "Independent ensemble frames != time-ordered molecular dynamics", re.compile(r"independent\s+samples\s+establish\s+trajectory|unordered\s+frames\s+prove\s+kinetics", re.I)),
    ("SEP-017", "DFT reference energy != experimental observation", re.compile(r"dft\s+energy\s+is\s+experimental\s+calorimetry", re.I)),
    ("SEP-021", "Agreement between computational models != independent experimental verification", re.compile(r"refolding\s+agreement\s+proves\s+experimental\s+binding", re.I)),
    ("SEP-025", "Generated explanation != mechanistic evidence", re.compile(r"chain[- ]of[- ]thought\s+proves\s+mechanism", re.I)),
    ("SEP-031", "Genetic perturbation benchmark performance != chemical perturbation benchmark performance", re.compile(r"crispri\s+score\s+proves\s+small[- ]molecule\s+generalization", re.I)),
    ("SEP-034", "Missing training manifest != clean training manifest", re.compile(r"undisclosed\s+training\s+set\s+is\s+leakage[- ]free", re.I)),
    ("SEP-039", "Completed evidence checklist != regulatory approval", re.compile(r"dossier\s+grants\s+fda\s+approval|automatically\s+eu\s+ai\s+act\s+compliant", re.I)),
    ("SEP-041", "High similarity != demonstrated memorization", re.compile(r"high\s+similarity\s+proves\s+memorization", re.I)),
    ("SEP-050", "Nominal coverage != empirical coverage", re.compile(r"nominal\s+90%\s+guarantees\s+empirical\s+coverage", re.I)),
    ("SEP-052", "AUROC != probability calibration", re.compile(r"high\s+auroc\s+proves\s+calibrated", re.I)),
    ("SEP-057", "Drug-event co-occurrence != causal attribution", re.compile(r"faers\s+co[- ]occurrence\s+proves\s+causality", re.I)),
    ("SEP-066", "Hash verification != scientific reproducibility", re.compile(r"sha-?256\s+hash\s+proves\s+independent\s+replication", re.I)),
    ("SEP-112", "Anytime e-process rejection != Established biological mechanism", re.compile(r"e-?process\s+crossing\s+proves\s+mechanism", re.I)),
    ("SEP-120", "Offline JSON certificate replay != Formal Lean 4 proof kernel compilation", re.compile(r"json\s+replay\s+proves\s+lean\s+compilation|python\s+replay\s+is\s+formal\s+proof", re.I)),
    ("SEP-121", "Exact algebraic identifiability != Stable noisy recovery", re.compile(r"algebraically\s+identifiable\s+therefore\s+noise[- ]stable", re.I)),
)


class SeparationRuleEngine:
    """Executable verifier ensuring EnterMol data structures, dossiers, and reports respect SEP-001..SEP-068."""

    def get_rule(self, rule_id: str) -> SeparationRule:
        return SEPARATION_RULES_BY_ID[rule_id]

    def list_rules(self) -> list[SeparationRule]:
        return list(SEPARATION_RULES)

    def audit_claim(self, claim: ScientificClaim) -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        if claim.evidence_class == EvidenceClass.REPRODUCED and claim.independent_validation != "reproduced":
            violations.append(
                SeparationViolation(
                    rule_id="SEP-008",
                    axiom=SEPARATION_RULES_BY_ID["SEP-008"].axiom,
                    detail=f"Claim {claim.id} is marked REPRODUCED without independent_validation='reproduced'.",
                )
            )
        if claim.evidence_class == EvidenceClass.MEASURED and claim.claim_type in (
            "model_prediction",
            "generated_ensemble",
            "generated_design",
            "virtual_cell_prediction",
        ):
            violations.append(
                SeparationViolation(
                    rule_id="SEP-001",
                    axiom=SEPARATION_RULES_BY_ID["SEP-001"].axiom,
                    detail=f"Claim {claim.id} marks computational {claim.claim_type!r} as MEASURED.",
                )
            )
        for rule_id, axiom, pattern in _OVERCLAIM_PATTERNS:
            if pattern.search(claim.statement):
                violations.append(
                    SeparationViolation(
                        rule_id=rule_id,
                        axiom=axiom,
                        detail=f"Claim {claim.id} text violates separation rule {rule_id}: {claim.statement!r}",
                    )
                )
        return violations

    def audit_boltz_dual_outputs(self, predictions: list[Prediction]) -> list[SeparationViolation]:
        """Verify Boltz-2 continuous log10(IC50) and binary binding probability are never collapsed."""
        violations: list[SeparationViolation] = []
        for pred in predictions:
            if pred.endpoint == "binding_probability_binary" and not (0.0 <= pred.value <= 1.0):
                violations.append(
                    SeparationViolation(
                        rule_id="SEP-003",
                        axiom=SEPARATION_RULES_BY_ID["SEP-003"].axiom,
                        detail=f"Prediction {pred.id} binary probability {pred.value} outside [0, 1] — suspected log10(IC50) conflation.",
                    )
                )
            if pred.endpoint == "structural_confidence_iptm" and pred.unit not in ("score_0_1", "dimensionless"):
                violations.append(
                    SeparationViolation(
                        rule_id="SEP-002",
                        axiom=SEPARATION_RULES_BY_ID["SEP-002"].axiom,
                        detail=f"Prediction {pred.id} ipTM carries physical unit {pred.unit!r}.",
                    )
                )
        return violations

    def audit_commercial_deployment(self, model: ModelCard, target_use: str = "commercial") -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        if target_use == "commercial" and not model.licensing.commercially_deployable:
            violations.append(
                SeparationViolation(
                    rule_id="SEP-009",
                    axiom=SEPARATION_RULES_BY_ID["SEP-009"].axiom,
                    detail=(
                        f"Model {model.id} ({model.name}) is not cleared for unrestricted commercial deployment "
                        f"(code={model.licensing.source_code.value}, spdx={model.licensing.source_code_spdx}, "
                        f"weights={model.licensing.model_weights.value}, outputs={model.licensing.generated_outputs.value})."
                    ),
                )
            )
        return violations

    def audit_congeneric_resolution_claim(
        self,
        global_pearson_r: float,
        claimed_energy_resolution_kcal_mol: float,
    ) -> list[SeparationViolation]:
        """SEP-035: Aggregate correlation (~0.62-0.66) does not resolve close analogs 0.5 kcal/mol apart."""
        violations: list[SeparationViolation] = []
        if global_pearson_r < 0.80 and claimed_energy_resolution_kcal_mol <= 0.60:
            violations.append(
                SeparationViolation(
                    rule_id="SEP-035",
                    axiom=SEPARATION_RULES_BY_ID["SEP-035"].axiom,
                    detail=(
                        f"Global correlation r={global_pearson_r:.2f} cannot support reliable pairwise "
                        f"{claimed_energy_resolution_kcal_mol:.2f} kcal/mol congeneric resolution."
                    ),
                )
            )
        return violations

    def audit_prose(self, text: str) -> list[SeparationViolation]:
        violations: list[SeparationViolation] = []
        for rule_id, axiom, pattern in _OVERCLAIM_PATTERNS:
            if pattern.search(text):
                violations.append(
                    SeparationViolation(
                        rule_id=rule_id,
                        axiom=axiom,
                        detail=f"Generated text matched forbidden conflation pattern ({rule_id}).",
                    )
                )
        return violations
