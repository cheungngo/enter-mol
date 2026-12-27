"""Unified canonical scientific data model for EnterMol v0.2.0 (`ENTER-MOL-Λ2`).

Independent of any individual AI checkpoint; enforces evidence classifications,
non-collapsible 6-dimensional evidence vectors, 8-axis license records, 12-kind
enter.grok.me-style typed edges, conditional scientific bridges, non-promotional
conjecture cards, and terminal-bar-locked open problem ledgers.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from entermol.core.schemas.lifted import EpistemicInvariantError


class EvidenceClass(str, Enum):
    MEASURED = "MEASURED"
    COMPUTED = "COMPUTED"
    COMPUTATIONALLY_REPRODUCED = "COMPUTATIONALLY_REPRODUCED"
    AUTHOR_REPORTED = "AUTHOR_REPORTED"
    REPRODUCED = "REPRODUCED"
    PREDICTED = "PREDICTED"
    GENERATED = "GENERATED"
    PROPOSED = "PROPOSED"
    INFERRED = "INFERRED"
    HYPOTHESIS = "HYPOTHESIS"
    CONTRADICTED = "CONTRADICTED"
    UNRESOLVED = "UNRESOLVED"
    PENDING_SOURCE_VERIFICATION = "PENDING_SOURCE_VERIFICATION"
    UNKNOWN = "UNKNOWN"


class EvidenceDimensionStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNKNOWN = "UNKNOWN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class EvidenceVector(BaseModel):
    """6-dimensional non-collapsible evidence vector E(C) = (e_p, e_r, e_i, e_x, e_g, e_u)."""

    model_config = ConfigDict(extra="forbid")

    provenance_completeness: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN
    computational_reproducibility: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN
    independent_reproduction: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN
    experimental_support: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN
    generalization_evidence: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN
    uncertainty_characterization: EvidenceDimensionStatus = EvidenceDimensionStatus.UNKNOWN

    def scalar_confidence_score(self) -> None:
        raise EpistemicInvariantError(
            "EnterMol forbids collapsing the 6-D EvidenceVector (e_p, e_r, e_i, e_x, e_g, e_u) into a single scalar score."
        )


class ModelType(str, Enum):
    PROPERTY_PREDICTOR = "PROPERTY_PREDICTOR"
    STRUCTURE_PREDICTOR = "STRUCTURE_PREDICTOR"
    ENSEMBLE_SAMPLER = "ENSEMBLE_SAMPLER"
    ATOMISTIC_POTENTIAL = "ATOMISTIC_POTENTIAL"
    GENERATIVE_DESIGNER = "GENERATIVE_DESIGNER"
    GENERATIVE_REASONER = "GENERATIVE_REASONER"
    CELLULAR_PERTURBATION_MODEL = "CELLULAR_PERTURBATION_MODEL"
    SCIENTIFIC_EXPLANATION_MODEL = "SCIENTIFIC_EXPLANATION_MODEL"


class ReviewStatus(str, Enum):
    VERIFIED = "verified"
    PENDING = "pending"
    DISPUTED = "disputed"


class ReasoningMode(str, Enum):
    GROUNDED = "grounded"
    DEVELOP = "develop"
    PLAIN = "plain"
    COMPARE = "compare"
    REVIEW = "review"
    AUDIT = "audit"
    IDENTIFY = "identify"
    CHALLENGE = "challenge"
    CALIBRATE = "calibrate"
    TRANSPORT = "transport"
    REPRODUCE = "reproduce"
    PRIORITIZE_EVIDENCE = "prioritize_evidence"


class ApplicabilityStatus(str, Enum):
    IN_DOMAIN = "IN_DOMAIN"
    BORDERLINE = "BORDERLINE"
    OUT_OF_DOMAIN = "OUT_OF_DOMAIN"
    UNKNOWN = "UNKNOWN"


class LicenseAxisStatus(str, Enum):
    PERMISSIVE_COMMERCIAL = "permissive_commercial"
    ACADEMIC_NON_COMMERCIAL = "academic_non_commercial"
    PROPRIETARY = "proprietary"
    REVIEW_REQUIRED = "review_required"
    UNKNOWN = "unknown"


class EdgeKind(str, Enum):
    """12-kind typed connection algebra inspired by enter.grok.me/connections & /emergence."""

    DECLARED_PREREQUISITE = "DECLARED_PREREQUISITE"        # Green: explicitly required premise
    SOURCE_DEPENDENCY = "SOURCE_DEPENDENCY"                # Slate: uses an existing source (NOT premise)
    DATASET_DEPENDENCY = "DATASET_DEPENDENCY"              # Blue: uses the identified dataset
    MODEL_DEPENDENCY = "MODEL_DEPENDENCY"                  # Blue: depends on another model
    INDEPENDENT_REPRODUCTION = "INDEPENDENT_REPRODUCTION"  # Emerald: independently evaluated result
    SEPARATION = "SEPARATION"                              # Amber: scientific concepts must remain distinct
    CONTRADICTION = "CONTRADICTION"                        # Red: comparable evidence conflicts
    CONDITIONAL_BRIDGE = "CONDITIONAL_BRIDGE"              # Purple: inference requires additional assumptions
    EMERGENCE_PROPOSAL = "EMERGENCE_PROPOSAL"              # Violet: proposed cross-domain relationship (bar_increment = 0)
    COUNTEREXAMPLE = "COUNTEREXAMPLE"                      # Orange: witness against a general assertion
    SUPERSEDES = "SUPERSEDES"                              # Gray: version replacement (!= DECLARED_PREREQUISITE)
    SHARED_LINEAGE = "SHARED_LINEAGE"                      # Cyan: shared data, model, or methodological ancestry


class BarSegmentState(str, Enum):
    """Problem bar states inspired by enter.grok.me/problems."""

    FILLED = "FILLED"  # Narrower verified result already established in registered evidence
    MUTED = "MUTED"    # Recorded work (e.g. unverified preprint / proxy) that does NOT count
    EMPTY = "EMPTY"    # Still open


class ScientificEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str = "1.0.0"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str
    provenance_id: str


class LicenseBreakdown(BaseModel):
    """8-axis license registry separating code from weights, training data, and outputs."""

    model_config = ConfigDict(extra="forbid")

    source_code: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    source_code_spdx: str = "UNKNOWN"
    model_weights: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    training_data: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    evaluation_data: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    generated_outputs: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    redistribution_rights: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    commercial_use: LicenseAxisStatus = LicenseAxisStatus.REVIEW_REQUIRED
    external_service_terms: str = "none"

    @property
    def commercially_deployable(self) -> bool:
        return (
            self.source_code == LicenseAxisStatus.PERMISSIVE_COMMERCIAL
            and self.model_weights == LicenseAxisStatus.PERMISSIVE_COMMERCIAL
            and self.generated_outputs == LicenseAxisStatus.PERMISSIVE_COMMERCIAL
            and self.commercial_use == LicenseAxisStatus.PERMISSIVE_COMMERCIAL
        )


class ModelCard(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str
    organization: str
    release_date: str
    training_cutoff: str | None = None
    model_type: ModelType | None = None
    hardware_profile: str = "cpu_artifact_audit_ready"
    categories: list[str]
    outputs: list[str]
    applicability_domain: dict[str, object] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    licensing: LicenseBreakdown
    paper_ids: list[str] = Field(default_factory=list)
    repository_url: str | None = None
    checkpoint_digest: str | None = None
    lineage_parent_ids: list[str] = Field(default_factory=list)


class PassageRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passage_id: str
    paper_id: str
    section: str
    location: str
    text: str
    topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)


class PublicationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    authors: list[str]
    publication_type: Literal[
        "peer_reviewed",
        "preprint",
        "technical_report",
        "benchmark_audit",
        "model_card",
        "regulatory_guidance",
    ]
    venue: str
    year: int
    release_date: str
    version: int = 1
    doi_or_url: str
    topics: list[str] = Field(default_factory=list)
    experimental_evidence: bool = False
    computational_evidence: bool = True
    independently_reproduced: Literal["yes", "partial", "no", "unknown"] = "unknown"
    superseded_by: str | None = None
    artifacts: dict[str, str] = Field(default_factory=dict)
    review_status: ReviewStatus = ReviewStatus.VERIFIED
    passages: list[PassageRecord] = Field(default_factory=list)


class DatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str
    domain: str
    task_type: str
    sample_count: int | None = None
    sample_count_status: str = "VERIFIED"
    measurement_type: EvidenceClass
    split_strategy: str
    temporal_cutoff: str | None = None
    known_leakage_risks: list[str] = Field(default_factory=list)
    license_spdx: str = "CC-BY-4.0"
    source_url: str = ""
    host_id: str | None = None


class ScientificClaim(BaseModel):
    """Typed scientific claim C = (S, P, O, H, E, A, V, L) backward-compatible with v0.1 records."""

    model_config = ConfigDict(extra="forbid")

    id: str
    version: int = 1
    statement: str
    claim_type: str
    subject: str | None = None
    predicate: str | None = None
    host_id: str | None = None
    paper_id: str
    passage_id: str | None = None
    location: str
    dataset_id: str | None = None
    model_id: str | None = None
    metric_name: str | None = None
    metric_value: float | None = None
    metric_unit: str | None = None
    missing_reason: str | None = None
    evidence_class: EvidenceClass
    independent_validation: Literal["reproduced", "contradicted", "pending", "unknown"] = "unknown"
    experimental_validation: Literal["established", "partial", "not_established", "unknown"] = "not_established"
    assumptions: list[str] = Field(default_factory=list)
    explicitly_refused: list[str] = Field(default_factory=list)
    evidence_vector: EvidenceVector = Field(default_factory=EvidenceVector)
    superseded_by: str | None = None
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.VERIFIED


class EquationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    equation_id: str | None = None
    name: str
    version: str = "1.0.0"
    domain: str = "enter_molecular_calculus"
    latex: str
    classification: str = "MATHEMATICAL_RESULT"
    variables: dict[str, str] = Field(default_factory=dict)
    scope_and_assumptions: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    does_not_establish: list[str] = Field(default_factory=list)
    implementation: dict[str, str] | None = None
    implementation_package: str | None = None
    implementation_function: str | None = None
    scientific_applicability_status: str = "CONTEXT_DEPENDENT"
    interactive_pilot_enabled: bool = False
    changes_scientific_status: Literal[False] = False
    paper_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_emc_equation_fields(cls, data: object) -> object:
        if isinstance(data, dict):
            d = dict(data)
            if "id" not in d and "equation_id" in d:
                d["id"] = d["equation_id"]
            if "equation_id" not in d and "id" in d:
                d["equation_id"] = d["id"]
            impl = d.get("implementation")
            if isinstance(impl, dict):
                if not d.get("implementation_package") and impl.get("module"):
                    d["implementation_package"] = impl["module"]
                if not d.get("implementation_function") and impl.get("function"):
                    d["implementation_function"] = impl["function"]
            if d.get("requirements") and not d.get("scope_and_assumptions"):
                d["scope_and_assumptions"] = list(d["requirements"])
            return d
        return data


class MoleculeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    smiles: str
    canonical_smiles: str
    inchikey_like: str
    molecular_formula: str
    molecular_weight: float
    clogp: float
    tpsa: float
    formal_charge: int
    rotatable_bonds: int
    hbd: int
    hba: int
    ring_count: int
    stereocenters_annotated: int = 0
    scaffold_signature: str = ""
    source: str = "user_input"


class StructureRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    source_type: Literal["experimental_pdb", "experimental_mmcif", "predicted_cofolded"]
    pdb_id: str | None = None
    model_id: str | None = None
    atom_count: int
    residue_count: int
    ligand_resnames: list[str] = Field(default_factory=list)
    mean_plddt: float | None = None
    iptm: float | None = None
    evidence_class: EvidenceClass


class Measurement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    entity_id: str
    assay_endpoint: str
    value: float
    unit: str
    uncertainty: float | None = None
    dataset_id: str
    paper_id: str | None = None
    host_id: str | None = None
    conditions: dict[str, object] = Field(default_factory=dict)
    evidence_class: Literal[EvidenceClass.MEASURED] = EvidenceClass.MEASURED


class Prediction(BaseModel):
    """Model output contract enforcing strict separation between confidence, probability, and affinity."""

    model_config = ConfigDict(extra="forbid")

    id: str
    entity_id: str
    endpoint: Literal[
        "binding_affinity_log10_ic50_um",
        "binding_free_energy_kcal_mol",
        "binding_probability_binary",
        "structural_confidence_iptm",
        "structural_confidence_plddt",
        "conformer_relative_energy_kcal_mol",
        "atomistic_relative_energy_kj_mol",
        "atomistic_force_rmse_ev_angstrom",
        "admet_probability",
        "admet_regression",
        "cellular_perturbation_delta_expr",
    ]
    value: float
    unit: str
    model_id: str
    model_version: str
    run_id: str
    host_id: str | None = None
    uncertainty: float | None = None
    applicability_domain: ApplicabilityStatus = ApplicabilityStatus.UNKNOWN
    evidence_class: Literal[EvidenceClass.PREDICTED] = EvidenceClass.PREDICTED


class HypothesisRecord(BaseModel):
    """Conjecture card inspired by enter.grok.me/conjectures.

    States what is held fixed, what is asserted, and what is explicitly refused.
    Never eligible as a premise (`premise_eligible = False`) and carries `bar_increment = 0`.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    category: str
    status: Literal["under_review", "exploratory", "contested", "falsified"] = "under_review"
    held_fixed: list[str]
    asserted: str
    explicitly_refused: list[str]
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    required_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    pilot_formula_id: str | None = None
    pilot_default_params: dict[str, float] = Field(default_factory=dict)
    premise_eligible: Literal[False] = False
    bar_increment: Literal[0] = 0
    resolution: Literal["unresolved", "falsified"] = "unresolved"

    @model_validator(mode="after")
    def _enforce_non_promotional_locks(self) -> HypothesisRecord:
        if self.premise_eligible is not False or self.bar_increment != 0:
            raise EpistemicInvariantError(
                f"Hypothesis {self.id} violated non-promotional conjecture lock."
            )
        return self


class ProblemBar(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    segments: list[BarSegmentState]
    evidence_refs: list[str] = Field(default_factory=list)
    notes: str = ""

    @property
    def filled_count(self) -> int:
        return sum(1 for s in self.segments if s == BarSegmentState.FILLED)

    @property
    def muted_count(self) -> int:
        return sum(1 for s in self.segments if s == BarSegmentState.MUTED)

    @property
    def total_count(self) -> int:
        return len(self.segments)


class OpenProblemRecord(BaseModel):
    """Standing open problem card inspired by enter.grok.me/problems.

    The terminal bar of every unresolved standing problem must remain EMPTY so partial
    proxy benchmarks cannot masquerade as closed scientific solutions.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    question: str
    domain: str
    is_solved: bool = False
    bars: list[ProblemBar]
    explicit_non_claims: list[str] = Field(default_factory=list)
    related_hypotheses: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _enforce_terminal_bar_open(self) -> OpenProblemRecord:
        if not self.bars:
            raise EpistemicInvariantError(f"OpenProblemRecord {self.id} must define at least one bar.")
        if not self.is_solved:
            last_bar = self.bars[-1]
            if not last_bar.segments or last_bar.segments[-1] != BarSegmentState.EMPTY:
                raise EpistemicInvariantError(
                    f"Terminal-bar open invariant violated on unresolved problem {self.id}: "
                    "the final segment of an unsolved standing problem must stay EMPTY."
                )
        return self


class ConnectionEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edge_id: str
    source_id: str
    target_id: str
    kind: EdgeKind
    rationale: str
    verified_passage_id: str | None = None
    scope_verified: bool = True
    bar_increment: int = 0

    @model_validator(mode="after")
    def _check_emergence_lock(self) -> ConnectionEdge:
        if self.bar_increment != 0:
            raise EpistemicInvariantError("Connection edges cannot carry positive bar_increment.")
        return self


class BridgeRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    status: Literal["SATISFIED", "PARTIAL", "FAILED", "UNKNOWN"] = "UNKNOWN"
    witness_ids: list[str] = Field(default_factory=list)


class ConditionalBridgeContract(BaseModel):
    """Formal conditional bridge B = (A, Z, H, P, W, F) inspired by enter.grok.me emergence bridges."""

    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    source_claim_type: str
    destination_claim_type: str
    host_id: str
    requirements: list[BridgeRequirement]
    witness_ids: list[str] = Field(default_factory=list)
    falsifier_ids: list[str] = Field(default_factory=list)
    held_fixed: list[str] = Field(default_factory=list)
    asserted: list[str] = Field(default_factory=list)
    explicitly_refused: list[str] = Field(default_factory=list)
    independent_review: bool = False
    bar_increment: Literal[0] = 0

    @model_validator(mode="after")
    def _enforce_bridge_bar_lock(self) -> ConditionalBridgeContract:
        if self.bar_increment != 0:
            raise EpistemicInvariantError(f"ConditionalBridgeContract {self.id} must have bar_increment == 0.")
        return self


class MetricProfileRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    version: str
    domain: str
    perturbation_class: str | None = None
    reduction_convention: str = "mean"
    unit: str = "dimensionless"
    reference_policy: str = "declared_reference"
    evaluation_protocol_id: str = "PROTOCOL-DEFAULT"
    notes: list[str] = Field(default_factory=list)


class LicensePolicyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    spdx_or_family: str
    is_unrestricted_open_source: bool
    permits_unrestricted_commercial_use: bool
    geographic_or_aup_restrictions: bool = False
    summary: str
    notes: list[str] = Field(default_factory=list)


class RunManifest(BaseModel):
    """Immutable provenance witness for every EnterMol computational workflow execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    workflow: str
    created_at: str
    software: dict[str, str]
    inputs: list[dict[str, str]]
    models: list[dict[str, str]] = Field(default_factory=list)
    hardware: dict[str, str] = Field(default_factory=dict)
    random_seed: int = 42
    status: Literal["completed", "failed", "blocked_review"] = "completed"
    outputs: list[dict[str, str]] = Field(default_factory=list)
    schema_valid: bool = True
    scientific_review: ReviewStatus = ReviewStatus.PENDING
    bar_increment: Literal[0] = 0
