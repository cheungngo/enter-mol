"""Unified canonical scientific data model for EnterMol.

Independent of any individual AI checkpoint; enforces evidence classifications,
8-axis license records, enter.grok.me-style typed edges, non-promotional conjecture
cards, and terminal-bar-locked open problem ledgers.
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
    AUTHOR_REPORTED = "AUTHOR_REPORTED"
    REPRODUCED = "REPRODUCED"
    PREDICTED = "PREDICTED"
    INFERRED = "INFERRED"
    HYPOTHESIS = "HYPOTHESIS"
    CONTRADICTED = "CONTRADICTED"
    UNKNOWN = "UNKNOWN"


class ReviewStatus(str, Enum):
    VERIFIED = "verified"
    PENDING = "pending"
    DISPUTED = "disputed"


class ReasoningMode(str, Enum):
    GROUNDED = "grounded"
    DEVELOP = "develop"
    PLAIN = "plain"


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
    """Typed connection algebra inspired by enter.grok.me/connections & /emergence."""

    DECLARED_PREREQUISITE = "DECLARED_PREREQUISITE"  # Green: audited prerequisite
    SOURCE_DEPENDENCY = "SOURCE_DEPENDENCY"          # Lineage only; NOT a premise
    SEPARATION = "SEPARATION"                        # Non-equivalence boundary
    CONTRADICTION = "CONTRADICTION"                  # Conflicting empirical/benchmark claims
    EMERGENCE_PROPOSAL = "EMERGENCE_PROPOSAL"        # Purple: proposed bridge; bar_increment = 0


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
    categories: list[str]
    outputs: list[str]
    applicability_domain: dict[str, object] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)
    licensing: LicenseBreakdown
    paper_ids: list[str] = Field(default_factory=list)
    repository_url: str | None = None
    checkpoint_digest: str | None = None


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
    publication_type: Literal["peer_reviewed", "preprint", "technical_report", "benchmark_audit"]
    venue: str
    year: int
    release_date: str
    version: int = 1
    doi_or_url: str
    topics: list[str] = Field(default_factory=list)
    experimental_evidence: bool = False
    computational_evidence: bool = True
    independently_reproduced: Literal["yes", "partial", "no", "unknown"] = "unknown"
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
    sample_count: int
    measurement_type: EvidenceClass
    split_strategy: str
    temporal_cutoff: str | None = None
    known_leakage_risks: list[str] = Field(default_factory=list)
    license_spdx: str = "CC-BY-4.0"
    source_url: str = ""


class ScientificClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str
    claim_type: str
    paper_id: str
    passage_id: str | None = None
    location: str
    dataset_id: str | None = None
    model_id: str | None = None
    metric_name: str | None = None
    metric_value: float | None = None
    metric_unit: str | None = None
    evidence_class: EvidenceClass
    independent_validation: Literal["reproduced", "contradicted", "pending", "unknown"] = "unknown"
    supporting_evidence: list[str] = Field(default_factory=list)
    contradicting_evidence: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    review_status: ReviewStatus = ReviewStatus.VERIFIED


class EquationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    domain: str
    latex: str
    variables: dict[str, str]
    scope_and_assumptions: list[str]
    paper_ids: list[str] = Field(default_factory=list)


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
        "admet_probability",
        "admet_regression",
    ]
    value: float
    unit: str
    model_id: str
    model_version: str
    run_id: str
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
        # Muted segments represent recorded work that does NOT count toward closure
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
    bar_increment: int = 0

    @model_validator(mode="after")
    def _check_emergence_lock(self) -> ConnectionEdge:
        if self.bar_increment != 0:
            raise EpistemicInvariantError("Connection edges cannot carry positive bar_increment.")
        return self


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
