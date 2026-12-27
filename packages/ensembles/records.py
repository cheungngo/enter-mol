"""Separate typed entities for Conformational Ensembles, Trajectories, Population Estimates,
and Experimental Dynamics (Frontier 1, SEP-011..SEP-015)."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from entermol.core.entities.models import EvidenceClass
from entermol.core.schemas.lifted import EpistemicInvariantError


class EnsembleSourceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    checkpoint_revision: str = "REGISTERED_REVISION"
    artifact_id: str


class EnsembleSemanticsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record_type: Literal["GENERATED_ENSEMBLE", "TIME_LAGGED_PREDICTION", "REWEIGHTED_HYBRID_ENSEMBLE"] = "GENERATED_ENSEMBLE"
    temporal_order: Literal["NOT_ESTABLISHED", "TIME_LAGGED", "ESTABLISHED"] = "NOT_ESTABLISHED"
    equilibrium_calibration: Literal["NOT_ESTABLISHED", "STATISTICAL_REWEIGHTED_COMPUTATIONAL", "VALIDATED"] = "NOT_ESTABLISHED"
    experimental_support: Literal["NOT_ESTABLISHED", "PARTIAL_CONCORDANCE", "VALIDATED"] = "NOT_ESTABLISHED"


class EnsembleQualitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_records: int | None = None
    accepted_records: int | None = None
    rejected_records: int | None = None
    exclusion_reasons: list[str] = Field(default_factory=list)


class EnsembleRecord(BaseModel):
    """Generative conformational ensemble record (distinct from static StructureRecord & MD TrajectoryRecord)."""

    model_config = ConfigDict(extra="forbid")

    ensemble_id: str
    schema_version: int = 2
    target_name: str = ""
    host_id: str | None = None
    modalities: list[str] = Field(default_factory=lambda: ["protein_monomer"])
    representation: Literal["backbone_only", "all_atom_cartesian"] = "all_atom_cartesian"
    source: EnsembleSourceSpec
    semantics: EnsembleSemanticsSpec = Field(default_factory=EnsembleSemanticsSpec)
    quality: EnsembleQualitySpec = Field(default_factory=EnsembleQualitySpec)
    experimental_evidence_ids: list[str] = Field(default_factory=list)
    allowed_claims: list[str] = Field(
        default_factory=lambda: ["MODEL_GENERATED_STRUCTURAL_DIVERSITY", "REGISTERED_SAMPLE_STATISTICS"]
    )
    prohibited_claims: list[str] = Field(
        default_factory=lambda: [
            "EXPERIMENTALLY_MEASURED_POPULATION",
            "CALIBRATED_THERMODYNAMIC_PROBABILITY",
            "OBSERVED_KINETIC_RATE",
        ]
    )
    evidence_class: EvidenceClass = EvidenceClass.GENERATED

    @model_validator(mode="after")
    def _enforce_ensemble_invariants(self) -> EnsembleRecord:
        overlap = set(self.allowed_claims) & set(self.prohibited_claims)
        if overlap:
            raise EpistemicInvariantError(
                f"EnsembleRecord {self.ensemble_id} has conflicting allowed/prohibited claims: {sorted(overlap)}"
            )
        if self.evidence_class == EvidenceClass.MEASURED:
            raise EpistemicInvariantError(
                f"SEP-011 violation: generated EnsembleRecord {self.ensemble_id} cannot carry EvidenceClass.MEASURED."
            )
        return self


class TrajectoryRecord(BaseModel):
    """Time-ordered physical molecular dynamics trajectory (kept distinct from unordered EnsembleRecord)."""

    model_config = ConfigDict(extra="forbid")

    trajectory_id: str
    engine_id: str = "ENGINE-OPENMM"
    forcefield: str
    solvent_model: str
    timestep_fs: float
    total_duration_ns: float
    frame_count: int
    temperature_k: float = 300.0
    seeded_from_ensemble_id: str | None = None
    temporal_order: Literal["ESTABLISHED"] = "ESTABLISHED"
    evidence_class: Literal[EvidenceClass.COMPUTED] = EvidenceClass.COMPUTED


class PopulationEstimateRecord(BaseModel):
    """Thermodynamic state population estimate separating raw counts from reweighted or measured populations."""

    model_config = ConfigDict(extra="forbid")

    estimate_id: str
    parent_record_id: str
    state_labels: list[str]
    fractions: list[float]
    estimation_method: Literal["RAW_SAMPLER_FREQUENCY", "MD_MSM_OR_SFA_REWEIGHTED", "EXPERIMENTAL_SPECTROSCOPY"]
    is_boltzmann_calibrated: bool = False
    host_id: str | None = None

    @model_validator(mode="after")
    def _enforce_sep012(self) -> PopulationEstimateRecord:
        if self.estimation_method == "RAW_SAMPLER_FREQUENCY" and self.is_boltzmann_calibrated:
            raise EpistemicInvariantError(
                "SEP-012 violation: RAW_SAMPLER_FREQUENCY cannot be marked is_boltzmann_calibrated=True."
            )
        return self


class ExperimentalDynamicsRecord(BaseModel):
    """Wet-lab NMR, HDX-MS, cryo-EM heterogeneity, or smFRET conformational measurement."""

    model_config = ConfigDict(extra="forbid")

    dynamics_id: str
    entity_id: str
    technique: Literal["NMR_RELAXATION", "HDX_MS", "SMFRET", "CRYO_EM_CLASS_DISTRIBUTION", "ITC_FOLDING_DG"]
    observable_summary: str
    paper_id: str
    host_id: str | None = None
    evidence_class: Literal[EvidenceClass.MEASURED] = EvidenceClass.MEASURED
