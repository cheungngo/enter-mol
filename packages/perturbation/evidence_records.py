"""Cellular perturbation evidence records and benchmark family taxonomy (Pillar P7, SEP-028..SEP-032)."""
from __future__ import annotations

from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict


class PerturbationBenchmarkFamily(str, Enum):
    CHEMICAL_PERTURBATION = "CHEMICAL_PERTURBATION"
    GENETIC_PERTURBATION = "GENETIC_PERTURBATION"
    BASAL_CELL_REPRESENTATION = "BASAL_CELL_REPRESENTATION"
    CROSS_CONTEXT_EVALUATION = "CROSS_CONTEXT_EVALUATION"
    PUBLISHED_ZERO_SHOT_EVALUATION = "PUBLISHED_ZERO_SHOT_EVALUATION"


class CellularDatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    dataset_revision: str
    modality: str = "TRANSCRIPTOMICS"


class CellularEvaluationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    perturbation_class: PerturbationBenchmarkFamily
    benchmark_id: str
    metric_profile_id: str
    reference_policy: str = "non_targeting_basal_control"
    evaluation_protocol_id: str = "PROTOCOL-PUBLISHED-V1"


class CellularEvidenceQualitySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    observation_type: Literal["PUBLISHED_BENCHMARK", "INDEPENDENT_EVALUATION", "MEASURED_ATLAS"] = "PUBLISHED_BENCHMARK"
    independent_reproduction: Literal["YES", "PARTIAL", "NO", "UNKNOWN"] = "UNKNOWN"


class CellularScopeLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cross_context_transfer: Literal["NOT_ESTABLISHED", "BENCHMARKED_HELD_OUT_LINES", "VALIDATED"] = "NOT_ESTABLISHED"
    clinical_relevance: Literal["NOT_ESTABLISHED"] = "NOT_ESTABLISHED"
    causal_mechanism: Literal["NOT_ESTABLISHED"] = "NOT_ESTABLISHED"


class CellularEvidenceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    model_id: str | None = None
    host_id: str = "HOST-CELL-0001"
    dataset: CellularDatasetSpec
    evaluation: CellularEvaluationSpec
    evidence: CellularEvidenceQualitySpec = CellularEvidenceQualitySpec()
    scope: CellularScopeLimits = CellularScopeLimits()
    reported_metrics: dict[str, float | None] = {}
