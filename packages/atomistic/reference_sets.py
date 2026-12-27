"""Typed atomistic reference evaluation records for MACE, AIMNet2, UMA, and DFT references."""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class AtomisticConventions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    composition: str
    atom_ordering: list[str]
    charge_convention: int | None = 0
    spin_multiplicity: int | None = 1
    periodic_boundary: Literal["MOLECULAR_NON_PERIODIC", "PERIODIC_3D", "SLAB_2D", "UNDECLARED"] = "MOLECULAR_NON_PERIODIC"
    energy_reference: str = "declared_group_min_or_anchor"
    level_of_theory: str | None = None
    energy_unit: str = "kJ/mol"
    force_unit: str = "eV/A"
    force_reduction_convention: Literal["PER_COMPONENT_3N", "PER_ATOM_VECTOR_NORM"] = "PER_COMPONENT_3N"


class AtomisticSystemObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_id: str
    domain: Literal[
        "organic_reference_fixtures",
        "molecular_crystal_fixtures",
        "inorganic_reference_fixtures",
        "out_of_domain_fixtures",
    ] = "organic_reference_fixtures"
    is_reference_anchor: bool = False
    predicted_energy: float | None = None
    reference_energy: float | None = None
    predicted_forces: list[list[float]] | None = None
    reference_forces: list[list[float]] | None = None


class AtomisticEvaluationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report_id: str
    model_id: str
    checkpoint_revision: str
    reference_dataset_id: str
    reference_dataset_version: str
    host_id: str | None = None
    independent_evaluation: Literal["YES", "PENDING", "AUTHOR_REPORTED"] = "PENDING"
    conventions: AtomisticConventions
    systems: list[AtomisticSystemObservation] = Field(default_factory=list)
