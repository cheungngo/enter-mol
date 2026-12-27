"""Quantum chemistry & molecular physics v0.4: conformer Boltzmann energetics, MD drift, water thermodynamics,
MLIP domains, thermodynamic closure residuals, uncertainty propagation, and Chodera algebraic coupling audits."""

from entermol.physics.closure import audit_thermodynamic_closure
from entermol.physics.conformers.boltzmann import analyze_conformer_ensemble
from entermol.physics.energy.errors import evaluate_potential_against_reference
from entermol.physics.forcefields.applicability import evaluate_forcefield_domain
from entermol.physics.mathematical_coupling import audit_enthalpy_entropy_coupling
from entermol.physics.reference.benchmarks import CYCLOSPORINE_AIMNET2_BENCHMARK
from entermol.physics.trajectories.dynamics import analyze_trajectory_retention, classify_water_sites
from entermol.physics.uncertainty_propagation import propagate_derived_entropy_uncertainty

__all__ = [
    "CYCLOSPORINE_AIMNET2_BENCHMARK",
    "analyze_conformer_ensemble",
    "analyze_trajectory_retention",
    "audit_enthalpy_entropy_coupling",
    "audit_thermodynamic_closure",
    "classify_water_sites",
    "evaluate_forcefield_domain",
    "evaluate_potential_against_reference",
    "propagate_derived_entropy_uncertainty",
]
