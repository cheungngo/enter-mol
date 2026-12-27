"""Complete 36-module logical scientific namespace registry (`M01`..`M36`, Section 2.1 of ENTER-MOL-Λ4 / Λ5)."""
from __future__ import annotations

from dataclasses import dataclass
import importlib

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class ScientificModuleSpec:
    module_id: str
    logical_name: str
    package_path: str
    responsibility: str
    priority: str
    emc_branch: str


LOGICAL_MODULE_LANDSCAPE: tuple[ScientificModuleSpec, ...] = (
    ScientificModuleSpec("M01", "enter_identity", "entermol.chemistry.identity", "Molecular identity, equivalence and standardization (MQL)", "P0", "EMC-II"),
    ScientificModuleSpec("M02", "enter_chemspace", "entermol.chemspace", "Chemical-space topology and multiscale coverage (MMC)", "P0", "EMC-VI"),
    ScientificModuleSpec("M03", "enter_sar", "entermol.medchem", "Structure-activity relationships and series consistency", "P0", "EMC-IV"),
    ScientificModuleSpec("M04", "enter_mmp", "entermol.medchem", "Matched molecular pairs and Molecular Difference Calculus (MDC)", "P0", "EMC-IV"),
    ScientificModuleSpec("M05", "enter_cliff", "entermol.medchem", "Activity-Cliff Decomposition Engine (ACDE)", "P0", "EMC-II"),
    ScientificModuleSpec("M06", "enter_selectivity", "entermol.therapeutics.selectivity", "Partial-Observation Selectivity Calculus (POSC)", "P0", "EMC-I"),
    ScientificModuleSpec("M07", "enter_assay", "entermol.assays", "Assay Host Alignment (AHA) & Assay Connectivity Certificate", "P0", "EMC-I"),
    ScientificModuleSpec("M08", "enter_pharmacology", "entermol.pharmacology", "Quantitative pharmacology & Pharmacological Response Fibre (PRF)", "P0", "EMC-III"),
    ScientificModuleSpec("M09", "enter_binding", "entermol.binding", "Binding thermodynamics, kinetics & Hodge cycle residual (TCR)", "P1", "EMC-VII"),
    ScientificModuleSpec("M10", "enter_conformer", "entermol.conformers", "Conformational clustering, entropy & state uncertainty", "P1", "EMC-III"),
    ScientificModuleSpec("M11", "enter_pocket", "entermol.pockets", "Binding-site correspondence and local geometry profiles", "P1", "EMC-III"),
    ScientificModuleSpec("M12", "enter_ensemble", "entermol.ensembles", "Ensemble statistics & Molecular State Quotient (MSQ)", "P1", "EMC-III"),
    ScientificModuleSpec("M13", "enter_freeenergy", "entermol.freeenergy", "Free-energy network Hodge decomposition & reference consistency", "P1", "EMC-VII"),
    ScientificModuleSpec("M14", "enter_physchem", "entermol.exposure.physchem", "Physicochemical property modelling & logP/logD/pKa audits", "P0", "EMC-I"),
    ScientificModuleSpec("M15", "enter_adme", "entermol.exposure.adme", "ADME clearance, protein binding & species comparability", "P0", "EMC-V"),
    ScientificModuleSpec("M16", "enter_pk", "entermol.exposure.pk", "Noncompartmental & compartmental pharmacokinetic modelling", "P1", "EMC-III"),
    ScientificModuleSpec("M17", "enter_pd", "entermol.exposure.pd", "Pharmacodynamic Emax, sigmoid & hysteresis modelling", "P1", "EMC-III"),
    ScientificModuleSpec("M18", "enter_pkpd", "entermol.exposure.pkpd", "Exposure-response integration & Exposure Equivalence Recovery (EER)", "P1", "EMC-III"),
    ScientificModuleSpec("M19", "enter_ddi", "entermol.safety.ddi", "Drug-drug interaction roles vs phenoconversion guards", "P1", "EMC-VIII"),
    ScientificModuleSpec("M20", "enter_pgx", "entermol.safety.pgx", "Pharmacogenomic CPIC/PharmGKB evidence & population applicability", "P1", "EMC-V"),
    ScientificModuleSpec("M21", "enter_tox", "entermol.safety.toxicology", "10-family toxicology matrix & Safety Evidence Triangulation Tensor (SETT)", "P0", "EMC-VIII"),
    ScientificModuleSpec("M22", "enter_pv", "entermol.safety.pharmacovigilance", "Pharmacovigilance ROR/PRR/EBGM shrinkage & role_cod==PS attribution", "P1", "EMC-VIII"),
    ScientificModuleSpec("M23", "enter_target", "entermol.targets", "11-package enter-genomics Genetic-to-Pharmacological Bridge Calculus (GPBC)", "P0", "EMC-V"),
    ScientificModuleSpec("M24", "enter_network", "entermol.network", "Network pharmacology proximity, degree-matched nulls & MCG composition", "P1", "EMC-VIII"),
    ScientificModuleSpec("M25", "enter_repurpose", "entermol.repurposing", "Indication-aware repurposing & signature reversal audit", "P1", "EMC-IX"),
    ScientificModuleSpec("M26", "enter_combination", "entermol.combinations", "Bliss, Loewe & HSA drug-combination synergy & uncertainty", "P1", "EMC-IV"),
    ScientificModuleSpec("M27", "enter_modalities", "entermol.modalities", "11 modality contracts & Modality-Conditioned Evidence Spaces (MCES)", "P1", "EMC-IX"),
    ScientificModuleSpec("M28", "enter_natural", "entermol.natural_products", "Natural-product pure compound vs extract & PAINS/interference separation", "P2", "EMC-I"),
    ScientificModuleSpec("M29", "enter_synthesis", "entermol.synthesis", "Reaction mass balance, route completeness & synthetic evidence", "P2", "EMC-XII"),
    ScientificModuleSpec("M30", "enter_formulation", "entermol.formulation", "Polymorph, salt vs parent, solubility conditions & stability", "P2", "EMC-I"),
    ScientificModuleSpec("M31", "enter_translation", "entermol.translation", "Preclinical-to-clinical species transportability & surrogate endpoint audit", "P1", "EMC-V"),
    ScientificModuleSpec("M32", "enter_trial", "entermol.clinical", "Clinical trial deduplication, endpoint switching & negative-result ledger", "P1", "EMC-VIII"),
    ScientificModuleSpec("M33", "enter_research_ip", "entermol.patents", "Public patent family & compound overlap provenance (non-FTO)", "P2", "EMC-VIII"),
    ScientificModuleSpec("M34", "enter_economics", "entermol.economics", "Compute/acquisition cost & fixed-budget research portfolio efficiency", "P2", "EMC-X"),
    ScientificModuleSpec("M35", "enter_study", "entermol.study", "Exploratory/confirmatory study design & TRACE protocol validation", "P0", "EMC-XII"),
    ScientificModuleSpec("M36", "enter_companion", "entermol.agents.evidence", "21-workspace EnterMol Companion & Counterexample investigator", "P0", "EMC-XI"),
)

BY_LOGICAL_NAME: dict[str, ScientificModuleSpec] = {m.logical_name: m for m in LOGICAL_MODULE_LANDSCAPE}
BY_MODULE_ID: dict[str, ScientificModuleSpec] = {m.module_id: m for m in LOGICAL_MODULE_LANDSCAPE}


def resolve_logical_namespace(name_or_id: str) -> object:
    """Import and return the backing Python module for any M01..M36 logical namespace."""
    spec = BY_LOGICAL_NAME.get(name_or_id) or BY_MODULE_ID.get(name_or_id)
    if spec is None:
        raise EpistemicInvariantError(f"Unregistered EnterMol logical namespace: {name_or_id!r}")
    return importlib.import_module(spec.package_path)


LOGICAL_MODULE_REGISTRY: dict[str, ScientificModuleSpec] = BY_MODULE_ID


def list_all_logical_modules() -> list[dict[str, str]]:
    """Return all 36 M01..M36 logical scientific modules as serializable dicts."""
    return [
        {
            "module_id": m.module_id,
            "logical_name": m.logical_name,
            "package_path": m.package_path,
            "responsibility": m.responsibility,
            "priority": m.priority,
            "emc_branch": m.emc_branch,
        }
        for m in LOGICAL_MODULE_LANDSCAPE
    ]
