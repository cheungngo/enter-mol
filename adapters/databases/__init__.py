"""Section 22 — Public Data Source Provenance & Licensing Contracts (22 scientific domains)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PublicDataSourceContract:
    source_id: str
    domain: str
    source_version: str
    license_summary: str
    unrestricted_commercial_reuse: bool
    measurement_semantics: str
    known_limitations: tuple[str, ...]
    execution_level: str = "H0"


PUBLIC_DATA_SOURCE_CATALOG: dict[str, PublicDataSourceContract] = {
    "PUBCHEM": PublicDataSourceContract("PUBCHEM", "molecular_identity", "2026.12", "Public Domain / US Gov", True, "Aggregated substance & standardized CID records", ("Depositor mixtures require MQL standardization",)),
    "CHEMBL": PublicDataSourceContract("CHEMBL", "medicinal_chemistry", "ChEMBL_35", "CC-BY-SA-3.0", True, "Literature-extracted Ki/Kd/IC50/EC50 with censoring qualifiers", ("Inter-lab assay heterogeneity", "ShareAlike attribution required")),
    "MOLECULEACE": PublicDataSourceContract("MOLECULEACE", "activity_cliffs", "1.0", "MIT", True, "30 macromolecular target MMP activity-cliff benchmarks", ("ChEMBL-derived single-target slices",), "H2"),
    "AQSOLDDB": PublicDataSourceContract("AQSOLDDB", "physicochemistry", "1.0", "CC-BY-4.0", True, "Curated aqueous logS across multiple sources", ("Mixed polymorph & temperature conditions",)),
    "RCSB_PDB": PublicDataSourceContract("RCSB_PDB", "structural_biology", "2026", "CC0-1.0", True, "Experimental X-ray, cryo-EM & NMR coordinates", ("Crystal packing & B-factor resolution confounding",)),
    "PLINDER": PublicDataSourceContract("PLINDER", "structural_benchmarks", "2025.1", "CC-BY-4.0", True, "Pocket-aligned protein-ligand leakage-audited splits", ("Requires pocket + sequence + ligand cold matrix",)),
    "UNIPROT": PublicDataSourceContract("UNIPROT", "protein_annotations", "2026_05", "CC-BY-4.0", True, "Canonical & isoform protein sequences and functional domains", ("Isoform mismatch across structural vs assay records",)),
    "REACTOME": PublicDataSourceContract("REACTOME", "biological_pathways", "v91", "CC-BY-4.0", True, "Curated human biological pathway reactions", ("Pathway membership != causal drug efficacy",)),
    "IUPHAR_GTOPDB": PublicDataSourceContract("IUPHAR_GTOPDB", "pharmacology", "2026.3", "CC-BY-SA-4.0", True, "Expert-curated receptor/channel mechanism & affinity", ("Sparse negative-target panel coverage",)),
    "OPEN_TARGETS": PublicDataSourceContract("OPEN_TARGETS", "target_evidence", "26.09", "Apache-2.0", True, "Human genetic & literature target-disease associations", ("Genetic association != pharmacological modulation direction",)),
    "GTEX": PublicDataSourceContract("GTEX", "tissue_expression", "v10", "Open Access Summary", True, "Postmortem bulk tissue RNA-seq & eQTLs", ("Bulk expression != cell-type-specific activity",)),
    "CELLXGENE": PublicDataSourceContract("CELLXGENE", "single_cell_evidence", "2026", "CC-BY-4.0", True, "Standardized human single-cell/snRNA-seq corpora", ("Batch & dissociation artifacts",)),
    "TAHOE_100M": PublicDataSourceContract("TAHOE_100M", "cellular_perturbations", "1.0", "CC-BY-4.0", True, "100M-cell chemical perturbation transcriptomic atlas", ("Cancer cell-line context != primary organ response",)),
    "TDC_ADMET": PublicDataSourceContract("TDC_ADMET", "admet", "0.4.1", "MIT", True, "Standardized ADMET benchmark tables", ("Contains canonical SMILES & salt duplicates requiring MQL",)),
    "FDA_DILIRANK": PublicDataSourceContract("FDA_DILIRANK", "safety", "2.0", "Public Domain", True, "FDA drug-induced liver injury severity classification", ("Label-based classification reflects clinical exposure window",)),
    "OPENFDA_FAERS": PublicDataSourceContract("OPENFDA_FAERS", "pharmacovigilance", "2026Q4", "Public Domain", True, "Spontaneous adverse-event reports with role_cod", ("No exposure denominator; never establishes incidence or causality",)),
    "CPIC_PGX": PublicDataSourceContract("CPIC_PGX", "pharmacogenomics", "2026", "CC0-1.0", True, "Peer-reviewed gene-drug clinical guideline levels", ("Population allele frequencies vary across ancestries",)),
    "CLINICALTRIALS_GOV": PublicDataSourceContract("CLINICALTRIALS_GOV", "clinical_evidence", "v2", "Public Domain", True, "Registered clinical trial interventions, statuses & outcomes", ("Trial registration count != clinical efficacy",)),
    "COCONUT_NP": PublicDataSourceContract("COCONUT_NP", "natural_products", "2.0", "CC-BY-4.0", True, "Open natural-product structures & organism origins", ("Stereochemical incompleteness in legacy entries",)),
    "OPEN_REACTION_DB": PublicDataSourceContract("OPEN_REACTION_DB", "reaction_evidence", "2026", "Apache-2.0 / CC-BY", True, "Structured reaction conditions, yields & provenance", ("Positive-outcome publication bias",)),
    "SURECHEMBL": PublicDataSourceContract("SURECHEMBL", "patents", "2026", "EMBL-EBI Open Terms", False, "Patent-extracted chemical structures", ("Automated OCR/name-to-structure extraction noise; non-FTO",)),
    "BINDINGDB": PublicDataSourceContract("BINDINGDB", "binding_thermodynamics", "2026m12", "CC-BY-3.0", True, "Protein-ligand binding affinities & ITC calorimetry", ("Derived -T*DeltaS requires Chodera algebraic coupling audit",)),
}
