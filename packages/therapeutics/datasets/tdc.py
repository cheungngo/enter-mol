"""Therapeutics Data Commons (TDC) endpoint taxonomy tracked by EnterMol."""

TDC_BENCHMARK_CATEGORIES: dict[str, list[str]] = {
    "Absorption": ["Caco2_Wang", "HIA_Hou", "Pgp_Broccatelli", "Bioavailability_Ma", "Lipophilicity_AstraZeneca", "Solubility_AqSolDB"],
    "Distribution": ["BBB_Martins", "PPBR_AZ", "VDss_Lombardo"],
    "Metabolism": ["CYP2C9_Veith", "CYP2D6_Veith", "CYP3A4_Veith"],
    "Excretion": ["Half_Life_Obach", "Clearance_Hepatocyte_AZ"],
    "Toxicity": ["hERG", "AMES", "DILI", "ClinTox", "LD50_Zhu"],
}
