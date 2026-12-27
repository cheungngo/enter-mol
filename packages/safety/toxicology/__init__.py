"""M21 (`enter_tox`) — 10-Endpoint Toxicology Matrix & Safety Evidence Triangulation Tensor (SETT, Section 13.4)."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError

CANONICAL_TOXICITY_FAMILIES: tuple[str, ...] = (
    "liver_injury",
    "cardiac_safety",
    "renal_toxicity",
    "neurotoxicity",
    "genotoxicity",
    "mitochondrial_toxicity",
    "hematological_toxicity",
    "immunological_reactions",
    "reproductive_toxicity",
    "skin_hypersensitivity",
)

SETT_EVIDENCE_STRATA: tuple[str, ...] = (
    "experimental_observation",
    "preclinical_evidence",
    "clinical_study",
    "drug_label",
    "spontaneous_report",
    "computational_prediction",
)


def evaluate_safety_triangulation_tensor(
    drug_id: str,
    endpoint_family: str,
    signals_by_stratum: dict[str, str],
) -> dict[str, object]:
    """Algorithm SETT (Section 13.4): Triangulate safety across strata without letting missing signals
    or benign computational predictions cancel measured experimental/clinical toxicity!
    Allowed stratum values: 'POSITIVE', 'NEGATIVE', 'MISSING', 'INCOMPARABLE'.
    """
    if endpoint_family not in CANONICAL_TOXICITY_FAMILIES:
        raise EpistemicInvariantError(f"Unknown toxicity endpoint family: {endpoint_family!r}")
    valid_vals = {"POSITIVE", "NEGATIVE", "MISSING", "INCOMPARABLE"}
    norm_strata: dict[str, str] = {}
    for st in SETT_EVIDENCE_STRATA:
        val = signals_by_stratum.get(st, "MISSING")
        if val not in valid_vals:
            raise EpistemicInvariantError(f"Invalid SETT signal state {val!r} on {st!r}.")
        norm_strata[st] = val

    pairwise_relations: dict[str, str] = {}
    strata_list = list(SETT_EVIDENCE_STRATA)
    for i, s1 in enumerate(strata_list):
        for s2 in strata_list[i + 1 :]:
            v1, v2 = norm_strata[s1], norm_strata[s2]
            if "MISSING" in (v1, v2):
                rel = "missing"
            elif "INCOMPARABLE" in (v1, v2):
                rel = "incomparable"
            elif v1 == v2:
                rel = "agreement"
            else:
                rel = "conflict"
            pairwise_relations[f"{s1}__vs__{s2}"] = rel

    empirical_positive = any(
        norm_strata[s] == "POSITIVE" for s in ("experimental_observation", "preclinical_evidence", "clinical_study", "drug_label")
    )
    comp_negative_conflict = empirical_positive and (norm_strata["computational_prediction"] == "NEGATIVE")

    if empirical_positive:
        triangulated = "MEASURED_OR_CLINICAL_HAZARD_SIGNAL_PRESERVED"
    elif norm_strata["spontaneous_report"] == "POSITIVE" or norm_strata["computational_prediction"] == "POSITIVE":
        triangulated = "HYPOTHESIS_GENERATING_SIGNAL_ONLY"
    elif all(v == "MISSING" for v in norm_strata.values()):
        triangulated = "UNASSESSED_MISSING"
    else:
        triangulated = "NO_POSITIVE_SIGNAL_IN_OBSERVED_STRATA"

    return {
        "algorithm": "SETT",
        "emc_branch": "EMC-VIII",
        "drug_id": drug_id,
        "endpoint_family": endpoint_family,
        "strata": norm_strata,
        "pairwise_classification": pairwise_relations,
        "computational_prediction_overrode_empirical": False,
        "empirical_vs_computational_conflict": comp_negative_conflict,
        "triangulated_status": triangulated,
        "applicable_rules": ["SEP-001", "SEP-055", "SEP-057", "SEP-062"],
    }
