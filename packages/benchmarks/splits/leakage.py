"""Dataset contamination auditor: exact duplicates, Murcko scaffold overlap, Tanimoto leakage, temporal split violations."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.chemistry.fingerprints.morgan import circular_fingerprint
from entermol.chemistry.identity.smiles import extract_murcko_scaffold_signature, parse_smiles
from entermol.chemistry.similarity.metrics import tanimoto_similarity


@dataclass(frozen=True)
class DatasetLeakageReport:
    n_train: int
    n_test: int
    exact_identity_leak_count: int
    exact_identity_leak_fraction: float
    scaffold_overlap_count: int
    scaffold_overlap_fraction: float
    near_duplicate_tanimoto_count: int
    near_duplicate_threshold: float
    temporal_leak_count: int
    contamination_status: str  # "CLEAN" | "MODERATE_SCAFFOLD_OVERLAP" | "CONTAMINATED"


def audit_dataset_leakage(
    train_smiles: list[str],
    test_smiles: list[str],
    tanimoto_threshold: float = 0.85,
    model_training_cutoff: str | None = None,
    test_release_dates: list[str] | None = None,
) -> DatasetLeakageReport:
    train_mols = [parse_smiles(s) for s in train_smiles]
    test_mols = [parse_smiles(s) for s in test_smiles]

    train_keys = {m.inchikey_like for m in train_mols}
    train_scaffolds = {extract_murcko_scaffold_signature(m) for m in train_mols}
    train_fps = [circular_fingerprint(m) for m in train_mols]

    exact_leaks = 0
    scaffold_leaks = 0
    tanimoto_leaks = 0

    for tm in test_mols:
        if tm.inchikey_like in train_keys:
            exact_leaks += 1
        sc = extract_murcko_scaffold_signature(tm)
        if sc != "ACYCLIC" and sc in train_scaffolds:
            scaffold_leaks += 1
        tfp = circular_fingerprint(tm)
        sims = [tanimoto_similarity(tfp, tr_fp) for tr_fp in train_fps]
        max_sim = max(sims) if sims else -1.0
        if max_sim >= tanimoto_threshold:
            tanimoto_leaks += 1

    temporal_leaks = 0
    if model_training_cutoff and test_release_dates:
        # ISO-8601 YYYY-MM-DD lexicographic cutoff audit: structures released on/before cutoff were eligible for training!
        temporal_leaks = sum(1 for d in test_release_dates if d <= model_training_cutoff)

    n_test = max(len(test_mols), 1)
    exact_frac = round(exact_leaks / n_test, 4)
    scaff_frac = round(scaffold_leaks / n_test, 4)

    if exact_leaks > 0 or temporal_leaks > 0:
        status = "CONTAMINATED"
    elif scaff_frac >= 0.25 or (tanimoto_leaks / n_test) >= 0.25:
        status = "MODERATE_SCAFFOLD_OVERLAP"
    else:
        status = "CLEAN"

    return DatasetLeakageReport(
        n_train=len(train_mols),
        n_test=len(test_mols),
        exact_identity_leak_count=exact_leaks,
        exact_identity_leak_fraction=exact_frac,
        scaffold_overlap_count=scaffold_leaks,
        scaffold_overlap_fraction=scaff_frac,
        near_duplicate_tanimoto_count=tanimoto_leaks,
        near_duplicate_threshold=tanimoto_threshold,
        temporal_leak_count=temporal_leaks,
        contamination_status=status,
    )
