"""Chain & Residue Correspondence Auditor prior to RMSD Calculation (Section 10.1)."""
from __future__ import annotations

from entermol.structure.parsers.pdb import ParsedStructure


def verify_residue_correspondence(
    reference: ParsedStructure,
    comparison: ParsedStructure,
    atom_name_filter: str = "CA",
) -> dict[str, object]:
    ref_ca = [(a.chain, a.resseq, a.resname, idx) for idx, a in enumerate(reference.atoms) if a.name == atom_name_filter]
    cmp_ca = {(a.chain, a.resseq, a.resname): idx for idx, a in enumerate(comparison.atoms) if a.name == atom_name_filter}

    matched_ref_idx: list[int] = []
    matched_cmp_idx: list[int] = []
    mismatched_resnames = 0
    cmp_by_pos = {(a.chain, a.resseq): a.resname for a in comparison.atoms if a.name == atom_name_filter}

    for chain_id, res_seq, res_name, r_idx in ref_ca:
        key = (chain_id, res_seq, res_name)
        if key in cmp_ca:
            matched_ref_idx.append(r_idx)
            matched_cmp_idx.append(cmp_ca[key])
        elif (chain_id, res_seq) in cmp_by_pos and cmp_by_pos[(chain_id, res_seq)] != res_name:
            mismatched_resnames += 1

    total_ref = max(len(ref_ca), 1)
    aligned_frac = len(matched_ref_idx) / float(total_ref)
    return {
        "reference_total_residues": len(ref_ca),
        "comparison_total_residues": len(cmp_ca),
        "aligned_residues": len(matched_ref_idx),
        "aligned_fraction": round(aligned_frac, 6),
        "sequence_mutation_mismatches": mismatched_resnames,
        "chain_correspondence_verified": len(matched_ref_idx) >= 3 and mismatched_resnames == 0,
        "matched_ref_atom_indices": matched_ref_idx,
        "matched_cmp_atom_indices": matched_cmp_idx,
    }
