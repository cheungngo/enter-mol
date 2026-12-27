"""EMC-II / Section 4 — Molecular Quotient Lattice (MQL).

Constructs non-destructive equivalence partitions M / ~_p across multiple molecular
identity policies (`exact`, `stereochemical`, `tautomer`, `parent`, `connectivity`, `representation`),
verifies partial-order refinement Pi_i <= Pi_j without forcing a false total hierarchy,
and quantifies policy-sensitive duplication, measurement conflicts, and cross-split leakage.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from entermol.core.schemas.lifted import EpistemicInvariantError
from entermol.identifiability.multiscale import verify_partition_refinement

KNOWN_SALT_COUNTERIONS = frozenset(
    {
        "[Na+]", "[K+]", "[Cl-]", "[Br-]", "[I-]", "[Li+]", "[Ca+2]", "[Mg+2]",
        "Cl", "Br", "I", "O", "[NH4+]", "CC(=O)O", "OS(=O)(=O)O", "OC(=O)C(F)(F)F",
    }
)


@dataclass(frozen=True)
class MolecularIdentityRecord:
    record_id: str
    raw_smiles: str
    endpoint_value: float | None = None
    split: str | None = None
    source_db: str = "REGISTERED"


def _strip_isotopes(smi: str) -> str:
    return re.sub(r"\[(\d+)([A-Z][a-z]?[^\]]*)\]", r"[\2]", smi)


def _strip_stereo(smi: str) -> str:
    out = smi.replace("@TH1", "").replace("@TH2", "").replace("@@", "").replace("@", "")
    out = out.replace("/", "").replace("\\", "")
    return re.sub(r"\[([A-Z][a-z]?)H?\]", r"\1", out)


def _neutralize_simple_charges(smi: str) -> str:
    out = smi.replace("[NH3+]", "N").replace("[NH2+]", "N").replace("[NH+]", "N").replace("[nH+]", "n")
    out = out.replace("[O-]", "O").replace("[S-]", "S")
    return out


def _normalize_simple_tautomer(smi: str) -> str:
    # Keto-enol / amide-imidol canonical proxy without collapsing distinct connectivity skeletons
    return smi.replace("C(=O)N", "C(O)=N").replace("c1[nH]cnc2", "c1nc[nH]c2")


def _extract_parent_component(smi: str) -> str:
    parts = [p.strip() for p in smi.split(".") if p.strip()]
    if len(parts) <= 1:
        return _neutralize_simple_charges(_strip_isotopes(smi.strip()))
    non_salt = [p for p in parts if p not in KNOWN_SALT_COUNTERIONS]
    chosen = max(non_salt or parts, key=len)
    return _neutralize_simple_charges(_strip_isotopes(chosen))


def compute_policy_key(raw_smiles: str, policy: str) -> str:
    s = raw_smiles.strip()
    if not s:
        raise EpistemicInvariantError("Empty SMILES supplied to Molecular Quotient Lattice.")
    if policy == "exact":
        return s
    if policy == "stereochemical":
        return _strip_isotopes(s)
    if policy == "parent":
        return _extract_parent_component(s)
    if policy == "tautomer":
        return _normalize_simple_tautomer(_extract_parent_component(s))
    if policy == "connectivity":
        return _normalize_simple_tautomer(_strip_stereo(_extract_parent_component(s)))
    if policy == "representation":
        # Coarse 2D topological bag-of-heavy-elements + ring/branch signature
        conn = _normalize_simple_tautomer(_strip_stereo(_extract_parent_component(s)))
        atoms = sorted(re.findall(r"Cl|Br|[BCNOPSFIcnops]", conn))
        rings = len(re.findall(r"\d", conn))
        return f"REP:{''.join(atoms)}:R{rings}"
    raise EpistemicInvariantError(f"Unknown molecular identity policy: {policy!r}")


def build_molecular_quotient_lattice(
    records: list[MolecularIdentityRecord],
    policies: tuple[str, ...] = ("exact", "stereochemical", "parent", "connectivity", "representation"),
    conflict_tolerance: float = 0.5,
) -> dict[str, object]:
    """Construct the MQL equivalence partitions and partial-order refinement relation."""
    if not records:
        raise EpistemicInvariantError("build_molecular_quotient_lattice requires >= 1 record.")
    if len(policies) < 2:
        raise EpistemicInvariantError("Supply >= 2 identity policies to construct a quotient lattice.")

    keys_by_policy: dict[str, list[str]] = {
        pol: [compute_policy_key(r.raw_smiles, pol) for r in records]
        for pol in policies
    }

    policy_summaries: dict[str, dict[str, object]] = {}
    for pol in policies:
        groups: dict[str, list[MolecularIdentityRecord]] = defaultdict(list)
        for rec, k in zip(records, keys_by_policy[pol]):
            groups[k].append(rec)
        dup_records = len(records) - len(groups)
        conflicting_classes = 0
        cross_split_classes = 0
        for members in groups.values():
            vals = [m.endpoint_value for m in members if m.endpoint_value is not None]
            if len(vals) >= 2 and (max(vals) - min(vals)) > conflict_tolerance:
                conflicting_classes += 1
            splits = {m.split for m in members if m.split is not None}
            if len(splits) >= 2:
                cross_split_classes += 1
        policy_summaries[pol] = {
            "unique_equivalence_classes": len(groups),
            "duplicate_record_count": dup_records,
            "duplicate_fraction": round(dup_records / float(len(records)), 6),
            "conflicting_measurement_classes": conflicting_classes,
            "cross_split_leakage_classes": cross_split_classes,
        }

    # Partial-order edges Pi_fine <= Pi_coarse (preserving incomparable pairs!)
    refinement_edges: list[dict[str, object]] = []
    incomparable_pairs: list[tuple[str, str]] = []
    for i, p_a in enumerate(policies):
        for p_b in policies[i + 1 :]:
            a_refines_b = bool(verify_partition_refinement(keys_by_policy[p_b], keys_by_policy[p_a])["is_exact_refinement"])
            b_refines_a = bool(verify_partition_refinement(keys_by_policy[p_a], keys_by_policy[p_b])["is_exact_refinement"])
            if a_refines_b and b_refines_a:
                refinement_edges.append({"finer": p_a, "coarser": p_b, "relation": "EQUIVALENT_PARTITION"})
            elif a_refines_b:
                refinement_edges.append({"finer": p_a, "coarser": p_b, "relation": "STRICT_REFINEMENT"})
            elif b_refines_a:
                refinement_edges.append({"finer": p_b, "coarser": p_a, "relation": "STRICT_REFINEMENT"})
            else:
                incomparable_pairs.append((p_a, p_b))

    return {
        "algorithm": "MQL",
        "emc_branch": "EMC-II",
        "n_records": len(records),
        "policies": policy_summaries,
        "partial_order_refinements": refinement_edges,
        "incomparable_policy_pairs": [list(p) for p in incomparable_pairs],
        "destructive_merge_performed": False,
    }
