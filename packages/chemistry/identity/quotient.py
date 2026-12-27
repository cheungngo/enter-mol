"""M01 (`enter_identity`) — Molecular standardization, salt/multicomponent detection & quotient audit."""
from __future__ import annotations

import re

from entermol.calculus.quotient_lattice import (
    KNOWN_SALT_COUNTERIONS,
    MolecularIdentityRecord,
    build_molecular_quotient_lattice,
    compute_policy_key,
)
from entermol.core.schemas.lifted import EpistemicInvariantError


def detect_multicomponent_record(smiles: str) -> dict[str, object]:
    parts = [p.strip() for p in smiles.strip().split(".") if p.strip()]
    if not parts:
        raise EpistemicInvariantError("Empty SMILES in detect_multicomponent_record.")
    salts = [p for p in parts if p in KNOWN_SALT_COUNTERIONS]
    organics = [p for p in parts if p not in KNOWN_SALT_COUNTERIONS]
    return {
        "component_count": len(parts),
        "is_multicomponent": len(parts) > 1,
        "has_salt_counterion": len(salts) > 0,
        "is_true_mixture": len(organics) > 1,
        "salt_components": salts,
        "organic_components": organics,
    }


def detect_salt_form(smiles: str) -> bool:
    return bool(detect_multicomponent_record(smiles)["has_salt_counterion"])


def resolve_parent_identity(smiles: str) -> str:
    return compute_policy_key(smiles, "parent")


def standardize_molecule(smiles: str) -> dict[str, object]:
    mc = detect_multicomponent_record(smiles)
    return {
        "raw_smiles": smiles.strip(),
        "exact_key": compute_policy_key(smiles, "exact"),
        "stereochemical_key": compute_policy_key(smiles, "stereochemical"),
        "parent_smiles": compute_policy_key(smiles, "parent"),
        "tautomer_key": compute_policy_key(smiles, "tautomer"),
        "connectivity_key": compute_policy_key(smiles, "connectivity"),
        "multicomponent": mc,
    }


def enumerate_identity_ambiguities(smiles: str) -> list[str]:
    s = smiles.strip()
    amb: list[str] = []
    if "." in s:
        amb.append("MULTICOMPONENT_OR_SALT_FORM")
    if "@" not in s and re.search(r"C\([^)]+\)\([^)]+\)", s):
        amb.append("POTENTIAL_UNSPECIFIED_STEREOCENTER")
    if "C(=O)N" in s or "[nH]" in s:
        amb.append("TAUTOMERIC_PROTON_MOBILITY")
    if "+" in s or "-" in s:
        amb.append("EXPLICIT_IONIZATION_STATE")
    return amb


def compare_stereochemistry(smiles_a: str, smiles_b: str) -> str:
    conn_eq = compute_policy_key(smiles_a, "connectivity") == compute_policy_key(smiles_b, "connectivity")
    if not conn_eq:
        return "DISTINCT_CONNECTIVITY"
    if compute_policy_key(smiles_a, "stereochemical") == compute_policy_key(smiles_b, "stereochemical"):
        return "IDENTICAL_STEREOCHEMISTRY"
    if ("@" in smiles_a) != ("@" in smiles_b):
        return "AMBIGUOUS_VS_SPECIFIED_STEREOISOMER"
    return "DISTINCT_STEREOISOMERS"


def compare_tautomer_identity(smiles_a: str, smiles_b: str) -> bool:
    return compute_policy_key(smiles_a, "tautomer") == compute_policy_key(smiles_b, "tautomer")


def compare_charge_state(smiles_a: str, smiles_b: str) -> str:
    same_parent = compute_policy_key(smiles_a, "parent") == compute_policy_key(smiles_b, "parent")
    if not same_parent:
        return "DISTINCT_PARENT"
    ca = smiles_a.count("+") - smiles_a.count("-")
    cb = smiles_b.count("+") - smiles_b.count("-")
    return "SAME_FORMAL_CHARGE" if ca == cb else "PROTONATION_OR_CHARGE_VARIANT"


def find_cross_database_duplicates(
    records: list[MolecularIdentityRecord],
    policy: str = "parent",
) -> list[dict[str, object]]:
    by_key: dict[str, list[MolecularIdentityRecord]] = {}
    for r in records:
        k = compute_policy_key(r.raw_smiles, policy)
        by_key.setdefault(k, []).append(r)
    out: list[dict[str, object]] = []
    for k, members in sorted(by_key.items()):
        dbs = sorted({m.source_db for m in members})
        if len(members) > 1 and len(dbs) >= 2:
            out.append(
                {
                    "policy_key": k,
                    "policy": policy,
                    "databases": dbs,
                    "record_ids": [m.record_id for m in members],
                }
            )
    return out


def audit_identity_conflicts(
    records: list[MolecularIdentityRecord],
    policies: tuple[str, ...] = ("exact", "parent", "connectivity", "stereochemical"),
    conflict_tolerance: float = 0.5,
) -> dict[str, object]:
    return build_molecular_quotient_lattice(records, policies=policies, conflict_tolerance=conflict_tolerance)
