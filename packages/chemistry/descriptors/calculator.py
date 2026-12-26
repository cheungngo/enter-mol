"""Physicochemical descriptor engine (Hill formula, MW, Ertl TPSA, Wildman-Crippen cLogP, HBD/HBA, Ro5)."""
from __future__ import annotations

from collections import Counter

from entermol.chemistry.identity.smiles import (
    ATOMIC_WEIGHTS,
    ParsedMolecule,
    extract_murcko_scaffold_signature,
    parse_smiles,
)
from entermol.core.entities.models import MoleculeRecord
from entermol.core.provenance.envelope import Flag, Provenance, Result, compute_sha256


def _hill_formula(mol: ParsedMolecule) -> str:
    counts: Counter[str] = Counter()
    for a in mol.atoms:
        counts[a.element] += 1
        if a.total_h > 0:
            counts["H"] += a.total_h
    parts: list[str] = []
    for first in ("C", "H"):
        if counts[first] > 0:
            n = counts.pop(first)
            parts.append(f"{first}{n if n > 1 else ''}")
    for elem in sorted(counts):
        n = counts[elem]
        if n > 0:
            parts.append(f"{elem}{n if n > 1 else ''}")
    return "".join(parts)


def _is_amide_nitrogen(mol: ParsedMolecule, atom_idx: int) -> bool:
    atom = mol.atoms[atom_idx]
    if atom.element != "N" or atom.aromatic:
        return False
    for nbr_idx, order in mol.adjacency.get(atom_idx, []):
        if abs(order - 1.0) < 1e-6 and mol.atoms[nbr_idx].element == "C":
            if any(
                mol.atoms[c_nbr].element in ("O", "S") and abs(c_ord - 2.0) < 1e-6
                for c_nbr, c_ord in mol.adjacency.get(nbr_idx, [])
            ):
                return True
    return False


def _estimate_tpsa(mol: ParsedMolecule) -> float:
    """Ertl-style topological polar surface area approximation across N, O, S, P environments."""
    tpsa = 0.0
    for a in mol.atoms:
        h = a.total_h
        bonds = mol.adjacency.get(a.idx, [])
        has_double = any(abs(o - 2.0) < 1e-6 for _, o in bonds)
        has_triple = any(abs(o - 3.0) < 1e-6 for _, o in bonds)
        if a.element == "O":
            if a.charge < 0:
                tpsa += 23.06
            elif h >= 1:
                tpsa += 20.23
            elif has_double:
                tpsa += 17.07
            elif a.aromatic:
                tpsa += 13.14
            else:
                tpsa += 9.23
        elif a.element == "N":
            if has_triple:
                tpsa += 23.79
            elif a.aromatic:
                tpsa += 15.79 if h >= 1 else 12.89
            elif h >= 2:
                tpsa += 26.02
            elif h == 1:
                tpsa += 12.03
            else:
                tpsa += 3.24
        elif a.element == "S":
            if has_double:
                tpsa += 17.07
            elif h >= 1:
                tpsa += 38.80
            else:
                tpsa += 25.30 if a.aromatic else 0.0
        elif a.element == "P":
            tpsa += 9.81
    return round(tpsa, 2)


def _estimate_clogp(mol: ParsedMolecule) -> float:
    """Fragment-additive Wildman-Crippen-inspired octanol-water partition estimate."""
    logp = 0.0
    for a in mol.atoms:
        nbr_elems = [mol.atoms[v].element for v, _ in mol.adjacency.get(a.idx, [])]
        polar_nbr = any(e in ("N", "O", "S", "F", "Cl", "Br", "I") for e in nbr_elems)
        if a.element == "C":
            if a.aromatic:
                logp += 0.295 if not polar_nbr else 0.13
            else:
                logp += 0.144 if not polar_nbr else -0.04
            logp += 0.123 * a.total_h
        elif a.element == "N":
            logp += -0.49 if a.aromatic else (-0.72 - 0.18 * a.total_h)
        elif a.element == "O":
            logp += -0.28 if a.total_h == 0 else -0.68
        elif a.element == "S":
            logp += 0.42
        elif a.element == "F":
            logp += 0.41
        elif a.element == "Cl":
            logp += 0.69
        elif a.element == "Br":
            logp += 0.85
        elif a.element == "I":
            logp += 1.15
        elif a.element == "P":
            logp += 0.20
    return round(logp, 2)


def compute_descriptors(mol: ParsedMolecule) -> dict[str, object]:
    mw = 0.0
    formal_charge = 0
    hbd = 0
    hba = 0
    lipinski_no_count = 0
    stereocenters = 0
    heavy_atoms = 0

    for a in mol.atoms:
        if a.element != "H":
            heavy_atoms += 1
        mw += ATOMIC_WEIGHTS.get(a.element, 0.0) + a.total_h * ATOMIC_WEIGHTS["H"]
        formal_charge += a.charge
        if a.chiral_tag:
            stereocenters += 1
        if a.element in ("N", "O"):
            lipinski_no_count += 1
        if a.element in ("N", "O") and a.total_h > 0:
            hbd += 1
        if a.element == "O" and a.charge <= 0:
            hba += 1
        elif a.element == "N" and a.charge <= 0 and not _is_amide_nitrogen(mol, a.idx):
            # Exclude quaternary N+ and lone-pair-conjugated amide nitrogens (RDKit/SMARTS HBA convention)
            hba += 1

    visited: set[int] = set()
    components = 0
    for a in mol.atoms:
        if a.idx not in visited:
            components += 1
            stack = [a.idx]
            visited.add(a.idx)
            while stack:
                curr = stack.pop()
                for nxt, _ in mol.adjacency.get(curr, []):
                    if nxt not in visited:
                        visited.add(nxt)
                        stack.append(nxt)
    ring_count = max(len(mol.bonds) - len(mol.atoms) + components, 0)

    rotatable = 0
    for b in mol.bonds:
        if b.in_ring or abs(b.order - 1.0) > 1e-6:
            continue
        au, av = mol.atoms[b.u], mol.atoms[b.v]
        if au.element == "H" or av.element == "H":
            continue
        deg_u = sum(1 for nbr, _ in mol.adjacency.get(b.u, []) if mol.atoms[nbr].element != "H")
        deg_v = sum(1 for nbr, _ in mol.adjacency.get(b.v, []) if mol.atoms[nbr].element != "H")
        if deg_u <= 1 or deg_v <= 1:
            continue
        if _is_amide_nitrogen(mol, b.u) or _is_amide_nitrogen(mol, b.v):
            continue
        rotatable += 1

    tpsa = _estimate_tpsa(mol)
    clogp = _estimate_clogp(mol)
    ro5_violations = sum(
        [
            mw > 500.0,
            clogp > 5.0,
            hbd > 5,
            lipinski_no_count > 10,
        ]
    )

    return {
        "molecular_formula": _hill_formula(mol),
        "molecular_weight": round(mw, 3),
        "heavy_atom_count": heavy_atoms,
        "clogp": clogp,
        "tpsa": tpsa,
        "formal_charge": formal_charge,
        "rotatable_bonds": rotatable,
        "hbd": hbd,
        "hba": hba,
        "lipinski_no_count": lipinski_no_count,
        "ring_count": ring_count,
        "stereocenters_annotated": stereocenters,
        "lipinski_ro5_violations": ro5_violations,
        "beyond_ro5_macrocycle_candidate": mw > 700.0 and ring_count >= 1,
        "scaffold_signature": extract_murcko_scaffold_signature(mol),
    }


def analyze_molecule(smiles: str, name: str = "Compound", mol_id: str | None = None) -> Result[MoleculeRecord]:
    parsed = parse_smiles(smiles)
    desc = compute_descriptors(parsed)
    record = MoleculeRecord(
        id=mol_id or f"MOL-{parsed.inchikey_like[5:13]}",
        name=name,
        smiles=smiles,
        canonical_smiles=parsed.canonical_signature,
        inchikey_like=parsed.inchikey_like,
        molecular_formula=str(desc["molecular_formula"]),
        molecular_weight=float(desc["molecular_weight"]),  # type: ignore[arg-type]
        clogp=float(desc["clogp"]),  # type: ignore[arg-type]
        tpsa=float(desc["tpsa"]),  # type: ignore[arg-type]
        formal_charge=int(desc["formal_charge"]),  # type: ignore[arg-type]
        rotatable_bonds=int(desc["rotatable_bonds"]),  # type: ignore[arg-type]
        hbd=int(desc["hbd"]),  # type: ignore[arg-type]
        hba=int(desc["hba"]),  # type: ignore[arg-type]
        ring_count=int(desc["ring_count"]),  # type: ignore[arg-type]
        stereocenters_annotated=int(desc["stereocenters_annotated"]),  # type: ignore[arg-type]
        scaffold_signature=str(desc["scaffold_signature"]),
    )
    flags: list[Flag] = [
        Flag(
            code="SEP-001",
            severity="SEPARATION_NOTICE",
            message="cLogP and TPSA are COMPUTED topological estimates, not MEASURED shake-flask or PAMPA values.",
        )
    ]
    if bool(desc["beyond_ro5_macrocycle_candidate"]):
        flags.append(
            Flag(
                code="BRO5-DOMAIN",
                severity="WARNING",
                message="Beyond-Rule-of-5 molecular weight (>700 Da): verify macrocycle-capable MLIP/ADMET applicability domain.",
            )
        )
    return Result(
        value=record,
        provenance=Provenance(
            engine="entermol.chemistry.descriptors",
            input_sha256=compute_sha256(smiles),
        ),
        flags=tuple(flags),
    )
