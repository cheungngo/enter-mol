"""Pure-Python + optional RDKit SMILES parser, Weisfeiler-Lehman canonicalizer, and Murcko scaffold extractor.

Note on `_compat` delegation: only `ImportError` is caught when checking optional RDKit availability,
never broad `except Exception`, so genuine chemical parsing errors fail closed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib

from entermol.core.schemas.lifted import EpistemicInvariantError

try:
    from rdkit import Chem as _RDKitChem  # type: ignore[import-not-found]
    HAS_RDKIT = True
except ImportError:
    _RDKitChem = None
    HAS_RDKIT = False

ATOMIC_WEIGHTS: dict[str, float] = {
    "H": 1.008,
    "B": 10.81,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Na": 22.990,
    "Mg": 24.305,
    "Si": 28.085,
    "P": 30.974,
    "S": 32.06,
    "Cl": 35.45,
    "K": 39.098,
    "Ca": 40.078,
    "Fe": 55.845,
    "Cu": 63.546,
    "Zn": 65.38,
    "Se": 78.971,
    "Br": 79.904,
    "I": 126.904,
    "Pt": 195.084,
}

DEFAULT_VALENCES: dict[str, tuple[int, ...]] = {
    "B": (3,),
    "C": (4,),
    "N": (3, 5),
    "O": (2,),
    "P": (3, 5),
    "S": (2, 4, 6),
    "F": (1,),
    "Cl": (1,),
    "Br": (1,),
    "I": (1,),
    "H": (1,),
}


@dataclass
class ParsedAtom:
    idx: int
    element: str
    aromatic: bool = False
    charge: int = 0
    explicit_h: int | None = None
    implicit_h: int = 0
    chiral_tag: str = ""
    in_ring: bool = False

    @property
    def total_h(self) -> int:
        return (self.explicit_h if self.explicit_h is not None else 0) + self.implicit_h


@dataclass(frozen=True)
class ParsedBond:
    u: int
    v: int
    order: float  # 1.0, 1.5 (aromatic), 2.0, 3.0
    in_ring: bool = False


@dataclass
class ParsedMolecule:
    raw_smiles: str
    atoms: list[ParsedAtom]
    bonds: list[ParsedBond]
    adjacency: dict[int, list[tuple[int, float]]] = field(default_factory=dict)
    canonical_signature: str = ""
    inchikey_like: str = ""


def _parse_bracket_atom(token: str, idx: int) -> ParsedAtom:
    body = token[1:-1]
    if not body:
        raise ValueError("Empty bracket atom [] in SMILES.")
    pos = 0
    while pos < len(body) and body[pos].isdigit():
        pos += 1
    if pos >= len(body):
        raise ValueError(f"Invalid bracket atom {token!r}")
    if body[pos].islower():
        aromatic = True
        elem = body[pos].upper()
        pos += 1
    elif body[pos].isupper():
        aromatic = False
        if pos + 1 < len(body) and body[pos + 1].islower() and body[pos : pos + 2] in ATOMIC_WEIGHTS:
            elem = body[pos : pos + 2]
            pos += 2
        else:
            elem = body[pos]
            pos += 1
    else:
        raise ValueError(f"Unrecognized element in bracket atom {token!r}")

    chiral = ""
    while pos < len(body) and body[pos] == "@":
        chiral += "@"
        pos += 1

    explicit_h = 0
    if pos < len(body) and body[pos] == "H":
        pos += 1
        digits = ""
        while pos < len(body) and body[pos].isdigit():
            digits += body[pos]
            pos += 1
        explicit_h = int(digits) if digits else 1

    charge = 0
    if pos < len(body) and body[pos] in ("+", "-"):
        sign = 1 if body[pos] == "+" else -1
        pos += 1
        if pos < len(body) and body[pos].isdigit():
            digits = ""
            while pos < len(body) and body[pos].isdigit():
                digits += body[pos]
                pos += 1
            charge = sign * int(digits)
        else:
            count = 1
            while pos < len(body) and body[pos] in ("+", "-"):
                count += 1
                pos += 1
            charge = sign * count

    if elem not in ATOMIC_WEIGHTS:
        raise ValueError(f"Unsupported element {elem!r} in {token!r}")
    return ParsedAtom(
        idx=idx,
        element=elem,
        aromatic=aromatic,
        charge=charge,
        explicit_h=explicit_h,
        implicit_h=0,
        chiral_tag=chiral,
    )


def _mark_rings(atoms: list[ParsedAtom], bonds: list[ParsedBond], adj: dict[int, list[tuple[int, float]]]) -> list[ParsedBond]:
    """Identify cycle edges via DFS reachability with edge removal."""
    updated: list[ParsedBond] = []
    for b in bonds:
        stack = [b.u]
        seen = {b.u}
        found = False
        while stack:
            curr = stack.pop()
            if curr == b.v:
                found = True
                break
            for nxt, _ in adj.get(curr, []):
                if (curr == b.u and nxt == b.v) or (curr == b.v and nxt == b.u):
                    continue
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        if found:
            atoms[b.u].in_ring = True
            atoms[b.v].in_ring = True
        updated.append(ParsedBond(u=b.u, v=b.v, order=b.order, in_ring=found))
    return updated


def _weisfeiler_lehman_signature(mol: ParsedMolecule, rounds: int = 4) -> tuple[str, str]:
    labels: list[str] = [
        f"{a.element}:{'a' if a.aromatic else 's'}:q{a.charge}:h{a.total_h}:r{int(a.in_ring)}:c{a.chiral_tag}"
        for a in mol.atoms
    ]
    for _ in range(rounds):
        next_labels: list[str] = []
        for a in mol.atoms:
            nbrs = sorted(
                f"{order:.1f}-{labels[nbr]}" for nbr, order in mol.adjacency.get(a.idx, [])
            )
            raw = labels[a.idx] + "|" + ",".join(nbrs)
            next_labels.append(hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16])
        labels = next_labels
    graph_digest = hashlib.sha256("|".join(sorted(labels)).encode("utf-8")).hexdigest().upper()
    inchikey_like = f"EMOL-{graph_digest[:14]}-{graph_digest[14:24]}-N"
    return graph_digest, inchikey_like


def parse_smiles(smiles: str) -> ParsedMolecule:
    """Parse a SMILES string into an explicit atom-bond graph with valence and ring perception."""
    s = smiles.strip()
    if not s:
        raise ValueError("SMILES string cannot be empty.")

    atoms: list[ParsedAtom] = []
    bonds: list[ParsedBond] = []
    adj: dict[int, list[tuple[int, float]]] = {}
    branch_stack: list[int] = []
    ring_openings: dict[int, tuple[int, float | None]] = {}

    prev_atom: int | None = None
    pending_bond: float | None = None
    disconnected = False

    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "[":
            end = s.find("]", i)
            if end == -1:
                raise ValueError(f"Unclosed bracket atom in SMILES: {smiles!r}")
            atom = _parse_bracket_atom(s[i : end + 1], len(atoms))
            atoms.append(atom)
            adj[atom.idx] = []
            if prev_atom is not None and not disconnected:
                order = pending_bond if pending_bond is not None else (
                    1.5 if (atoms[prev_atom].aromatic and atom.aromatic) else 1.0
                )
                bonds.append(ParsedBond(prev_atom, atom.idx, order))
                adj[prev_atom].append((atom.idx, order))
                adj[atom.idx].append((prev_atom, order))
            prev_atom = atom.idx
            pending_bond = None
            disconnected = False
            i = end + 1
        elif ch == "(":
            if prev_atom is None:
                raise ValueError(f"Branch '(' before any atom in SMILES: {smiles!r}")
            branch_stack.append(prev_atom)
            i += 1
        elif ch == ")":
            if not branch_stack:
                raise ValueError(f"Unbalanced ')' in SMILES: {smiles!r}")
            prev_atom = branch_stack.pop()
            pending_bond = None
            i += 1
        elif ch == ".":
            disconnected = True
            pending_bond = None
            i += 1
        elif ch in "-=#:":
            order_map = {"-": 1.0, "=": 2.0, "#": 3.0, ":": 1.5}
            pending_bond = order_map[ch]
            i += 1
        elif ch in ("/", "\\"):
            if pending_bond is None:
                pending_bond = 1.0
            i += 1
        elif ch.isdigit() or ch == "%":
            if prev_atom is None:
                raise ValueError(f"Ring closure before atom in SMILES: {smiles!r}")
            if ch == "%":
                if i + 2 >= n or not s[i + 1 : i + 3].isdigit():
                    raise ValueError(f"Malformed two-digit ring closure in SMILES: {smiles!r}")
                ring_id = int(s[i + 1 : i + 3])
                i += 3
            else:
                ring_id = int(ch)
                i += 1
            if ring_id in ring_openings:
                open_atom, open_order = ring_openings.pop(ring_id)
                if open_atom == prev_atom:
                    raise ValueError(f"Self-loop ring closure in SMILES: {smiles!r}")
                order = (
                    pending_bond
                    if pending_bond is not None
                    else open_order
                    if open_order is not None
                    else (1.5 if (atoms[open_atom].aromatic and atoms[prev_atom].aromatic) else 1.0)
                )
                bonds.append(ParsedBond(open_atom, prev_atom, order))
                adj[open_atom].append((prev_atom, order))
                adj[prev_atom].append((open_atom, order))
            else:
                ring_openings[ring_id] = (prev_atom, pending_bond)
            pending_bond = None
        elif ch.isalpha():
            aromatic = ch.islower()
            if not aromatic and i + 1 < n and s[i : i + 2] in ("Cl", "Br"):
                elem = s[i : i + 2]
                i += 2
            else:
                elem = ch.upper()
                i += 1
            if elem not in DEFAULT_VALENCES:
                raise ValueError(f"Atom {elem!r} requires bracket notation in SMILES: {smiles!r}")
            atom = ParsedAtom(idx=len(atoms), element=elem, aromatic=aromatic)
            atoms.append(atom)
            adj[atom.idx] = []
            if prev_atom is not None and not disconnected:
                order = pending_bond if pending_bond is not None else (
                    1.5 if (atoms[prev_atom].aromatic and atom.aromatic) else 1.0
                )
                bonds.append(ParsedBond(prev_atom, atom.idx, order))
                adj[prev_atom].append((atom.idx, order))
                adj[atom.idx].append((prev_atom, order))
            prev_atom = atom.idx
            pending_bond = None
            disconnected = False
        else:
            raise ValueError(f"Unexpected character {ch!r} at index {i} in SMILES: {smiles!r}")

    if branch_stack:
        raise ValueError(f"Unclosed '(' branch in SMILES: {smiles!r}")
    if ring_openings:
        raise ValueError(f"Unclosed ring digits {sorted(ring_openings)} in SMILES: {smiles!r}")
    if not atoms:
        raise ValueError(f"No atoms parsed from SMILES: {smiles!r}")

    for atom in atoms:
        if atom.explicit_h is not None:
            continue
        bond_sum = sum(order for _, order in adj.get(atom.idx, []))
        valences = DEFAULT_VALENCES.get(atom.element, ())
        if not valences:
            atom.implicit_h = 0
            continue
        if atom.aromatic and atom.element == "N" and abs(bond_sum - 3.0) < 1e-6:
            atom.implicit_h = 0
            continue
        eff_bond = round(bond_sum)
        target_v = next((v for v in valences if v >= eff_bond), None)
        atom.implicit_h = max((target_v - eff_bond) if target_v is not None else 0, 0)

    bonds = _mark_rings(atoms, bonds, adj)
    mol = ParsedMolecule(raw_smiles=s, atoms=atoms, bonds=bonds, adjacency=adj)
    sig, ikey = _weisfeiler_lehman_signature(mol)
    if HAS_RDKIT and _RDKitChem is not None:
        rd_mol = _RDKitChem.MolFromSmiles(s)
        if rd_mol is None:
            raise EpistemicInvariantError(f"RDKit rejected chemically invalid SMILES: {s!r}")
        mol.canonical_signature = _RDKitChem.MolToSmiles(rd_mol, canonical=True)
    else:
        mol.canonical_signature = sig
    mol.inchikey_like = ikey
    return mol


def extract_murcko_scaffold_signature(mol: ParsedMolecule) -> str:
    """Extract the Bemis-Murcko ring-plus-linker core signature by iteratively pruning degree-1 acyclic leaves."""
    active = {a.idx for a in mol.atoms if a.element != "H"}
    deg: dict[int, set[int]] = {
        u: {v for v, _ in mol.adjacency.get(u, []) if v in active}
        for u in active
    }
    changed = True
    while changed:
        changed = False
        leaves = [u for u in list(active) if len(deg[u]) <= 1 and not mol.atoms[u].in_ring]
        if leaves:
            changed = True
            for leaf in leaves:
                active.discard(leaf)
                for nbr in list(deg[leaf]):
                    deg[nbr].discard(leaf)
                deg.pop(leaf, None)
    if not active:
        return "ACYCLIC"
    sub_atoms = sorted(active)
    idx_map = {old: new for new, old in enumerate(sub_atoms)}
    sub_parsed_atoms = [
        ParsedAtom(idx=idx_map[old], element="C", aromatic=mol.atoms[old].aromatic, in_ring=mol.atoms[old].in_ring)
        for old in sub_atoms
    ]
    sub_adj: dict[int, list[tuple[int, float]]] = {i: [] for i in range(len(sub_atoms))}
    sub_bonds: list[ParsedBond] = []
    for b in mol.bonds:
        if b.u in idx_map and b.v in idx_map:
            nu, nv = idx_map[b.u], idx_map[b.v]
            sub_bonds.append(ParsedBond(nu, nv, 1.5 if b.order == 1.5 else 1.0, in_ring=b.in_ring))
            sub_adj[nu].append((nv, 1.0))
            sub_adj[nv].append((nu, 1.0))
    scaffold_mol = ParsedMolecule(raw_smiles="scaffold", atoms=sub_parsed_atoms, bonds=sub_bonds, adjacency=sub_adj)
    sig, _ = _weisfeiler_lehman_signature(scaffold_mol, rounds=3)
    return f"SCAFF-{sig[:12]}"
