"""PDB and minimal mmCIF atomic coordinate parsers with B-factor / pLDDT extraction."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Atom3D:
    serial: int
    name: str
    resname: str
    chain: str
    resseq: int
    x: float
    y: float
    z: float
    element: str
    bfactor_or_plddt: float
    is_hetatm: bool


@dataclass
class ParsedStructure:
    name: str
    atoms: list[Atom3D]

    @property
    def coords(self) -> np.ndarray:
        if not self.atoms:
            return np.zeros((0, 3), dtype=float)
        return np.array([[a.x, a.y, a.z] for a in self.atoms], dtype=float)

    def ca_coords(self) -> np.ndarray:
        pts = [[a.x, a.y, a.z] for a in self.atoms if not a.is_hetatm and a.name.strip() == "CA"]
        return np.array(pts, dtype=float) if pts else np.zeros((0, 3), dtype=float)

    def ligand_atoms(self, exclude_water: bool = True) -> list[Atom3D]:
        waters = {"HOH", "WAT", "TIP"}
        return [
            a for a in self.atoms
            if a.is_hetatm and (not exclude_water or a.resname.strip().upper() not in waters)
        ]

    def protein_atoms(self) -> list[Atom3D]:
        return [a for a in self.atoms if not a.is_hetatm]

    def mean_plddt(self) -> float | None:
        if not self.atoms:
            return None
        return float(np.mean([a.bfactor_or_plddt for a in self.atoms]))


def parse_pdb(pdb_text: str, name: str = "structure") -> ParsedStructure:
    atoms: list[Atom3D] = []
    for line in pdb_text.splitlines():
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        serial = int(line[6:11].strip() or len(atoms) + 1)
        atom_name = line[12:16].strip()
        resname = line[17:20].strip()
        chain = line[21:22].strip() or "A"
        resseq = int(line[22:26].strip() or 1)
        x = float(line[30:38].strip())
        y = float(line[38:46].strip())
        z = float(line[46:54].strip())
        bfac = float(line[60:66].strip()) if len(line) >= 66 and line[60:66].strip() else 0.0
        elem = line[76:78].strip() if len(line) >= 78 and line[76:78].strip() else atom_name[:1]
        atoms.append(
            Atom3D(
                serial=serial,
                name=atom_name,
                resname=resname,
                chain=chain,
                resseq=resseq,
                x=x,
                y=y,
                z=z,
                element=elem.capitalize(),
                bfactor_or_plddt=bfac,
                is_hetatm=(rec == "HETATM"),
            )
        )
    if not atoms:
        raise ValueError("No ATOM/HETATM records found in PDB input.")
    return ParsedStructure(name=name, atoms=atoms)


def parse_mmcif(cif_text: str, name: str = "mmcif_structure") -> ParsedStructure:
    """Parse `_atom_site.` loop rows from standard PDBx/mmCIF text."""
    lines = [ln.strip() for ln in cif_text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    cols: list[str] = []
    atoms: list[Atom3D] = []
    in_atom_loop = False
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln == "loop_":
            cols = []
            in_atom_loop = False
            i += 1
            while i < len(lines) and lines[i].startswith("_"):
                col = lines[i].split()[0]
                cols.append(col)
                if col.startswith("_atom_site."):
                    in_atom_loop = True
                i += 1
            if in_atom_loop:
                col_idx = {c: idx for idx, c in enumerate(cols)}
                while i < len(lines) and not lines[i].startswith("_") and lines[i] != "loop_":
                    parts = lines[i].split()
                    if len(parts) >= len(cols):
                        group = parts[col_idx.get("_atom_site.group_PDB", 0)]
                        if group in ("ATOM", "HETATM"):
                            atoms.append(
                                Atom3D(
                                    serial=int(parts[col_idx["_atom_site.id"]]) if "_atom_site.id" in col_idx else len(atoms) + 1,
                                    name=parts[col_idx["_atom_site.label_atom_id"]],
                                    resname=parts[col_idx["_atom_site.label_comp_id"]],
                                    chain=parts[col_idx.get("_atom_site.auth_asym_id", col_idx.get("_atom_site.label_asym_id", 0))],
                                    resseq=int(parts[col_idx.get("_atom_site.auth_seq_id", col_idx.get("_atom_site.label_seq_id", 0))]),
                                    x=float(parts[col_idx["_atom_site.Cartn_x"]]),
                                    y=float(parts[col_idx["_atom_site.Cartn_y"]]),
                                    z=float(parts[col_idx["_atom_site.Cartn_z"]]),
                                    element=parts[col_idx.get("_atom_site.type_symbol", col_idx["_atom_site.label_atom_id"])].capitalize(),
                                    bfactor_or_plddt=float(parts[col_idx["_atom_site.B_iso_or_equiv"]]) if "_atom_site.B_iso_or_equiv" in col_idx else 0.0,
                                    is_hetatm=(group == "HETATM"),
                                )
                            )
                    i += 1
            continue
        i += 1
    if not atoms:
        raise ValueError("No _atom_site ATOM/HETATM records found in mmCIF input.")
    return ParsedStructure(name=name, atoms=atoms)
