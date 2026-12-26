"""Extended-connectivity (Morgan-style) circular substructure bit fingerprint calculator."""
from __future__ import annotations

import hashlib
import numpy as np

from entermol.chemistry.identity.smiles import ParsedMolecule, parse_smiles


def circular_fingerprint(
    mol_or_smiles: ParsedMolecule | str,
    radius: int = 2,
    n_bits: int = 2048,
    include_chirality: bool = False,
) -> np.ndarray:
    """Compute a hashed binary circular neighborhood fingerprint of length `n_bits`.

    Note: Setting `include_chirality=False` mirrors standard 2D topological ECFP4 collisions across
    enantiomers, allowing `ObservationalFibreAuditor` to demonstrate stereoisomer non-identifiability!
    """
    mol = parse_smiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    bits = np.zeros(n_bits, dtype=np.uint8)

    curr_ids: list[str] = []
    for a in mol.atoms:
        chiral_part = f":{a.chiral_tag}" if include_chirality else ""
        deg = len(mol.adjacency.get(a.idx, []))
        init_tok = f"{a.element}:a{int(a.aromatic)}:d{deg}:h{a.total_h}:q{a.charge}:r{int(a.in_ring)}{chiral_part}"
        h = hashlib.blake2b(init_tok.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h, "little") % n_bits
        bits[idx] = 1
        curr_ids.append(h.hex())

    for r in range(1, radius + 1):
        next_ids: list[str] = []
        for a in mol.atoms:
            nbr_tokens = sorted(
                f"{order:.1f}_{curr_ids[nbr]}" for nbr, order in mol.adjacency.get(a.idx, [])
            )
            env_tok = f"r{r}:{curr_ids[a.idx]}|" + ",".join(nbr_tokens)
            h = hashlib.blake2b(env_tok.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(h, "little") % n_bits
            bits[idx] = 1
            next_ids.append(h.hex())
        curr_ids = next_ids

    return bits
