"""Lightweight browser-ready 2D molecular graph SVG depicter using spectral/spring layout."""
from __future__ import annotations

import math
import numpy as np

from entermol.chemistry.identity.smiles import ParsedMolecule, parse_smiles

_ELEMENT_COLORS = {
    "C": "#1f2937",
    "N": "#2563eb",
    "O": "#dc2626",
    "S": "#ca8a04",
    "P": "#ea580c",
    "F": "#059669",
    "Cl": "#16a34a",
    "Br": "#9a3412",
    "I": "#7e22ce",
}


def render_molecule_svg(mol_or_smiles: ParsedMolecule | str, width: int = 320, height: int = 220) -> str:
    mol = parse_smiles(mol_or_smiles) if isinstance(mol_or_smiles, str) else mol_or_smiles
    n = len(mol.atoms)
    if n == 1:
        coords = np.array([[width / 2.0, height / 2.0]])
    else:
        angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        coords = np.column_stack([np.cos(angles), np.sin(angles)]) * 2.0
        for _ in range(80):
            forces = np.zeros_like(coords)
            for i in range(n):
                for j in range(i + 1, n):
                    diff = coords[i] - coords[j]
                    dist = max(float(np.linalg.norm(diff)), 0.08)
                    rep = (diff / dist) * (0.45 / (dist * dist))
                    forces[i] += rep
                    forces[j] -= rep
            for b in mol.bonds:
                diff = coords[b.v] - coords[b.u]
                dist = max(float(np.linalg.norm(diff)), 0.05)
                spring = (diff / dist) * (dist - 1.0) * 0.35
                forces[b.u] += spring
                forces[b.v] -= spring
            coords += np.clip(forces, -0.25, 0.25)

        mins = coords.min(axis=0)
        maxs = coords.max(axis=0)
        span = np.maximum(maxs - mins, 1e-3)
        pad = 32.0
        coords = (coords - mins) / span * np.array([width - 2 * pad, height - 2 * pad]) + pad

    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect width="{width}" height="{height}" rx="8" fill="#faf7f2" stroke="#d8d0c5" />',
    ]
    for b in mol.bonds:
        x1, y1 = coords[b.u]
        x2, y2 = coords[b.v]
        stroke_dash = ' stroke-dasharray="4,2"' if abs(b.order - 1.5) < 1e-6 else ""
        stroke_w = "2.6" if b.order >= 2.0 else "1.8"
        lines.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#374151" stroke-width="{stroke_w}"{stroke_dash} />'
        )
    for a in mol.atoms:
        x, y = coords[a.idx]
        if a.element != "C" or n <= 3:
            color = _ELEMENT_COLORS.get(a.element, "#111827")
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="#faf7f2" />')
            lines.append(
                f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" '
                f'font-family="monospace" font-size="11" font-weight="bold" fill="{color}">{a.element}</text>'
            )
    lines.append("</svg>")
    return "\n".join(lines)
