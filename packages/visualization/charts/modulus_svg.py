"""SVG chart renderer for Observational Fibre Modulus-of-Continuity curves."""
from __future__ import annotations


def render_modulus_curve_svg(curve: list[dict[str, float]], width: int = 380, height: int = 210) -> str:
    pad_l, pad_r, pad_t, pad_b = 46, 20, 24, 34
    max_x = max((pt["delta"] for pt in curve), default=1.0) or 1.0
    max_y = max((pt["omega_sup_dy"] for pt in curve), default=1.0) or 1.0

    pts: list[str] = []
    for pt in curve:
        x = pad_l + (pt["delta"] / max_x) * (width - pad_l - pad_r)
        y = (height - pad_b) - (pt["omega_sup_dy"] / max_y) * (height - pad_t - pad_b)
        pts.append(f"{x:.1f},{y:.1f}")

    polyline = " ".join(pts)
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            f'<rect width="{width}" height="{height}" rx="8" fill="#faf7f2" stroke="#d8d0c5" />',
            f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#57534e" />',
            f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#57534e" />',
            f'<polyline fill="none" stroke="#7c2d12" stroke-width="2.4" points="{polyline}" />',
            f'<text x="{width / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#44403c">Observation distance δ</text>',
            f'<text x="14" y="{height / 2:.1f}" text-anchor="middle" font-size="11" fill="#44403c" transform="rotate(-90 14 {height / 2:.1f})">ω(δ) max |Δy|</text>',
            "</svg>",
        ]
    )
