"""SVG chart renderer for Observational Fibre Modulus-of-Continuity curves (v0.1 & v0.2 compatible)."""
from __future__ import annotations


def _extract_xy(pt: dict[str, object]) -> tuple[float, float] | None:
    delta = float(pt["delta"])  # type: ignore[arg-type]
    if "omega_sup_dy" in pt:
        return (delta, float(pt["omega_sup_dy"]))  # type: ignore[arg-type]
    omega_obj = pt.get("omega")
    if isinstance(omega_obj, dict):
        if omega_obj.get("status") != "PRESENT" or omega_obj.get("value") is None:
            return None
        return (delta, float(omega_obj["value"]))  # type: ignore[arg-type]
    return None


def render_modulus_curve_svg(curve: list[dict[str, object]], width: int = 400, height: int = 220) -> str:
    pad_l, pad_r, pad_t, pad_b = 48, 22, 24, 36
    valid_xy = [xy for xy in (_extract_xy(pt) for pt in curve) if xy is not None]
    max_x = max((xy[0] for xy in valid_xy), default=1.0) or 1.0
    max_y = max((xy[1] for xy in valid_xy), default=1.0) or 1.0

    pts: list[str] = []
    circles: list[str] = []
    for xy in valid_xy:
        x = pad_l + (xy[0] / max_x) * (width - pad_l - pad_r)
        y = (height - pad_b) - (xy[1] / max_y) * (height - pad_t - pad_b)
        pts.append(f"{x:.1f},{y:.1f}")
        circles.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="#7c2d12" />')

    polyline = " ".join(pts)
    exact_ambig = next((xy[1] for xy in valid_xy if xy[0] == 0.0 and xy[1] > 0.0), 0.0)
    badge = (
        f'<text x="{pad_l + 8}" y="{pad_t + 12}" font-size="10" fill="#991b1b">ω(0) = {exact_ambig:.3f} (exact fibre ambiguity)</text>'
        if exact_ambig > 0.0
        else f'<text x="{pad_l + 8}" y="{pad_t + 12}" font-size="10" fill="#166534">ω(0) = 0 (no exact collision in sample)</text>'
    )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
            f'<rect width="{width}" height="{height}" rx="8" fill="#faf7f2" stroke="#d8d0c5" />',
            f'<line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#57534e" />',
            f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#57534e" />',
            f'<polyline fill="none" stroke="#7c2d12" stroke-width="2.4" points="{polyline}" />',
            *circles,
            badge,
            f'<text x="{width / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="11" fill="#44403c">Observation distance δ</text>',
            f'<text x="14" y="{height / 2:.1f}" text-anchor="middle" font-size="11" fill="#44403c" transform="rotate(-90 14 {height / 2:.1f})">ω(δ) max |Δy|</text>',
            "</svg>",
        ]
    )
