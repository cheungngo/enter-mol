"""Generalization Gap Matrix G_{m, v} = L_{m, v} - L_{m, reference} with Provenance & Denominators (Section 8.3)."""
from __future__ import annotations

from dataclasses import dataclass

from entermol.core.schemas.lifted import EpistemicInvariantError


@dataclass(frozen=True)
class ViewCellEstimate:
    loss_value: float
    denominator_n: int
    ci95: tuple[float, float] | None
    provenance_id: str


def compute_generalization_gap_matrix(
    cells_by_model_and_view: dict[str, dict[str, ViewCellEstimate]],
    reference_view: str = "Random",
) -> dict[str, object]:
    if not cells_by_model_and_view:
        raise EpistemicInvariantError("cells_by_model_and_view cannot be empty.")

    matrix: dict[str, dict[str, dict[str, object]]] = {}
    for model_id, view_map in sorted(cells_by_model_and_view.items()):
        if reference_view not in view_map:
            raise EpistemicInvariantError(
                f"Model {model_id!r} missing reference_view {reference_view!r} in generalization matrix."
            )
        ref_cell = view_map[reference_view]
        row: dict[str, dict[str, object]] = {}
        for view_name, cell in sorted(view_map.items()):
            if cell.denominator_n <= 0:
                raise EpistemicInvariantError(f"Invalid denominator_n={cell.denominator_n} on {model_id}/{view_name}.")
            gap = cell.loss_value - ref_cell.loss_value
            row[view_name] = {
                "loss": round(cell.loss_value, 6),
                "gap_vs_reference": round(gap, 6),
                "denominator_n": cell.denominator_n,
                "ci95": [round(cell.ci95[0], 6), round(cell.ci95[1], 6)] if cell.ci95 else None,
                "provenance_id": cell.provenance_id,
            }
        matrix[model_id] = row

    return {
        "reference_view": reference_view,
        "global_scalar_leaderboard": None,
        "matrix": matrix,
    }
