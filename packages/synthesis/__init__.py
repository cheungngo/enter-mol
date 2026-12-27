"""M29 (`enter_synthesis`) — Public reaction mass-balance & route evidence completeness (`SEP-059`)."""
from __future__ import annotations

from entermol.core.schemas.lifted import EpistemicInvariantError


def audit_reaction_route_evidence(
    step_yields: list[float | None],
    reactant_atom_counts: dict[str, int],
    product_plus_byproduct_atom_counts: dict[str, int],
    relying_on_mw_heuristic_only: bool = False,
) -> dict[str, object]:
    if relying_on_mw_heuristic_only:
        return {
            "route_status": "COMPLEXITY_PROXY_ONLY_NOT_SYNTHETIC_PROOF",
            "mass_balanced": None,
            "applicable_rules": ["SEP-010", "SEP-059"],
        }
    if not step_yields:
        raise EpistemicInvariantError("step_yields cannot be empty when auditing a reaction route.")
    atoms_all = set(reactant_atom_counts.keys()) | set(product_plus_byproduct_atom_counts.keys())
    imbalanced = {
        el: product_plus_byproduct_atom_counts.get(el, 0) - reactant_atom_counts.get(el, 0)
        for el in sorted(atoms_all)
        if product_plus_byproduct_atom_counts.get(el, 0) != reactant_atom_counts.get(el, 0)
    }
    observed_steps = [y for y in step_yields if y is not None]
    cum_yield = 1.0
    for y in observed_steps:
        if not (0.0 <= y <= 1.0):
            raise EpistemicInvariantError("Fractional reaction yield must lie in [0, 1].")
        cum_yield *= y
    complete = (len(observed_steps) == len(step_yields)) and (len(imbalanced) == 0)
    return {
        "n_steps": len(step_yields),
        "documented_yield_steps": len(observed_steps),
        "mass_balanced": len(imbalanced) == 0,
        "atom_imbalance": imbalanced,
        "cumulative_documented_yield": round(cum_yield, 6) if observed_steps else None,
        "route_status": "EVIDENCE_COMPLETE_REPORTED_ROUTE" if complete else "INCOMPLETE_OR_IMBALANCED_ROUTE",
    }
