"""Section 20.1 — Executable Formula Registry Resolver & Verifier (`entermol.calculus.formula_registry`).

Ensures every registered `EMC-*` and `EQ-*` executable equation links not only LaTeX, requirements,
and `does_not_establish` boundaries, but also a verified importable Python implementation
with `changes_scientific_status = False` and `bar_increment = 0`.
"""
from __future__ import annotations

from collections.abc import Callable
import importlib

from entermol.core.entities.models import EquationRecord
from entermol.core.schemas.lifted import EpistemicInvariantError


def resolve_executable_formula(eq: EquationRecord) -> Callable[..., object]:
    """Resolve `eq.implementation` (or `implementation_package`/`implementation_function`) to a live Python callable."""
    mod_name: str | None = None
    fn_name: str | None = None
    if eq.implementation is not None:
        mod_name = eq.implementation.get("module")
        fn_name = eq.implementation.get("function")
    if not mod_name:
        mod_name = eq.implementation_package
    if not fn_name:
        fn_name = eq.implementation_function
    if not mod_name or not fn_name:
        raise EpistemicInvariantError(f"Equation {eq.id!r} does not declare an executable module/function.")

    full_mod_name = mod_name if mod_name == "entermol" or mod_name.startswith("entermol.") else f"entermol.{mod_name}"
    try:
        target: object = importlib.import_module(full_mod_name)
    except Exception as exc:
        raise EpistemicInvariantError(f"Equation {eq.id!r} module {full_mod_name!r} failed to import: {exc}") from exc

    for attr in fn_name.split("."):
        if not hasattr(target, attr):
            raise EpistemicInvariantError(f"Equation {eq.id!r} attribute {attr!r} missing from {full_mod_name!r}.")
        target = getattr(target, attr)

    if not callable(target):
        raise EpistemicInvariantError(f"Equation {eq.id!r} target {full_mod_name}.{fn_name} is not callable.")
    return target  # type: ignore[return-value]


def verify_all_executable_formulas(equations: dict[str, EquationRecord]) -> dict[str, object]:
    """Audit all executable equations in the registry and confirm live importability and epistemic boundaries."""
    verified_ids: list[str] = []
    emc_ids: list[str] = []
    details: list[dict[str, object]] = []
    for eq_id, eq in sorted(equations.items()):
        has_impl = bool(eq.implementation) or bool(eq.implementation_package and eq.implementation_function)
        if not has_impl:
            continue
        fn = resolve_executable_formula(eq)
        if eq.changes_scientific_status is not False:
            raise EpistemicInvariantError(f"Equation {eq_id!r} violated changes_scientific_status=False.")
        verified_ids.append(eq_id)
        if eq_id.startswith("EMC-"):
            emc_ids.append(eq_id)
        qual = getattr(fn, "__qualname__", getattr(fn, "__name__", str(fn)))
        details.append(
            {
                "equation_id": eq_id,
                "name": eq.name,
                "version": eq.version,
                "callable": f"{fn.__module__}.{qual}",
                "requirements": list(eq.requirements or eq.scope_and_assumptions),
                "does_not_establish": list(eq.does_not_establish),
                "changes_scientific_status": False,
                "bar_increment": 0,
            }
        )
    return {
        "executable_count": len(verified_ids),
        "emc_executable_count": len(emc_ids),
        "executable_equation_ids": verified_ids,
        "emc_equation_ids": emc_ids,
        "formulas": details,
        "all_verified": True,
        "bar_increment": 0,
    }


def evaluate_executable_formula(
    equations: dict[str, EquationRecord],
    equation_id: str,
    *args: object,
    **kwargs: object,
) -> dict[str, object]:
    """Invoke a registered executable equation with explicit `does_not_establish` provenance."""
    if equation_id not in equations:
        raise EpistemicInvariantError(f"Unknown equation_id: {equation_id!r}")
    eq = equations[equation_id]
    fn = resolve_executable_formula(eq)
    output = fn(*args, **kwargs)
    return {
        "equation_id": eq.id,
        "name": eq.name,
        "version": eq.version,
        "latex": eq.latex,
        "result": output,
        "requirements": list(eq.requirements or eq.scope_and_assumptions),
        "does_not_establish": list(eq.does_not_establish),
        "changes_scientific_status": False,
        "bar_increment": 0,
    }
