"""AST static linter guarding EnterMol packages against silent zero-imputation,
assert-only invariants, and indirect protected-constant mutation."""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AstTrapViolation:
    file_path: str
    line: int
    rule: str
    detail: str


def _is_numeric_zero(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and node.value == 0
    )


def scan_source_for_traps(source: str, file_path: str = "<memory>") -> list[AstTrapViolation]:
    tree = ast.parse(source, filename=file_path)
    violations: list[AstTrapViolation] = []

    for node in ast.walk(tree):
        # Rule 1: python -O strips `assert`, so production packages must never rely on `assert`
        if isinstance(node, ast.Assert):
            violations.append(
                AstTrapViolation(
                    file_path=file_path,
                    line=node.lineno,
                    rule="NO_RUNTIME_ASSERT",
                    detail="Runtime `assert` is stripped under `python -O`; raise EpistemicInvariantError instead.",
                )
            )
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "BAR_INCREMENT_LOCK":
                    if not _is_numeric_zero(node.value):
                        violations.append(
                            AstTrapViolation(
                                file_path=file_path,
                                line=node.lineno,
                                rule="NO_BAR_INCREMENT_UNLOCK",
                                detail="BAR_INCREMENT_LOCK must remain strictly 0.",
                            )
                        )
        elif isinstance(node, ast.Call):
            # Rule 2: getattr(obj, attr, 0) / getattr(obj, attr, 0.0) silent zero imputation
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) == 3:
                if _is_numeric_zero(node.args[2]):
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_SILENT_ZERO_GETATTR",
                            detail="getattr(..., 0) risks silent zero-imputation of missing scientific measurements.",
                        )
                    )
            # Rule 3: defaultdict(int) / defaultdict(float) silent zero-imputation on missing keys
            elif isinstance(node.func, ast.Name) and node.func.id == "defaultdict" and len(node.args) == 1:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Name) and arg0.id in ("int", "float"):
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_DEFAULTDICT_ZERO",
                            detail=f"defaultdict({arg0.id}) silently defaults unseen scientific keys to zero.",
                        )
                    )
            # Rule 4: np.nan_to_num / .filled(0) / .where(cond, 0)
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr == "nan_to_num":
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_NAN_TO_ZERO",
                            detail="nan_to_num coerces missing/NaN measurements to 0.0; return Lifted.missing instead.",
                        )
                    )
                elif node.func.attr == "filled" and node.args and _is_numeric_zero(node.args[0]):
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_MASKED_FILLED_ZERO",
                            detail="Masked array .filled(0) silently imputes missing values to zero.",
                        )
                    )
                elif node.func.attr == "where" and len(node.args) == 2 and _is_numeric_zero(node.args[1]):
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_WHERE_ZERO_FILL",
                            detail="2-arg .where(cond, 0) silently imputes excluded observations to zero.",
                        )
                    )
    return violations


def scan_python_tree_for_traps(directories: list[Path]) -> list[AstTrapViolation]:
    all_violations: list[AstTrapViolation] = []
    for root in directories:
        if not root.exists():
            continue
        for py_file in sorted(root.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            all_violations.extend(scan_source_for_traps(src, str(py_file)))
    return all_violations
