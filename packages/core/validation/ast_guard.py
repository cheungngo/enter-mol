"""AST static linter guarding EnterMol packages against silent zero-imputation and assert-only invariants."""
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
        # Rule 2: getattr(obj, attr, 0) / getattr(obj, attr, 0.0) silent zero imputation
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) == 3:
                default_arg = node.args[2]
                if (
                    isinstance(default_arg, ast.Constant)
                    and isinstance(default_arg.value, (int, float))
                    and not isinstance(default_arg.value, bool)
                    and default_arg.value == 0
                ):
                    violations.append(
                        AstTrapViolation(
                            file_path=file_path,
                            line=node.lineno,
                            rule="NO_SILENT_ZERO_GETATTR",
                            detail="getattr(..., 0) risks silent zero-imputation of missing scientific measurements.",
                        )
                    )
            # Rule 3: np.nan_to_num(..., nan=0.0) or default nan_to_num
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "nan_to_num":
                violations.append(
                    AstTrapViolation(
                        file_path=file_path,
                        line=node.lineno,
                        rule="NO_NAN_TO_ZERO",
                        detail="nan_to_num coerces missing/NaN measurements to 0.0; return Lifted.missing instead.",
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
