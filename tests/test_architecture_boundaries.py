"""Build check enforcing core/ architectural purity.

Spec requirement:
'A build check fails if core/ imports anything from models/ adapters or a provider library.'
We enforce an even stricter invariant: core/ may only import Python stdlib
and vendor_screening.core.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "vendor_screening" / "core"
STDLIB_MODULES = sys.stdlib_module_names


def _extract_imports(py_file: Path) -> list[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    imports: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.append(node.module)
    return imports


def test_core_only_imports_stdlib_and_core() -> None:
    py_files = sorted(CORE_DIR.glob("*.py"))
    assert py_files, "Expected Python files in core/"

    violations: list[str] = []
    for py_file in py_files:
        for mod in _extract_imports(py_file):
            root = mod.split(".")[0]
            if mod.startswith("vendor_screening.core"):
                continue
            if root in STDLIB_MODULES:
                continue
            violations.append(f"{py_file.name}: forbidden import {mod!r}")

    assert not violations, "core/ architectural boundary violated:\n" + "\n".join(violations)
