"""Guard the dependency direction of the evaluation kernel."""

from __future__ import annotations

import unittest
import ast
from pathlib import Path

EVALUATION_DIR = Path(__file__).resolve().parents[2] / "cygnus" / "evaluation"
FORBIDDEN_ROOTS = {"verl", "vllm", "torch", "datasets", "scripts"}


class ImportScanner:
    """Collects the absolute modules imported by one Python file."""

    def imported_modules(self, path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module)
        return modules


SCANNER = ImportScanner()


class TestDependencyDirection(unittest.TestCase):
    def test_evaluation_kernel_has_no_framework_or_script_imports(self):
        offenders = []
        for path in EVALUATION_DIR.glob("*.py"):
            for module in SCANNER.imported_modules(path):
                if module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                    offenders.append((path.name, module))
        assert offenders == []

    def test_evaluation_kernel_does_not_import_adapters(self):
        offenders = []
        for path in EVALUATION_DIR.glob("*.py"):
            for module in SCANNER.imported_modules(path):
                if module == "cygnus.adapters" or module.startswith("cygnus.adapters."):
                    offenders.append((path.name, module))
        assert offenders == []
