"""Guard the dependency direction of the reward kernel."""

from __future__ import annotations

import ast
from pathlib import Path
import unittest


REWARD_DIR = Path(__file__).resolve().parents[2] / "cygnus" / "reward"
FORBIDDEN_ROOTS = {"verl", "vllm", "torch", "datasets"}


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


class TestRewardDependencyDirection(unittest.TestCase):
    def test_reward_kernel_has_no_framework_imports(self):
        offenders = []
        for path in REWARD_DIR.glob("*.py"):
            for module in SCANNER.imported_modules(path):
                if module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                    offenders.append((path.name, module))
        assert offenders == []

    def test_reward_kernel_does_not_import_adapters(self):
        offenders = []
        for path in REWARD_DIR.glob("*.py"):
            for module in SCANNER.imported_modules(path):
                if module == "cygnus.adapters" or module.startswith("cygnus.adapters."):
                    offenders.append((path.name, module))
        assert offenders == []
