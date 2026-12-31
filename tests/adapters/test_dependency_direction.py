"""Guard adapters, CLI and launchers against eager GPU and dataset framework imports."""


from __future__ import annotations


import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]


ADAPTER_DIR = ROOT / "cygnus" / "adapters"


IMPORT_LIGHT_DIRS = (ADAPTER_DIR, ROOT / "cygnus" / "cli", ROOT / "cygnus" / "launcher")


FORBIDDEN_ROOTS = {"verl", "vllm", "torch", "datasets", "transformers"}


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


REPORT_ADAPTERS = (
    ("comparison_report.py", "cygnus.evaluation.criteria"),
    ("comparison_report.py", "cygnus.evaluation.hypothesis"),
    ("comparison_report.py", "cygnus.evaluation.formatting"),
    ("paper_comparison.py", "cygnus.evaluation.formatting"),
    ("hotpotqa_report.py", "cygnus.evaluation.criteria"),
    ("run_report.py", "cygnus.evaluation.acceptance"),
    ("run_report.py", "cygnus.evaluation.criteria"),
    ("run_report.py", "cygnus.evaluation.formatting"),
)


class TestDependencyDirection(unittest.TestCase):
    def test_adapters_cli_and_launcher_import_no_framework_at_module_level(self):
        offenders = []
        for directory in IMPORT_LIGHT_DIRS:
            for path in directory.rglob("*.py"):
                for module in SCANNER.imported_modules(path):
                    if module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                        offenders.append((path.relative_to(ROOT), module))
        assert offenders == []

    def test_report_adapters_use_evaluation_kernel_policies_and_formatting(self):
        offenders = []
        for filename, module in REPORT_ADAPTERS:
            imported = SCANNER.imported_modules(ADAPTER_DIR / filename)
            if not any(item == module or item.startswith(module + ".") for item in imported):
                offenders.append((filename, module))
        assert offenders == []
