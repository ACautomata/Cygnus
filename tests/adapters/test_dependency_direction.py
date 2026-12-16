"""Guard the adapter layer against eager GPU and dataset framework imports."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ADAPTER_DIR = ROOT / "cygnus" / "adapters"
SCRIPTS_DIR = ROOT / "scripts"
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


def test_adapters_import_no_framework_at_module_level():
    offenders = []
    for path in ADAPTER_DIR.glob("*.py"):
        for module in SCANNER.imported_modules(path):
            if module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                offenders.append((path.name, module))
    assert offenders == []


def test_eval_entry_point_imports_no_framework_at_module_level():
    offenders = []
    for path in SCRIPTS_DIR.glob("*.py"):
        for module in SCANNER.imported_modules(path):
            if module.split(".", 1)[0] in FORBIDDEN_ROOTS:
                offenders.append((path.name, module))
    assert offenders == []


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


def test_report_adapters_use_evaluation_kernel_policies_and_formatting():
    offenders = []
    for filename, module in REPORT_ADAPTERS:
        imported = SCANNER.imported_modules(ADAPTER_DIR / filename)
        if not any(item == module or item.startswith(module + ".") for item in imported):
            offenders.append((filename, module))
    assert offenders == []
