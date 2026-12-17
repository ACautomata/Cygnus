"""Mechanical Python-standard checks for changed files.

This module implements the deterministic, syntax-decidable rules from the
repository Python standard (``docs/agents/python-standards.md``) and is
registered in ``scripts/validate.py`` as the ``python-standards`` check.

Rules (each violation reports ``path:line: rule-id: symbol: message``):

``free-function``
    A module-level ``def`` other than ``main``.  Business logic belongs in a
    class method.  Exempt: ``main``; ``def`` inside an
    ``if __name__ == "__main__":`` block (entry-point glue); in test modules,
    pytest test functions (``test_*``), hooks (``pytest_*`` and the
    ``setup_*``/``teardown_*`` module/function hooks), and functions decorated
    with ``@pytest.fixture``; ``typing.overload`` stubs.
``function-local-import``
    An ``import`` or ``from ... import`` statement inside a function or method.
``relative-import``
    ``from .x import y`` (any leading-dot relative import).
``try-except-import``
    An import statement nested inside a ``try`` block.
``private-class``
    A class whose name starts with a single underscore (``_Parser``).
``generic-helper-class``
    A class whose name ends with a generic helper word: ``Helper(s)``,
    ``Utils``, ``Utility``/``Utilities``, ``Common(s)``, ``Misc``/
    ``Miscellaneous``, ``Tools``.
``underscore-package``
    A package directory (a directory containing Python files) whose name
    contains an underscore; use nested packages instead.

Class exemptions (``private-class`` and ``generic-helper-class``): data
structures (``@dataclass``, ``NamedTuple``, ``Enum`` and its variants),
interfaces (``typing.Protocol``, ``abc.ABC``), and framework-required classes
(``torch.nn.Module``, ``monai.transforms.Transform``, ``diffusers.ModelMixin``,
``unittest.TestCase``, and pytest collector classes named ``Test*`` in test
modules).  Type aliases and module-level constants are assignments, not
definitions, and are never flagged.

Judgment-based rules from the standard (cohesion, naming quality,
inheritance-for-reuse, class size) are intentionally not encoded here.

Incremental baseline
--------------------

Pre-existing violations are recorded in ``scripts/python_standards_baseline.json``
as ``{"file", "line", "rule", "symbol"}`` entries.  An occurrence is identified
by ``(file, rule, symbol)`` -- a qualified location -- with multiplicity; the
line is recorded for readers and may drift.  Only Python files changed
relative to ``--base`` (default ``HEAD``) are scanned, so a run with no Python
changes is skipped without touching the historical codebase.

* A violation not covered by a baseline entry fails.
* A baseline entry with no matching violation in a scanned file fails (the
  baseline may only shrink; remove fixed entries).
* A baseline entry that was not present in the baseline at ``--base`` fails
  (new baseline entries are rejected).  When ``--base`` predates the baseline
  file, the current baseline is accepted as the initial adoption.
"""

from __future__ import annotations

import ast
import json
import subprocess
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

BASELINE_RELATIVE_PATH = "scripts/python_standards_baseline.json"

RULES = {
    "free-function": "module-level function outside entry-point glue; use a class method",
    "function-local-import": "import inside a function or method; move it to the top of the module",
    "relative-import": "relative import; use an absolute import",
    "try-except-import": "import wrapped in try/except; install the dependency explicitly",
    "private-class": "module-private class; name a meaningful domain concept",
    "generic-helper-class": "generic helper class name; model a meaningful collaborator",
    "underscore-package": "underscore in package directory name; use nested packages",
}

GENERIC_CLASS_SUFFIXES = (
    "helper",
    "helpers",
    "utils",
    "utility",
    "utilities",
    "common",
    "commons",
    "misc",
    "miscellaneous",
    "tools",
)

DATA_STRUCTURE_BASES = {
    "NamedTuple",
    "typing.NamedTuple",
    "Enum",
    "enum.Enum",
    "IntEnum",
    "enum.IntEnum",
    "StrEnum",
    "enum.StrEnum",
    "Flag",
    "enum.Flag",
    "IntFlag",
    "enum.IntFlag",
}

INTERFACE_BASES = {
    "Protocol",
    "typing.Protocol",
    "ABC",
    "abc.ABC",
}

FRAMEWORK_BASE_SUFFIXES = (
    "nn.Module",
    "transforms.Transform",
    "ModelMixin",
    "TestCase",
)

PYTEST_HOOK_NAMES = frozenset(
    {
        "setup_module",
        "teardown_module",
        "setup_function",
        "teardown_function",
        "setup_class",
        "teardown_class",
    }
)

SKIPPED_DIRECTORY_NAMES = frozenset({"__pycache__", ".git", ".venv", ".lake"})


class GitError(RuntimeError):
    """Raised when git cannot answer a question about the repository."""


class BaselineError(ValueError):
    """Raised when the checked-in baseline file is malformed."""


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    symbol: str
    message: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.path, self.rule, self.symbol)

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.symbol}: {self.message}"


@dataclass(frozen=True)
class BaselineEntry:
    file: str
    line: int
    rule: str
    symbol: str

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.file, self.rule, self.symbol)

    def to_json(self) -> dict[str, object]:
        return {
            "file": self.file,
            "line": self.line,
            "rule": self.rule,
            "symbol": self.symbol,
        }

    def format(self) -> str:
        return f"{self.file}:{self.line}: {self.rule}: {self.symbol}"


@dataclass
class Baseline:
    entries: list[BaselineEntry] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path) -> "Baseline":
        if not path.is_file():
            return cls()
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise BaselineError(f"cannot read baseline {path}: {error}") from error
        return cls.from_payload(payload, str(path))

    @classmethod
    def from_payload(cls, payload: object, origin: str = "baseline") -> "Baseline":
        if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list):
            raise BaselineError(f"{origin}: expected an object with an 'entries' list")
        entries: list[BaselineEntry] = []
        for index, raw in enumerate(payload["entries"]):
            if not isinstance(raw, dict):
                raise BaselineError(f"{origin}: entry {index} is not an object")
            missing = [
                key for key in ("file", "line", "rule", "symbol") if key not in raw
            ]
            if missing:
                raise BaselineError(
                    f"{origin}: entry {index} missing {', '.join(missing)}"
                )
            entries.append(
                BaselineEntry(
                    file=str(raw["file"]),
                    line=int(raw["line"]),
                    rule=str(raw["rule"]),
                    symbol=str(raw["symbol"]),
                )
            )
        return cls(entries)

    @classmethod
    def from_violations(cls, violations: list[Violation]) -> "Baseline":
        entries = [
            BaselineEntry(
                file=violation.path,
                line=violation.line,
                rule=violation.rule,
                symbol=violation.symbol,
            )
            for violation in violations
        ]
        entries.sort(key=lambda entry: (entry.file, entry.line, entry.rule, entry.symbol))
        return cls(entries)

    def to_json(self) -> dict[str, object]:
        return {
            "version": 1,
            "entries": [entry.to_json() for entry in self.entries],
        }

    def counts(self, files: set[str] | None = None) -> Counter[tuple[str, str, str]]:
        return Counter(
            entry.identity
            for entry in self.entries
            if files is None or entry.file in files
        )


class GitRepository:
    """Read-only git queries used to scope the check to changed files."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _run(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(self.root), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def _lines(self, *args: str) -> list[str]:
        completed = self._run(*args)
        if completed.returncode != 0:
            raise GitError(completed.stderr.strip() or f"git {' '.join(args)} failed")
        return [line for line in completed.stdout.splitlines() if line.strip()]

    def changed_files(self, base: str) -> list[str]:
        tracked = self._lines("diff", "--name-only", "--diff-filter=ACMR", base)
        untracked = self._lines("ls-files", "--others", "--exclude-standard")
        return sorted(set(tracked) | set(untracked))

    def show_file(self, base: str, relative: str) -> str | None:
        completed = self._run("show", f"{base}:{relative}")
        if completed.returncode != 0:
            return None
        return completed.stdout


class ModuleVisitor(ast.NodeVisitor):
    """Collect mechanical standard violations from one parsed module."""

    def __init__(self, relative: str, is_test: bool) -> None:
        self.relative = relative
        self.is_test = is_test
        self.violations: list[Violation] = []
        self.scope: list[str] = []
        self.function_depth = 0
        self.try_depth = 0
        self.main_guard_depth = 0

    @property
    def qualname(self) -> str:
        return ".".join(self.scope) or "<module>"

    def visit_If(self, node: ast.If) -> None:
        is_main_guard = self._is_main_guard(node.test)
        if is_main_guard:
            self.main_guard_depth += 1
        for child in node.body:
            self.visit(child)
        if is_main_guard:
            self.main_guard_depth -= 1
        for child in node.orelse:
            self.visit(child)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        exempt = self._is_exempt_class(node)
        if not exempt:
            if node.name.startswith("_") and not (
                node.name.startswith("__") and node.name.endswith("__")
            ):
                self.violations.append(
                    Violation(
                        "private-class",
                        self.relative,
                        node.lineno,
                        self._qualified(node.name),
                        f"class '{node.name}' is module-private; name a meaningful concept",
                    )
                )
            stripped = node.name.lstrip("_").lower()
            if any(stripped.endswith(suffix) for suffix in GENERIC_CLASS_SUFFIXES):
                self.violations.append(
                    Violation(
                        "generic-helper-class",
                        self.relative,
                        node.lineno,
                        self._qualified(node.name),
                        f"class '{node.name}' has a generic helper name",
                    )
                )
        self.scope.append(node.name)
        for child in node.body:
            self.visit(child)
        self.scope.pop()

    def visit_Import(self, node: ast.Import) -> None:
        target = ",".join(alias.name for alias in node.names)
        self._record_import(node, target)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        names = ",".join(alias.name for alias in node.names)
        target = f"{module}.{names}" if module else names
        if node.level > 0:
            dots = "." * node.level
            self.violations.append(
                Violation(
                    "relative-import",
                    self.relative,
                    node.lineno,
                    f"{self.qualname}:{dots}{target}",
                    f"relative import '{dots}{target}'; use an absolute import",
                )
            )
        self._record_import(node, target)

    def visit_Try(self, node: ast.Try) -> None:
        self._visit_try(node)

    def visit_TryStar(self, node: ast.AST) -> None:
        self._visit_try(node)

    def _visit_try(self, node: ast.AST) -> None:
        self.try_depth += 1
        for child in ast.iter_child_nodes(node):
            self.visit(child)
        self.try_depth -= 1

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        at_module_level = self.function_depth == 0 and not self.scope
        if (
            at_module_level
            and self.main_guard_depth == 0
            and not self._is_exempt_function(node)
        ):
            self.violations.append(
                Violation(
                    "free-function",
                    self.relative,
                    node.lineno,
                    node.name,
                    f"module-level function '{node.name}'; move the behavior into a class method",
                )
            )
        self.scope.append(node.name)
        self.function_depth += 1
        for child in node.body:
            self.visit(child)
        self.function_depth -= 1
        self.scope.pop()

    def _record_import(self, node: ast.AST, target: str) -> None:
        line = getattr(node, "lineno", 1)
        if self.function_depth > 0:
            self.violations.append(
                Violation(
                    "function-local-import",
                    self.relative,
                    line,
                    f"{self.qualname}:{target}",
                    f"import '{target}' inside '{self.qualname}'; place imports at module top",
                )
            )
        if self.try_depth > 0:
            self.violations.append(
                Violation(
                    "try-except-import",
                    self.relative,
                    line,
                    f"{self.qualname}:{target}",
                    f"import '{target}' wrapped in try/except; install the dependency explicitly",
                )
            )

    def _qualified(self, name: str) -> str:
        return ".".join([*self.scope, name]) if self.scope else name

    def _is_exempt_function(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> bool:
        if node.name == "main":
            return True
        if self._has_decorator(node, {"overload", "typing.overload"}):
            return True
        if self.is_test:
            if node.name.startswith("test_") or node.name.startswith("pytest_"):
                return True
            if node.name in PYTEST_HOOK_NAMES:
                return True
            if self._has_decorator(node, {"fixture", "pytest.fixture"}):
                return True
        return False

    def _is_exempt_class(self, node: ast.ClassDef) -> bool:
        if self._has_decorator(node, {"dataclass", "dataclasses.dataclass"}):
            return True
        if self.is_test and node.name.startswith("Test"):
            return True
        for base in node.bases:
            dotted = self._dotted_name(base)
            if dotted is None:
                continue
            if dotted in DATA_STRUCTURE_BASES or dotted in INTERFACE_BASES:
                return True
            if any(dotted.endswith(suffix) for suffix in FRAMEWORK_BASE_SUFFIXES):
                return True
        return False

    def _has_decorator(self, node: ast.AST, names: set[str]) -> bool:
        for decorator in getattr(node, "decorator_list", []):
            dotted = self._dotted_name(decorator)
            if dotted in names:
                return True
        return False

    def _dotted_name(self, node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            parent = self._dotted_name(node.value)
            return f"{parent}.{node.attr}" if parent else None
        if isinstance(node, ast.Call):
            return self._dotted_name(node.func)
        return None

    def _is_main_guard(self, test: ast.AST) -> bool:
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            return False
        if not isinstance(test.ops[0], ast.Eq):
            return False
        sides = [test.left, test.comparators[0]]
        has_name = any(
            isinstance(side, ast.Name) and side.id == "__name__" for side in sides
        )
        has_main = any(
            isinstance(side, ast.Constant) and side.value == "__main__"
            for side in sides
        )
        return has_name and has_main


class SourceScanner:
    """Scan Python sources for mechanical standard violations."""

    def is_test_module(self, relative: str) -> bool:
        path = Path(relative)
        if "tests" in path.parts:
            return True
        name = path.name
        return (
            name.startswith("test_")
            or name.endswith("_test.py")
            or name == "conftest.py"
        )

    def scan_source(self, relative: str, source: str) -> list[Violation]:
        tree = ast.parse(source, filename=relative)
        visitor = ModuleVisitor(relative, self.is_test_module(relative))
        visitor.visit(tree)
        return visitor.violations

    def scan_file(self, root: Path, relative: str) -> list[Violation]:
        path = root / relative
        source = path.read_text(encoding="utf-8")
        return self.scan_source(relative, source)

    def package_violations(self, root: Path, relative: str) -> list[Violation]:
        violations: list[Violation] = []
        directory = Path(relative).parent
        while str(directory) not in ("", "."):
            name = directory.name
            if name not in SKIPPED_DIRECTORY_NAMES and not name.startswith("."):
                if "_" in name:
                    violations.append(
                        Violation(
                            "underscore-package",
                            str(directory),
                            1,
                            str(directory),
                            f"package directory '{directory}' contains an underscore; use nested packages",
                        )
                    )
            directory = directory.parent
        return violations


@dataclass
class CheckOutcome:
    name: str
    status: str
    reason: str = ""
    command: list[str] = field(default_factory=list)
    returncode: int | None = None
    output: str = ""


@dataclass
class StandardsReport:
    scanned_files: list[str]
    violations: list[Violation]
    new_violations: list[Violation]
    stale_entries: list[BaselineEntry]
    new_baseline_entries: list[BaselineEntry]

    @property
    def failed(self) -> bool:
        return bool(
            self.new_violations or self.stale_entries or self.new_baseline_entries
        )

    def format(self) -> str:
        lines: list[str] = []
        for violation in self.new_violations:
            lines.append(f"new violation: {violation.format()}")
        for entry in self.stale_entries:
            lines.append(
                f"stale baseline entry (remove it): {entry.format()}"
            )
        for entry in self.new_baseline_entries:
            lines.append(
                f"new baseline entry (not allowed): {entry.format()}"
            )
        baselined = len(self.violations) - len(self.new_violations)
        lines.append(
            f"scanned {len(self.scanned_files)} changed Python file(s); "
            f"{baselined} baselined violation(s), "
            f"{len(self.new_violations)} new violation(s)"
        )
        return "\n".join(lines)


class StandardsEvaluator:
    """Compare current violations against the checked-in baseline."""

    def evaluate(
        self,
        violations: list[Violation],
        baseline: Baseline,
        base_baseline: Baseline | None,
        scanned_files: list[str],
    ) -> StandardsReport:
        scanned = set(scanned_files)
        current_counts = Counter(violation.identity for violation in violations)
        baseline_counts = baseline.counts(scanned)

        new_violations: list[Violation] = []
        for identity, count in current_counts.items():
            allowed = baseline_counts.get(identity, 0)
            if count > allowed:
                matching = [
                    violation
                    for violation in violations
                    if violation.identity == identity
                ]
                matching.sort(key=lambda violation: violation.line)
                new_violations.extend(matching[allowed:])

        stale_entries: list[BaselineEntry] = []
        for identity, count in baseline_counts.items():
            allowed = current_counts.get(identity, 0)
            if count > allowed:
                matching = [
                    entry
                    for entry in baseline.entries
                    if entry.identity == identity and entry.file in scanned
                ]
                matching.sort(key=lambda entry: entry.line)
                stale_entries.extend(matching[allowed:])

        new_baseline_entries: list[BaselineEntry] = []
        if base_baseline is not None:
            base_counts = base_baseline.counts()
            for identity, count in baseline.counts().items():
                allowed = base_counts.get(identity, 0)
                if count > allowed:
                    matching = [
                        entry
                        for entry in baseline.entries
                        if entry.identity == identity
                    ]
                    matching.sort(key=lambda entry: entry.line)
                    new_baseline_entries.extend(matching[allowed:])

        return StandardsReport(
            scanned_files=scanned_files,
            violations=violations,
            new_violations=new_violations,
            stale_entries=stale_entries,
            new_baseline_entries=new_baseline_entries,
        )


class PythonStandardsCheck:
    """Facade check: mechanical Python standards on changed files."""

    name = "python-standards"

    def __init__(self, scanner: SourceScanner | None = None) -> None:
        self.scanner = scanner or SourceScanner()
        self.evaluator = StandardsEvaluator()

    def run(self, ctx: object) -> CheckOutcome:
        root = Path(getattr(ctx, "root"))
        base = str(getattr(ctx, "base"))
        repository = GitRepository(root)
        try:
            changed = repository.changed_files(base)
        except GitError as error:
            return CheckOutcome(
                self.name,
                "skipped",
                reason=f"cannot determine changed files: {error}",
            )

        python_files = [
            relative
            for relative in changed
            if relative.endswith(".py") and (root / relative).is_file()
        ]
        if not python_files:
            return CheckOutcome(
                self.name,
                "skipped",
                reason=f"no changed Python files relative to {base}",
            )

        try:
            baseline = Baseline.load(root / BASELINE_RELATIVE_PATH)
            base_text = repository.show_file(base, BASELINE_RELATIVE_PATH)
            base_baseline = (
                Baseline.from_payload(
                    json.loads(base_text), f"{base}:{BASELINE_RELATIVE_PATH}"
                )
                if base_text is not None
                else None
            )
        except (BaselineError, json.JSONDecodeError) as error:
            return CheckOutcome(
                self.name,
                "failed",
                reason="invalid python-standards baseline",
                returncode=1,
                output=str(error),
            )

        violations: list[Violation] = []
        seen_packages: set[str] = set()
        for relative in python_files:
            violations.extend(self.scanner.scan_file(root, relative))
            for violation in self.scanner.package_violations(root, relative):
                if violation.path not in seen_packages:
                    seen_packages.add(violation.path)
                    violations.append(violation)

        report = self.evaluator.evaluate(
            violations, baseline, base_baseline, python_files
        )
        if report.failed:
            return CheckOutcome(
                self.name,
                "failed",
                reason=(
                    f"{len(report.new_violations)} new violation(s), "
                    f"{len(report.stale_entries)} stale baseline entry(ies), "
                    f"{len(report.new_baseline_entries)} new baseline entry(ies)"
                ),
                returncode=1,
                output=report.format(),
            )
        return CheckOutcome(
            self.name,
            "passed",
            returncode=0,
            output=report.format(),
        )
